"""标签 -> n_代理（Params.n_m[2]）的计算管线。

口径来自 knowledge/claude/handoff-n-agent-identification-pilot.md（不可改）：
  * 事件 = 一个目标。最终标签为“同目标”的 PR 对合并为同一事件（并查集）。
  * 后代 = 最终标签为“A引发B”的对，映射到事件层：E(A) -> E(B)。
  * A 只在关闭时刻 c_A 之后激发后代，核 φ(s) = n·β·e^{-βs}（与模型 dh/du = β n r − β h 一一对应）。
估计量：分支结构已由标签给出时的完全数据极大似然（即 handoff 步骤 3 中 EM 的 M 步，
“固定父节点”版本）：
      n̂(β) = W / Σ_i G_i(β),   G_i(β) = 1 − exp(−β (T − c_i))   （右删失补偿，T = 截止日）
      β̂ = argmax  Σ_j w_j (ln β − β d_j) − W ln Σ_i G_i(β)            （一维轮廓似然）
  W = Σ_j w_j 为加权后代数，d_j 为父 PR 关闭到子事件创建的时间（天）。
  多父节点：子事件有 k 个不同父事件时，每条边权重 1/k（主方案，符合 Hawkes 每个后代只有一个父节点）；
  'full' 方案每条边记 1（敏感性，上界）。
  抽样权重：全样本逐对标注时 weight=1；若只标了分层样本，weight = N_h / n_h（Horvitz–Thompson）。
  分层抽样时的三处配套（2026-12-07 加入）：
    - 多父节点：第二阶段把“阳性 B”的其余候选 A 全部补标，weight=0 写入 pairs.csv。它们只用来算 k，不进分子。
    - 同目标合并：样本里的“同目标”对只代表 weight 对总体合并，分母另减 Σ (weight−1)·G(B 的暴露)。
    - 无证据对照（stratum 以 control 开头）：主方案不进分子（“无证据视为不是”，下界）；
      include_control=True 时按其权重计入，作为漏检的敏感性。
置信区间：按仓库整群 bootstrap，百分位区间，每次重抽都重新估 β。
只用 numpy / pandas。
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict, field
import numpy as np
import pandas as pd

SEED = 20261123
CUTOFF = pd.Timestamp("2026-04-01T00:00:00Z")      # AIDev v5 截止 2026-03-31（含当天）

LABEL_MAP = {"A引发B": "P", "同目标": "S", "不是": "N", "无法判断": "U",
             "P": "P", "S": "S", "N": "N", "U": "U"}
LABEL_CN = {"P": "A引发B", "S": "同目标", "N": "不是", "U": "无法判断"}
ANNOTATORS = ["codex", "claude", "gemini"]           # Codex gpt6.1sol / Claude Opus 5.5 / Gemini Hydrogen


# ---------------------------------------------------------------- 1. 三家标注合并
def norm(x):
    if x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() == "":
        return None
    s = str(x).strip()
    if s not in LABEL_MAP:
        raise ValueError(f"未知标签: {s!r}")
    return LABEL_MAP[s]


def merge_labels(pairs: pd.DataFrame, adjud: pd.DataFrame | None, pending_policy="strict"):
    """返回带 final / final_source 列的 pairs。
    规则：作者裁决优先；否则三家一致直接采用；否则为“待裁决”，按 pending_policy 处理：
      strict       -> 报错（正式估计用）
      majority     -> 取 2/3 多数，三家各异取 U（仅用于临时运行）
      no_positive  -> 待裁决一律不算后代（下界）
      any_positive -> 任一家标 A引发B 就算后代（上界）
    """
    df = pairs.copy()
    for a in ANNOTATORS:
        df[a] = df[f"label_{a}"].map(norm)
    adj = {}
    if adjud is not None and len(adjud):
        for _, r in adjud.iterrows():
            adj[r["pair_id"]] = norm(r["label"])
    finals, srcs = [], []
    for _, r in df.iterrows():
        labs = [r[a] for a in ANNOTATORS]
        if r["pair_id"] in adj:
            finals.append(adj[r["pair_id"]]); srcs.append("作者裁决"); continue
        if any(l is None for l in labs):
            raise ValueError(f"{r['pair_id']} 缺少某家标注")
        if len(set(labs)) == 1:
            finals.append(labs[0]); srcs.append("三模型一致"); continue
        if pending_policy == "strict":
            finals.append(None); srcs.append("待裁决"); continue
        if pending_policy == "majority":
            vals, cnt = np.unique(labs, return_counts=True)
            finals.append(vals[cnt.argmax()] if cnt.max() >= 2 else "U")
        elif pending_policy == "no_positive":
            finals.append("N" if "P" in labs else max(set(labs), key=labs.count))
        elif pending_policy == "any_positive":
            finals.append("P" if "P" in labs else max(set(labs), key=labs.count))
        else:
            raise ValueError(pending_policy)
        srcs.append(f"待裁决→{pending_policy}")
    df["final"], df["final_source"] = finals, srcs
    pend = df.loc[df["final_source"] == "待裁决", "pair_id"].tolist()
    if pend:
        raise RuntimeError(f"{len(pend)} 对三家分歧且无作者裁决（strict 模式）：{pend[:20]} ...")
    return df


def fleiss_kappa(mat: np.ndarray) -> float:
    """mat: 对 × 类别 的计数矩阵（每行和 = 标注者数）。"""
    n = mat.sum(1)[0]
    p_j = mat.sum(0) / mat.sum()
    P_i = ((mat * (mat - 1)).sum(1)) / (n * (n - 1))
    Pe = (p_j ** 2).sum()
    return float((P_i.mean() - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def agreement_report(df: pd.DataFrame) -> dict:
    cats = ["P", "S", "N", "U"]
    mat = np.array([[sum(r[a] == c for a in ANNOTATORS) for c in cats] for _, r in df.iterrows()])
    binm = np.stack([mat[:, 0], mat[:, 1:].sum(1)], 1)
    out = {"n_pairs": int(len(df)),
           "fleiss_kappa_4class": round(fleiss_kappa(mat), 4),
           "fleiss_kappa_positive_vs_rest": round(fleiss_kappa(binm), 4),
           "unanimous_share": round(float((mat.max(1) == 3).mean()), 4),
           "pairwise_cohen_kappa": {}, "vs_final": {}}
    for i, a in enumerate(ANNOTATORS):
        for b in ANNOTATORS[i + 1:]:
            out["pairwise_cohen_kappa"][f"{a}-{b}"] = round(cohen_kappa(df[a], df[b]), 4)
    ok = df["final"].notna()
    for a in ANNOTATORS:
        fa, fb = df.loc[ok, a], df.loc[ok, "final"]
        tp = int(((fa == "P") & (fb == "P")).sum())
        out["vs_final"][a] = {"accuracy": round(float((fa == fb).mean()), 4),
                              "kappa": round(cohen_kappa(fa, fb), 4),
                              "positive_recall": f"{tp}/{int((fb == 'P').sum())}",
                              "positive_precision": f"{tp}/{int((fa == 'P').sum())}"}
    out["final_distribution"] = {LABEL_CN[k]: int(v) for k, v in df["final"].value_counts().items()}
    return out


# ---------------------------------------------------------------- 2. 事件层聚合
class DSU:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def build_events(prs: pd.DataFrame, pairs: pd.DataFrame):
    """prs: repo, pr, created_at, closed_at。pairs 需含 final。
    返回 (events, pr2ev)。事件的 c = 其中最早关闭的 PR 的关闭时间（最早交付输出，暴露期取最长，偏保守）。"""
    d = DSU()
    key = lambda repo, pr: f"{repo}#{pr}"
    for _, r in prs.iterrows():
        d.find(key(r.repo, r.pr))
    for _, r in pairs[pairs["final"] == "S"].iterrows():
        d.union(key(r.repo, r.A), key(r.repo, r.B))
    prs = prs.copy()
    prs["key"] = [key(a, b) for a, b in zip(prs.repo, prs.pr)]
    prs["event"] = prs["key"].map(d.find)
    ev = prs.groupby("event").agg(repo=("repo", "first"), n_prs=("pr", "size"),
                                  created_at=("created_at", "min"), closed_at=("closed_at", "min"),
                                  exposure_known=("exposure_known", "all")).reset_index()
    return ev, dict(zip(prs["key"], prs["event"])), d


def build_edges(pairs, pr2ev, prs, unknown_mode="zero", multiparent="split", include_control=False):
    """把“A引发B”（及按 unknown_mode 处理的“无法判断”）映射为事件层的边，返回边表。
    unknown_mode: zero（主方案，不算后代）| one（全算后代，上界）| rate（按同层确定标签中的阳性率加权）。"""
    key = lambda repo, pr: f"{repo}#{pr}"
    closed = dict(zip([key(a, b) for a, b in zip(prs.repo, prs.pr)], prs.closed_at))
    created = dict(zip([key(a, b) for a, b in zip(prs.repo, prs.pr)], prs.created_at))
    p = pairs.copy()
    if "stratum" not in p: p["stratum"] = "all"
    if "weight" not in p: p["weight"] = 1.0
    det = p[p["final"].isin(["P", "S", "N"]) & (p["weight"] > 0)]   # 二阶段补标（weight=0）不参与阳性率
    rate = (det.assign(y=det["final"].eq("P") * det["weight"])
               .groupby("stratum").apply(lambda g: g["y"].sum() / g["weight"].sum(), include_groups=False))
    if unknown_mode == "zero":
        p["y"] = p["final"].eq("P").astype(float)
    elif unknown_mode == "one":
        p["y"] = p["final"].isin(["P", "U"]).astype(float)
    elif unknown_mode == "rate":
        p["y"] = np.where(p["final"].eq("P"), 1.0,
                          np.where(p["final"].eq("U"), p["stratum"].map(rate).fillna(0).values, 0.0))
    else:
        raise ValueError(unknown_mode)
    if not include_control:
        p.loc[p["stratum"].astype(str).str.startswith("control"), "y"] = 0.0
    p = p[p["y"] > 0]
    rows, warn = [], []
    for _, r in p.iterrows():
        ka, kb = key(r.repo, r.A), key(r.repo, r.B)
        ea, eb = pr2ev[ka], pr2ev[kb]
        if ea == eb:
            warn.append(f"{r.pair_id}: A 与 B 已被“同目标”并入同一事件，阳性边被丢弃"); continue
        dlt = (created[kb] - closed[ka]).total_seconds() / 86400 if pd.notna(closed[ka]) else np.nan
        if not (dlt > 0):
            warn.append(f"{r.pair_id}: B 创建不晚于 A 关闭（d={dlt}），按口径不能算后代，已丢弃"); continue
        rows.append(dict(pair_id=r.pair_id, repo=r.repo, parent=ea, child=eb, y=r.y,
                         w_sample=float(r.weight), delay_days=dlt))
    e = pd.DataFrame(rows, columns=["pair_id", "repo", "parent", "child", "y", "w_sample", "delay_days"])
    if len(e):
        # 同一对事件之间的多条 PR 对只算一条边，取最短延迟、最大 y
        e = (e.sort_values("delay_days").groupby(["parent", "child"], as_index=False)
               .agg(pair_id=("pair_id", "first"), repo=("repo", "first"), y=("y", "max"),
                    w_sample=("w_sample", "max"), delay_days=("delay_days", "min")))
        k = e.groupby("child")["parent"].transform("nunique")
        e["k_parents"] = k
        e["w"] = e["y"] * e["w_sample"] * ((1.0 / k) if multiparent == "split" else 1.0)
    else:
        e["k_parents"] = []; e["w"] = []
    return e, warn, rate.to_dict()


def same_goal_adjust(pairs, prs, cutoff=CUTOFF):
    """抽样时，未被抽中的“同目标”合并没有体现在事件表里。用 HT 估计补上：
    每个抽中的同目标对（weight>0）代表 weight−1 个未抽中的合并，每个合并让分母少一个 B 的暴露。"""
    s = pairs[(pairs["final"] == "S") & (pairs.get("weight", 1.0) > 1)].copy() if "weight" in pairs else pairs.iloc[0:0].copy()
    if not len(s):
        return pd.DataFrame(columns=["repo", "u", "m"])
    k = prs.set_index(["repo", "pr"])
    rows = []
    for _, r in s.iterrows():
        c = k.loc[(r.repo, r.B)]
        u = (cutoff - c["closed_at"]).total_seconds() / 86400 if pd.notna(c["closed_at"]) else 0.0
        if not c["exposure_known"]:
            u = np.inf
        rows.append(dict(repo=r.repo, u=max(u, 0.0), m=float(r.weight) - 1.0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. 估计
def exposure_days(ev, cutoff=CUTOFF):
    """事件 i 的可观测窗口 T − c_i（天）。未关闭的事件为 0（不产生激发）。
    exposure_known=False 的事件（演示用，关闭时间缺失）记为 +inf，即 G=1。"""
    u = (cutoff - ev["closed_at"]).dt.total_seconds() / 86400
    u = u.where(ev["closed_at"].notna(), 0.0).clip(lower=0)
    return np.where(ev["exposure_known"].values, u.values, np.inf)


def fit(edges: pd.DataFrame, u: np.ndarray, adj: pd.DataFrame | None = None):
    """返回 n̂、β̂（每天）、朴素 n（不做删失补偿）。adj：同目标合并的 HT 修正（u, m）。"""
    w = edges["w"].to_numpy(float); d = edges["delay_days"].to_numpy(float)
    W = w.sum()
    au = adj["u"].to_numpy(float) if adj is not None and len(adj) else np.zeros(0)
    am = adj["m"].to_numpy(float) if adj is not None and len(adj) else np.zeros(0)
    n_closed = float((u > 0).sum()) - float(am[au > 0].sum())
    naive = W / n_closed if n_closed > 0 else np.nan
    Gsum = lambda b: float((-np.expm1(-b * u[u > 0])).sum() - (am[au > 0] * -np.expm1(-b * au[au > 0])).sum())
    if W <= 0:
        return dict(n=0.0, beta_day=np.nan, naive_n=0.0, W=0.0, sum_G=n_closed, n_closed=n_closed)
    def prof(lb):
        b = math.exp(lb)
        return (w * (lb - b * d)).sum() - W * math.log(Gsum(b))
    # 粗网格 + 黄金分割，log β ∈ [ln 1e-4, ln 1e3] /天
    grid = np.linspace(math.log(1e-4), math.log(1e3), 241)
    vals = np.array([prof(g) for g in grid]); i = int(vals.argmax())
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    gr = (math.sqrt(5) - 1) / 2
    for _ in range(80):
        c1, c2 = b - gr * (b - a), a + gr * (b - a)
        if prof(c1) > prof(c2): b = c2
        else: a = c1
    beta = math.exp((a + b) / 2)
    sumG = Gsum(beta)
    return dict(n=float(W / sumG), beta_day=beta, naive_n=float(naive), W=float(W),
                sum_G=sumG, n_closed=n_closed, beta_at_grid_edge=bool(i in (0, len(grid) - 1)))


def estimate(prs, pairs, adjud=None, pending_policy="strict", unknown_mode="zero",
             multiparent="split", cutoff=CUTOFF, include_control=False):
    merged = merge_labels(pairs, adjud, pending_policy)
    ev, pr2ev, _ = build_events(prs, merged)
    edges, warn, rate = build_edges(merged, pr2ev, prs, unknown_mode, multiparent, include_control)
    u = exposure_days(ev, cutoff)
    adj = same_goal_adjust(merged, prs, cutoff)
    res = fit(edges, u, adj)
    res["same_goal_merges_HT_extra"] = float(adj["m"].sum()) if len(adj) else 0.0
    res.update(n_events=int(len(ev)), n_prs=int(len(prs)), n_edges=int(len(edges)),
               n_multiparent_children=int((edges.groupby("child").size() > 1).sum()) if len(edges) else 0,
               unknown_rate_by_stratum=rate, warnings=warn)
    res["_adj"] = adj
    return res, merged, ev, edges, u


def bootstrap(ev, edges, u, B=1000, seed=SEED, adj=None):
    """按仓库整群重抽样；事件、边一起抽。"""
    rng = np.random.default_rng(seed)
    repos = ev["repo"].unique()
    ev_idx = {r: np.flatnonzero(ev["repo"].values == r) for r in repos}
    ed_idx = {r: np.flatnonzero(edges["repo"].values == r) for r in repos}
    has_adj = adj is not None and len(adj)
    ad_idx = {r: np.flatnonzero(adj["repo"].values == r) for r in repos} if has_adj else {}
    ns, bs = [], []
    for _ in range(B):
        pick = rng.choice(repos, size=len(repos), replace=True)
        ui = np.concatenate([u[ev_idx[r]] for r in pick])
        ei = np.concatenate([ed_idx[r] for r in pick]) if len(edges) else np.array([], int)
        ai = adj.iloc[np.concatenate([ad_idx[r] for r in pick])] if has_adj else None
        f = fit(edges.iloc[ei], ui, ai)
        ns.append(f["n"]); bs.append(f["beta_day"])
    ns, bs = np.array(ns), np.array(bs)
    q = lambda x, p: float(np.nanpercentile(x, p))
    return dict(B=B, seed=seed, n_ci95=[q(ns, 2.5), q(ns, 97.5)], n_se=float(np.nanstd(ns, ddof=1)),
                beta_day_ci95=[q(bs, 2.5), q(bs, 97.5)], share_beta_nan=float(np.isnan(bs).mean()))


def full_run(prs, pairs, adjud=None, pending_policy="strict", B=1000, cutoff=CUTOFF):
    """主方案 + 敏感性矩阵。"""
    main, merged, ev, edges, u = estimate(prs, pairs, adjud, pending_policy, "zero", "split", cutoff)
    main["bootstrap"] = bootstrap(ev, edges, u, B, adj=main.pop("_adj"))
    main["one_over_beta_days"] = 1 / main["beta_day"] if main["beta_day"] == main["beta_day"] else None
    main["beta_per_year"] = 365 * main["beta_day"]
    sens = {}
    for um in ["zero", "rate", "one"]:
        for mp in ["split", "full"]:
            r, *_ = estimate(prs, pairs, adjud, pending_policy, um, mp, cutoff)
            r.pop("_adj")
            sens[f"unknown={um}|multiparent={mp}"] = dict(n=round(r["n"], 5), naive_n=round(r["naive_n"], 5),
                                                          beta_day=r["beta_day"], W=r["W"])
    r, *_ = estimate(prs, pairs, adjud, pending_policy, "zero", "split", cutoff, include_control=True)
    r.pop("_adj")
    sens["include_control"] = dict(n=round(r["n"], 5), beta_day=r["beta_day"], W=r["W"])
    if pending_policy != "strict":
        for pp in ["no_positive", "any_positive"]:
            r, *_ = estimate(prs, pairs, adjud, pp, "zero", "split", cutoff)
            r.pop("_adj")
            sens[f"pending={pp}"] = dict(n=round(r["n"], 5), beta_day=r["beta_day"], W=r["W"])
    return dict(main=main, sensitivity=sens, agreement=agreement_report(merged)), merged, ev, edges


# ---------------------------------------------------------------- 4. 输入读取 / CLI
def load_prs(path):
    prs = pd.read_csv(path, dtype={"repo": str, "pr": str})
    for c in ["created_at", "closed_at"]:
        prs[c] = pd.to_datetime(prs[c], utc=True, errors="coerce")
    if "exposure_known" not in prs:
        prs["exposure_known"] = True
    prs["exposure_known"] = prs["exposure_known"].astype(str).str.lower().isin(["true", "1"])
    return prs


def load_pairs(path):
    return pd.read_csv(path, dtype={"repo": str, "A": str, "B": str})


def main(argv=None):
    ap = argparse.ArgumentParser(description="标签 -> n_代理")
    ap.add_argument("--prs", required=True, help="prs.csv：repo,pr,created_at,closed_at[,exposure_known]")
    ap.add_argument("--pairs", required=True, help="pairs.csv：pair_id,repo,A,B,label_codex,label_claude,label_gemini[,stratum,weight]")
    ap.add_argument("--adjudication", help="adjudication.csv：pair_id,label[,discovery_timing,note]")
    ap.add_argument("--pending", default="strict", choices=["strict", "majority", "no_positive", "any_positive"])
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", required=True, help="输出 JSON")
    ap.add_argument("--tag", default="", help="写进结果的标记，例如 DEMO")
    a = ap.parse_args(argv)
    adj = pd.read_csv(a.adjudication) if a.adjudication else None
    res, merged, ev, edges = full_run(load_prs(a.prs), load_pairs(a.pairs), adj, a.pending, a.B)
    res["tag"] = a.tag
    res["inputs"] = vars(a)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    stem = a.out.rsplit(".", 1)[0]
    merged.drop(columns=ANNOTATORS).to_csv(stem + "_pairs_final.csv", index=False, encoding="utf-8-sig")
    edges.to_csv(stem + "_edges.csv", index=False, encoding="utf-8-sig")
    ev.to_csv(stem + "_events.csv", index=False, encoding="utf-8-sig")
    m = res["main"]
    print(f"[{a.tag}] n̂={m['n']:.4f}  95%CI={m['bootstrap']['n_ci95']}  1/β={m['one_over_beta_days']} 天  "
          f"朴素 n={m['naive_n']:.4f}  事件={m['n_events']}  后代边={m['n_edges']}")


if __name__ == "__main__":
    main()
