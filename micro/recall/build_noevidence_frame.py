"""无文本证据对的抽样框（候选生成阶段召回率用）。2026-12-16。
总体：同仓库、B 创建晚于 A 关闭、B 是 A 关闭后第 1–100 个代理 PR、延迟 ≤60 天、且不在有证据候选框（pairs_frame.csv）里的 PR 对。
  依据：已判阳性的有证据对（加权）有 94% 在第 1–50 个、97.8% 在 60 天内；第 1 个只占 31%。
分档（rank = B 是 A 关闭后第几个创建的代理 PR）：
  R1 = 1（即原对照框，Codex 计 69,995）  R2 = 2–5   R3 = 6–20   R4 = 21–100
语义分层：A、B 的标题+正文 TF-IDF 余弦（仓库内拟合，字词 1–2gram），每档内取 ≥ 档内 95 分位为 H，其余为 L。
  没有 pull_request.parquet 时只按 rank 分档（--no-text）。
输出：frame_counts.csv（每层 N_h）、new_controls.csv（抽中的对 + 权重）。原 150 对对照（R1）保留，算 R1|L/H 的一部分。"""
import argparse, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--prs", required=True); ap.add_argument("--frame", required=True)
ap.add_argument("--old-controls", required=True, help="sample_pairs.csv（取 stratum=control 的 150 对）")
ap.add_argument("--pr-parquet"); ap.add_argument("--no-text", action="store_true")
ap.add_argument("--alloc", default="R1|L:450,R1|H:150,R2|L:350,R2|H:150,R3|L:150,R3|H:200,R4|L:0,R4|H:200")
ap.add_argument("--seed", type=int, default=20261216); ap.add_argument("--out", default=".")
a = ap.parse_args()

prs = pd.read_csv(a.prs, dtype={"pr": str})
prs["c"] = pd.to_datetime(prs.created_at, utc=True); prs["x"] = pd.to_datetime(prs.closed_at, utc=True)
fr = pd.read_csv(a.frame, dtype={"A": str, "B": str})
ev = set(zip(fr.repo, fr.A, fr.B))
rows = []
for repo, d in prs.groupby("repo"):
    d = d.sort_values(["c", "pr"]).reset_index(drop=True)
    cs = d.c.values
    for i, A in d.iterrows():
        if pd.isna(A.x): continue
        j0 = np.searchsorted(cs, A.x.to_datetime64(), side="right")
        for r, j in enumerate(range(j0, min(j0 + 100, len(d))), start=1):
            B = d.iloc[j]
            dl = (B.c - A.x).total_seconds() / 86400
            if dl > 60: break
            if B.pr == A.pr or (repo, A.pr, B.pr) in ev: continue
            rows.append((repo, A.pr, B.pr, r, dl))
f = pd.DataFrame(rows, columns=["repo", "A", "B", "rank", "delay_days"])
f["band"] = pd.cut(f["rank"], [0, 1, 5, 20, 100], labels=["R1", "R2", "R3", "R4"]).astype(str)
print("无证据对总数", len(f), f.band.value_counts().to_dict())

f["sim"] = np.nan
if not a.no_text:
    from sklearn.feature_extraction.text import TfidfVectorizer
    t = pd.read_parquet(a.pr_parquet, columns=None)
    cols = {c.lower(): c for c in t.columns}
    num = cols.get("number"); title = cols.get("title"); body = cols.get("body")
    url = cols.get("repo_url") or cols.get("html_url")
    t["repo"] = t[cols["html_url"]].str.extract(r"github\.com/([^/]+/[^/]+)/pull", expand=False).str.lower()
    t["pr"] = t[num].astype(str)
    t["txt"] = (t[title].fillna("") + " \n " + t[body].fillna("").str[:4000])
    T = t.drop_duplicates(["repo", "pr"]).set_index(["repo", "pr"])["txt"]
    sims = np.full(len(f), np.nan)
    for repo, idx in f.groupby("repo").groups.items():
        sub = f.loc[idx]
        keys = pd.unique(pd.concat([sub.A, sub.B]))
        docs = [T.get((repo, k), "") for k in keys]
        try:
            X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=200000).fit_transform(docs)
        except ValueError:
            continue
        pos = {k: i for i, k in enumerate(keys)}
        ia = np.array([pos[k] for k in sub.A]); ib = np.array([pos[k] for k in sub.B])
        sims[f.index.get_indexer(idx)] = np.asarray(X[ia].multiply(X[ib]).sum(1)).ravel()
    f["sim"] = sims
    thr = f.groupby("band").sim.quantile(0.95)
    f["hl"] = np.where(f.sim >= f.band.map(thr), "H", "L")
    print("H 阈值", thr.round(3).to_dict())
else:
    f["hl"] = "L"
f["stratum"] = f.band + "|" + f.hl
old = pd.read_csv(a.old_controls, dtype={"A": str, "B": str}); old = old[old.stratum == "control"]
f["old_ctrl_id"] = pd.Series(list(zip(f.repo, f.A, f.B))).map({(r.repo, r.A, r.B): r.pair_id for r in old.itertuples()}).values
cnt = f.groupby("stratum").agg(N_h=("A", "size"), old_in=("old_ctrl_id", lambda s: s.notna().sum())).reset_index()
alloc = dict(x.split(":") for x in a.alloc.split(","))
rng = np.random.default_rng(a.seed); picks = []
for s, g in f.groupby("stratum"):
    k = int(alloc.get(s, 0)); old_n = int(g.old_ctrl_id.notna().sum())
    new_pool = g[g.old_ctrl_id.isna()]
    take = max(k - old_n, 0)
    pk = new_pool.iloc[rng.permutation(len(new_pool))[:take]]
    picks.append(pd.concat([g[g.old_ctrl_id.notna()], pk]))
smp = pd.concat(picks)
nh = smp.groupby("stratum").size(); cnt["n_h"] = cnt.stratum.map(nh).fillna(0).astype(int)
cnt["weight"] = cnt.N_h / cnt.n_h.replace(0, np.nan)
smp["weight"] = smp.stratum.map(cnt.set_index("stratum").weight)
smp["new_id"] = [f"X{i+1:05d}" if pd.isna(o) else o for i, o in enumerate(smp.old_ctrl_id)]
cnt.to_csv(f"{a.out}/frame_counts.csv", index=False, encoding="utf-8-sig")
smp.to_csv(f"{a.out}/new_controls.csv", index=False, encoding="utf-8-sig")
f.groupby(["band", "hl"]).delay_days.describe().to_csv(f"{a.out}/frame_delay_summary.csv", encoding="utf-8-sig")
print(cnt.to_string())
print("原 150 对对照在新框里找到", int(f.old_ctrl_id.notna().sum()))
