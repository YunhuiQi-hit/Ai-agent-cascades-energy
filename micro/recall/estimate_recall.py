"""候选生成阶段召回率与校正后的 n_代理。2026-12-16。
输入：
  --frame-counts frame_counts.csv（stratum,N_h,n_h,weight）
  --labels       new_controls_final.csv（new_id,stratum,final[,k_parents]），final ∈ A引发B/同目标/不是/无法判断，
                 由三家标注 + 作者裁决合并而来（任何一家标了非“不是”的对都要作者裁决）。诱饵对（decoy=1）自动剔除。
口径（主方案层预先登记：R1 全部、R2 全部、R3|H、R4|H；R3|L 只作敏感性，R4|L 不抽样、按 0 处理并在文中写明）：
  有证据框的加权后代 W_ev = 1768.66（主估计，标注阶段不校正时）；分母 ΣG = 68044.66（主估计）。
  无证据层 h 的漏检后代 Ŵ_h = N_h · p̂_h，p̂_h = 层内 A引发B 比例（有 k_parents 列时按 1/k 计）。
  召回率 = W_ev / (W_ev + Σ Ŵ_h)；n_校正 = (W_ev + Σ Ŵ_h) / ΣG。
  “无法判断”主方案按 0，敏感性按 1。延迟 > 60 天或 rank > 100 的对不在框内，按 0（文中写明）。
区间：层内参数 bootstrap（二项），B=5000；再与主估计的抽样误差（n_se=0.00418）按独立相加，给出 n_校正 的近似区间。
另报每层 0 阳性时的 95% 上界（3/n_h 规则），以及去掉每层逐一后的结果（检查单层大权重的影响）。"""
import argparse, json, numpy as np, pandas as pd
W_EV, SUM_G, N_MAIN, N_SE = 1768.664171285358, 68044.6599208933, 0.02599269616956796, 0.004181058625117577
ap = argparse.ArgumentParser()
ap.add_argument("--frame-counts", required=True); ap.add_argument("--labels", required=True)
ap.add_argument("--w-ev", type=float, default=W_EV, help="可换成盲审校正后的 W_ev")
ap.add_argument("--out", default="recall_result.json")
ap.add_argument("--main-strata", default="R1|L,R1|H,R2|L,R2|H,R3|H,R4|H",
                help="预先登记的主方案层；其余已标注层（如 R3|L）只进敏感性 all_sampled")
a = ap.parse_args()
fc = pd.read_csv(a.frame_counts).set_index("stratum")
lb = pd.read_csv(a.labels)
if "decoy" in lb: lb = lb[lb.decoy.fillna(0).astype(int) == 0]
if "k_parents" not in lb: lb["k_parents"] = 1
def y(df, unk):
    v = np.where(df.final.eq("A引发B"), 1.0, np.where(df.final.eq("无法判断"), unk, 0.0))
    return v / df.k_parents.clip(lower=1).to_numpy()
res = {}
rng = np.random.default_rng(20261216)
MAIN = set(a.main_strata.split(","))
lb_all = lb
for unk, tag, scope in [(0.0, "main_unknown0", "main"), (1.0, "sens_unknown1", "main"), (0.0, "sens_all_sampled", "all")]:
    lb = lb_all if scope == "all" else lb_all[lb_all.stratum.isin(MAIN)]
    rows = []; boots = np.zeros(5000)
    for s, g in lb.groupby("stratum"):
        Nh = fc.loc[s, "N_h"]; nh = len(g); yy = y(g, unk); ph = yy.mean()
        rows.append(dict(stratum=s, N_h=int(Nh), n_h=nh, positives=float(yy.sum()), p_hat=ph,
                         W_miss=Nh * ph, upper95_if_zero=Nh * 3 / nh if yy.sum() == 0 else None))
        # 二项参数 bootstrap；0 阳性时用 Jeffreys 先验 Beta(0.5, n+0.5) 抽样，避免区间退化为 0
        pb = rng.beta(yy.sum() + 0.5, nh - yy.sum() + 0.5, 5000)
        boots += Nh * pb
    t = pd.DataFrame(rows)
    Wm = t.W_miss.sum()
    n_corr = (a.w_ev + Wm) / SUM_G
    add_ci = np.percentile(boots / SUM_G, [2.5, 97.5])
    sd_add = boots.std() / SUM_G
    loo = {r.stratum: round((a.w_ev + Wm - r.W_miss) / SUM_G, 4) for r in t.itertuples()}
    res[tag] = dict(W_ev=a.w_ev, W_miss=round(Wm, 1), recall=round(a.w_ev / (a.w_ev + Wm), 4),
                    n_add=round(Wm / SUM_G, 4), n_add_ci95_jeffreys=[round(x, 4) for x in add_ci],
                    n_corrected=round(n_corr, 4),
                    n_corrected_ci95_approx=[round(n_corr - 1.96 * np.hypot(N_SE, sd_add), 4),
                                             round(n_corr + 1.96 * np.hypot(N_SE, sd_add), 4)],
                    leave_one_stratum_out=loo, strata_used=sorted(lb.stratum.unique()),
                    frame_not_covered=int(fc.loc[~fc.index.isin(lb.stratum.unique()), "N_h"].sum()), strata=t.round(5).to_dict("records"))
json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
print(json.dumps({k: {kk: v[kk] for kk in ["recall", "n_add", "n_add_ci95_jeffreys", "n_corrected", "n_corrected_ci95_approx"]} for k, v in res.items()}, ensure_ascii=False, indent=1))
