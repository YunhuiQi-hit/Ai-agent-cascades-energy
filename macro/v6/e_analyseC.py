import numpy as np, pandas as pd
from scipy.stats import rankdata
df = pd.read_csv("E_lhsC.csv"); df = df[df.ok]
names = ["kappa", "s_phi", "lam", "eta", "gamma", "I_sat", "c_agent", "n_agent", "n_assist", "n_auto", "agent2035", "omega2035", "E2024"]
def prcc(y):
    R = np.c_[[rankdata(df[k]) for k in names]].T; ry = rankdata(y); out = {}
    for j, k in enumerate(names):
        Z = np.c_[np.ones(len(R)), np.delete(R, j, 1)]
        ex = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]; ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        out[k] = np.corrcoef(ex, ey)[0, 1]
    return out
def s1(y, bins=20):   # first-order index via correlation ratio on LHS
    out = {}
    for k in names:
        q = pd.qcut(df[k].rank(method="first"), bins, labels=False) if df[k].nunique() > 2 else df[k]
        out[k] = y.groupby(q).mean().var(ddof=0) / y.var(ddof=0)
    return out
res = pd.DataFrame({"PRCC_dE2035": prcc(df.u_dE_2035), "S1_dE2035": s1(df.u_dE_2035),
                    "PRCC_EAI2030": prcc(df.u_EAI_2030), "S1_EAI2030": s1(df.u_EAI_2030)}).round(3)
res.to_csv("E_lhsC_indices.csv"); print(res.sort_values("S1_dE2035", ascending=False))
s = {}
s["share_dE2035_pos_unc"] = (df.u_dE_2035 > 0).mean(); s["share_dE2035_pos_budget"] = (df.b_dE_2035 > 0).mean()
s["share_dE2030_pos_unc"] = (df.u_dE_2030 > 0).mean()
s["share_EAI2030_gt465"] = (df.u_EAI_2030 > 465).mean(); s["share_EAI2035_gt650"] = (df.u_EAI_2035 > 650).mean()
s["share_EAI2030_gt465_by_E2024"] = df.groupby("E2024").apply(lambda g: (g.u_EAI_2030 > 465).mean(), include_groups=False).to_dict()
s["sign_flip_unc_vs_budget_2035"] = (np.sign(df.u_dE_2035) != np.sign(df.b_dE_2035)).mean()
s["dE2035_unc_pct"] = df.u_dE_2035.quantile([.05, .25, .5, .75, .95]).round(0).to_dict()
s["EAI2030_unc_pct"] = df.u_EAI_2030.quantile([.05, .25, .5, .75, .95]).round(0).to_dict()
# analytic rule from c_kappa_star: kstar2035 = kAI + 0.44 eta lam s_phi with kAI = dE_AI/B; B ~ 29,850 TWh per unit kappa
B35 = 29850.0
kstar = df.u_dEAI_2035 / B35 + 0.44 * df.eta * df.lam * df.s_phi
s["rule_accuracy_2035"] = ((df.kappa < kstar) == (df.u_dE_2035 > 0)).mean()
# simple scenario discovery: net increase share by kappa tercile x effective rebound tercile
df["reb"] = df.eta * df.lam * df.s_phi
tab = df.assign(kq=pd.cut(df.kappa, [0, .02, .04, .06], include_lowest=True),
                rq=pd.cut(df.reb, [0, .02, .05, .15], include_lowest=True)).pivot_table(
    index="kq", columns="rq", values="u_dE_2035", aggfunc=lambda v: (v > 0).mean(), observed=False).round(2)
print(tab); tab.to_csv("E_lhsC_discovery.csv")
for k, v in s.items(): print(k, v)
import json; json.dump({k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in s.items()}, open("E_lhsC_summary.json", "w"), indent=1, default=float)
