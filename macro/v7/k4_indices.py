"""K4 (v7). Robustness of first-order indices from the 3,000-draw LHS (v5/macro/E_lhs.csv):
bins 10/20/40, bootstrap 95% CI (B=500), and a random dummy parameter that marks the estimator's noise floor."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
import numpy as np, pandas as pd
df = pd.read_csv(str(ROOT/"macro/v5/E_lhs.csv")); df = df[df.ok == True].reset_index(drop=True)
P = ["kappa","s_phi","lam","eta","gamma","I_sat","c_agent","n_agent","n_assist","n_auto","agent2035","omega2035","E2024"]
rng = np.random.default_rng(20261221); df["dummy"] = rng.random(len(df)); P2 = P + ["dummy"]
def eta2(x, y, bins):
    if x.nunique() <= 2: q = x.values
    else: q = pd.qcut(x.rank(method="first"), bins, labels=False).values
    m = y.mean(); g = pd.Series(y.values).groupby(q)
    return float(((g.mean() - m) ** 2 * g.size()).sum() / ((y - m) ** 2).sum())
rows = []
for out, col in (("dE2035", "u_dE_2035"), ("EAI2030", "u_EAI_2030")):
    for bins in (10, 20, 40):
        for k in P2:
            rows.append(dict(outcome=out, bins=bins, param=k, S1=eta2(df[k], df[col], bins)))
    bs = {k: [] for k in P2}
    for b in range(500):
        d = df.sample(len(df), replace=True, random_state=b).reset_index(drop=True)
        for k in P2: bs[k].append(eta2(d[k], d[col], 20))
    for k in P2:
        rows.append(dict(outcome=out, bins="boot20", param=k, S1=float(np.mean(bs[k])), lo=float(np.percentile(bs[k], 2.5)), hi=float(np.percentile(bs[k], 97.5))))
R = pd.DataFrame(rows); R.to_csv("K4_index_robustness.csv", index=False)
pv = R[R.bins != "boot20"].pivot_table(index="param", columns=["outcome", "bins"], values="S1").round(3)
print(pv.to_string()); print(R[R.bins == "boot20"].round(3).to_string())
