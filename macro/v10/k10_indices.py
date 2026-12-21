"""v10: first-order indices on the delivered boundary from E_lhs_v10.csv (same estimator as v7 k4_indices)."""
import numpy as np, pandas as pd
df = pd.read_csv("E_lhs_v10.csv"); df = df[df.ok == True].reset_index(drop=True)
P = ["kappa","s_phi","lam","eta","gamma","I_sat","c_agent","n_agent","n_assist","n_auto","agent2035","omega2035","E2024","dummy"]
def eta2(x, y, bins):
    q = x.values if x.nunique() <= 2 else pd.qcut(x.rank(method="first"), bins, labels=False).values
    m = y.mean(); g = pd.Series(y.values).groupby(q)
    return float(((g.mean() - m) ** 2 * g.size()).sum() / ((y - m) ** 2).sum())
rows = []
def _main():
    global rows
    for out, col in (("dE2035", "dE_deliv_2035"), ("EAI2030", "EAI_2030"), ("dE2035_mixed", "dE_mixed_2035"), ("dE2035_nosupply", "dE_nosupply_2035")):
        for bins in (10, 20, 40):
            for k in P: rows.append(dict(outcome=out, bins=bins, param=k, S1=eta2(df[k], df[col], bins)))
        B = 500 if out in ("dE2035", "EAI2030") else 100
        bs = {k: [] for k in P}
        for b in range(B):
            d = df.sample(len(df), replace=True, random_state=b).reset_index(drop=True)
            for k in P: bs[k].append(eta2(d[k], d[col], 20))
        for k in P:
            rows.append(dict(outcome=out, bins="boot20", param=k, S1=float(np.mean(bs[k])), lo=float(np.percentile(bs[k], 2.5)), hi=float(np.percentile(bs[k], 97.5))))
    R = pd.DataFrame(rows); R.to_csv("K10_index_robustness.csv", index=False)
    print(R[R.bins == "boot20"].pivot_table(index="param", columns="outcome", values="S1").round(3).sort_values("dE2035", ascending=False).to_string())
    S = 16541.639  # delivered-boundary energy per unit kappa, S3 2035 (K9 grid)
    for c in ("dE_deliv_2035", "dE_mixed_2035", "dE_nosupply_2035", "dE_deliv_2030"): print(c, "share>0 %.3f" % (df[c] > 0).mean(), "median %.0f" % df[c].median(), "p5/p95 %.0f/%.0f" % tuple(df[c].quantile([.05, .95])))
    ks = df.dEAI_2035 / S + 0.455 * df.eta * df.lam * df.s_phi
    pos = df.dE_deliv_2035 > 0
    print("reduced-form classification agreement %.3f" % ((ks > df.kappa) == pos).mean())
    lo = df[(df.kappa <= 0.02)]; print("kappa<=0.02 share>0 %.3f n=%d" % ((lo.dE_deliv_2035 > 0).mean(), len(lo)))
    ev = df[(df.kappa <= 0.02) & (df.s_phi.between(0.02, 0.07))]; print("kappa<=0.02 & s_phi evidence share>0 %.3f n=%d" % ((ev.dE_deliv_2035 > 0).mean(), len(ev)))
    b88 = df[df.E2024 < 95]; print("88 base draws", len(b88), "EAI2030>465 growth rule %.3f, level rule %.3f" % ((b88.EAI_2030 > 465).mean(), (b88.EAI_2030_level > 465).mean()))
    print("EAI2030 >465 all draws %.3f" % (df.EAI_2030 > 465).mean())
    print(df.E2024.value_counts().head())

if __name__ == "__main__":
    _main()
