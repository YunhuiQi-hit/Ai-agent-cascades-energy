"""v9: delivered-energy boundary series for Fig. 5 (all scenarios, tiers, years) and S3 kappa* grid on that boundary."""
import numpy as np, pandas as pd, core as C
import k9  # reuses patched run_x (prints its own tables)
run_x, NR, NS, ELEC = k9.run_x, k9.NR, k9.NS, k9.ELEC
k9.NSP["YF"] = k9.YF_A
base = k9.base
def go(s, t, **ov):
    p, kw = C.B.make_params(base, s, t, budget_scale=C.UNC, **ov); return run_x(p, **kw)
rows = []
for t in ("low", "base", "high"):
    o0 = go("S0", t)
    for s in ("S1", "S2", "S3", "S4"):
        o = go(s, t)
        for k, y in enumerate(C.YEARS):
            dv = (o["Evec"][k] - o0["Evec"][k]).reshape(NR, NS); el = dv[:, ELEC].sum()
            dAI = o["E_AI"][k] - o0["E_AI"][k]; dP = o["E_P"][k] - o0["E_P"][k]; dN = o["E_nonAI"][k] - o0["E_nonAI"][k]
            rows.append(dict(scenario=s, tier=t, year=y, dE_AI=dAI, dE_P=dP, dE_nonAI=dN, dE_power_conv=el,
                             dE_full=dAI + dP + dN, dE_deliv=dAI + dP + dN - el))
D = pd.DataFrame(rows); D.to_csv("K9_series.csv", index=False)
print(D[(D.year == 2035) & (D.tier == "base")].round(1).to_string())
g = []
for eta in (0.6, 0.8, 1.0):
    for sp in (0.02, 0.035, 0.05, 0.07, 0.10, 0.15):
        r = {}
        for kap in (0.0, 0.04):
            o0 = go("S0", "base", kappa=kap); o = go("S3", "base", kappa=kap, eta=eta, s_phi=sp); r[kap] = (o, o0)
        for y in (2030, 2035):
            k = C.K[y]; v = {}
            for kap, (o, o0) in r.items():
                el = (o["Evec"][k] - o0["Evec"][k]).reshape(NR, NS)[:, ELEC].sum()
                v[kap] = o["E_soc"][k] - o0["E_soc"][k] - el
            dAI = r[0.0][0]["E_AI"][k] - r[0.0][1]["E_AI"][k]; S = (v[0.0] - v[0.04]) / 0.04
            g.append(dict(eta=eta, s_phi=sp, year=y, kstar=v[0.0] / S, kAI=dAI / S, S=S))
G = pd.DataFrame(g)
for y in (2030, 2035):
    q = G[G.year == y]; X = (q.eta * q.s_phi).values; A = np.vstack([np.ones_like(X), X]).T
    c, *_ = np.linalg.lstsq(A, q.kstar.values, rcond=None); G.loc[G.year == y, "a"] = c[1]; G.loc[G.year == y, "c0"] = c[0]
    print(y, "kstar_deliv = %.4f + %.3f eta s_phi" % tuple(c), "R2", 1 - ((q.kstar - A @ c) ** 2).sum() / ((q.kstar - q.kstar.mean()) ** 2).sum())
G.to_csv("K9_kstar_grid_deliv.csv", index=False)
