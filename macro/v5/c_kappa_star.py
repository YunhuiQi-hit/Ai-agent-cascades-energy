"""B. Exact break-even kappa*. kappa enters only f_t = f0(1 - kappa d_t); adoption d_t, served share psi, prices
and output do not depend on kappa, so dE_soc(kappa) = A_t - kappa*B_t exactly.  kappa*_t = A_t/B_t, two runs.
A_t = dE_AI + dE_rebound + dE_P(kappa=0); B_t = (dE(0) - dE(k))/k = (f0 . d_t)^T L Y_t.
Also: rebound coefficient a_t = dE_rebound/(B_t * eta * s_phi)  ->  kappa* = kappa*_AI + a_t*eta*lambda*s_phi."""
import numpy as np, pandas as pd, core as C
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
def one(s, t, y, sc, **ov):
    r = {}
    for kap in (0.0, 0.04, 0.08):
        R = C.grid(base, scen=["S0", s], tiers=[t], budget_scale=sc, kappa=kap, **ov)
        r[kap] = {k: C.dE(R, s, t, y, k) for k in ("E_soc", "E_AI", "E_nonAI", "E_P")}
    A = r[0.0]["E_soc"]; Bt = (r[0.0]["E_soc"] - r[0.04]["E_soc"]) / 0.04
    lin_err = r[0.08]["E_soc"] - (A - 0.08 * Bt)
    return dict(A=A, B=Bt, kstar=A / Bt, lin_err=lin_err, dE_AI=r[0.0]["E_AI"], rebound=r[0.0]["E_nonAI"],
                spill=r[0.0]["E_P"], kstar_AI=r[0.0]["E_AI"] / Bt, kstar_rebound=r[0.0]["E_nonAI"] / Bt,
                kstar_spill=r[0.0]["E_P"] / Bt)
rows = []
for mode, sc in (("unconstrained", C.UNC), ("IEA_budget", 1.0)):
    for s in ("S1", "S2", "S3", "S4"):
        for y in (2030, 2035):
            spec = C.B.scenario_spec(s, base["n_agent"])
            d = one(s, "base", y, sc)
            d.update(mode=mode, scenario=s, year=y, eta=spec["eta"], s_phi=spec["s_phi"], kappa_used=spec["kappa"],
                     a=d["rebound"] / (d["B"] * spec["eta"] * spec["s_phi"]))
            rows.append(d)
df = pd.DataFrame(rows); df.to_csv("B_kappa_star.csv", index=False)
pd.set_option("display.width", 250)
print(df[["mode", "scenario", "year", "kstar", "kstar_AI", "kstar_rebound", "kstar_spill", "a", "kappa_used", "lin_err", "B"]].round(4).to_string())
# grid check of the reduced form kappa* = kAI + a*eta*s_phi on S3 structure, 2035 / 2030, unconstrained
g = []
for y in (2030, 2035):
    for eta in (0.6, 0.8, 1.0):
        for sp in (0.02, 0.035, 0.05, 0.07, 0.10, 0.15):
            d = one("S3", "base", y, C.UNC, eta=eta, s_phi=sp)
            g.append(dict(year=y, eta=eta, s_phi=sp, kstar=d["kstar"], kAI=d["kstar_AI"], a=d["rebound"] / (d["B"] * eta * sp)))
g = pd.DataFrame(g); g.to_csv("B_kappa_star_grid_S3.csv", index=False)
print(g.groupby("year")[["kAI", "a"]].agg(["min", "max"]).round(4))
for y in (2030, 2035):
    gg = g[g.year == y]; X = np.c_[np.ones(len(gg)), gg.eta * gg.s_phi]
    b, *_ = np.linalg.lstsq(X, gg.kstar, rcond=None); r2 = 1 - ((gg.kstar - X @ b) ** 2).sum() / ((gg.kstar - gg.kstar.mean()) ** 2).sum()
    print(y, "kstar = %.4f + %.3f*eta*s_phi  R2=%.4f" % (b[0], b[1], r2))
