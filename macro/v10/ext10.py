"""v10: ED Fig. 3 (pass-through lambda) and ED Fig. 4 (K1 n x c map, K2 non-linear response) on the delivered boundary
(power-sector energy change excluded). Same designs as v5 d_lambda_orth.py and v7 k_extra.py; frozen code, in-memory patch."""
import numpy as np, pandas as pd, core as C, patched as PT
src = PT.src.replace("f_t = p.f0 * (1.0 - p.kappa * d)", "f_t = p.f0 * (1.0 - p.kappa * G(d))")
assert "G(d)" in src
NSP = dict(PT.NSP); NSP["G"] = lambda d: d; exec(src, NSP); C.run = NSP["run_x"]
EL = ["ELECTRICITY"]
def ddel(R, s, y):
    k = C.K[y]; o = R[(s, "base")][1]; o0 = R[("S0", "base")][1]
    return C.dE(R, s, "base", y) - PT.sector_change(o, o0, k, EL)
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
# ---- lambda
rows = []
for mode, sc in (("unconstrained", C.UNC), ("IEA_budget", 1.0)):
    for lam in (0, 0.25, 0.5, 0.75, 1.0):
        for s in ("S1", "S2", "S3", "S4"):
            sp = C.B.scenario_spec(s, base["n_agent"])["s_phi"]
            R = C.grid(base, scen=["S0", s], tiers=["base"], budget_scale=sc, s_phi=lam * sp)
            for y in (2030, 2035):
                rows.append(dict(mode=mode, lam=lam, scenario=s, year=y, dE_mixed=C.dE(R, s, "base", y), dE_deliv=ddel(R, s, y),
                                 dE_AI=C.dE(R, s, "base", y, "E_AI")))
L = pd.DataFrame(rows); L.to_csv("C10_lambda_deliv.csv", index=False)
print(L.pivot_table(index=["mode", "year", "lam"], columns="scenario", values="dE_deliv").round(0).to_string())
# ---- K1 / K2 helpers
def runs(b, s, y, sc=C.UNC, **ov):
    v = {}
    for kap in (0.0, 0.04):
        R = C.grid(b, scen=["S0", s], tiers=["base"], budget_scale=sc, kappa=kap, **ov); v[kap] = (R, ddel(R, s, y))
    S = (v[0.0][1] - v[0.04][1]) / 0.04; R0 = v[0.0][0]; k = C.K[y]
    dAI = C.dE(R0, s, "base", y, "E_AI")
    return dict(A=v[0.0][1], S=S, kstar=v[0.0][1] / S, kstar_AI=dAI / S, E_AI=R0[(s, "base")][1]["E_AI"][k])
chk = runs(base, "S3", 2035); print("S3 2035 delivered kappa* (check 0.054):", round(chk["kstar"], 4))
rows = []
for c in (1.0, 4.0, 15.0, 50.0):
    b = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL), 0.30, c_agent=c)
    for n in (0.0, 0.0251, 0.044, 0.10, 0.20, 0.30, 0.43, 0.60):
        r = runs(b, "S3", 2035, n_agent=n)
        rows.append(dict(c_agent=c, n_agent=n, E_AI_2035=r["E_AI"], kstar_2035=r["kstar"], kstar_AI_2035=r["kstar_AI"], S_2035=r["S"]))
K1 = pd.DataFrame(rows); K1.to_csv("K10_map_deliv.csv", index=False)
print(K1.pivot(index="n_agent", columns="c_agent", values="kstar_2035").round(3))
p3, kw3 = C.B.make_params(base, "S3", "base", budget_scale=C.UNC)
x35 = p3.x_bar / (1 + np.exp(-p3.nu * (2035 - p3.t0))); x24 = p3.x_bar / (1 + np.exp(-p3.nu * (2024 - p3.t0)))
dbar = float(np.mean(x35 - x24)); rows = []
for th in (0.5, 1.0, 2.0):
    NSP["G"] = (lambda th: (lambda d: dbar * np.sign(d) * (np.abs(d) / dbar) ** th))(th)
    for s in ("S1", "S3"):
        for y in (2030, 2035):
            r = runs(base, s, y); rows.append(dict(theta=th, scenario=s, year=y, kstar=r["kstar"], kstar_AI=r["kstar_AI"], S=r["S"]))
NSP["G"] = lambda d: d
K2 = pd.DataFrame(rows); K2.to_csv("K10_nonlinear_deliv.csv", index=False); print(K2.round(4).to_string())
