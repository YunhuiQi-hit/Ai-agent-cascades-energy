"""K (v7). Analyses deferred in v6, all on the frozen V4.3 code (no source file changed; patched copies live in memory only).
 K1  n_agent x c_agent map of 2035 AI electricity and break-even kappa* (S3 structure, unconstrained, gamma 0.30)
 K2  non-linear efficiency response: f_t = f0 (1 - kappa * g(d)), g(d) = dbar (d/dbar)^theta, theta in {0.5, 1, 2}
 K3  sector heterogeneity: where the kappa saving accrues, and kappa* if savings occur only in industry or only in services
Outputs: K1_map.csv, K2_nonlinear.csv, K3_sector_saving.csv, K3_sector_kstar.csv"""
import inspect, textwrap, numpy as np, pandas as pd, core as C
import v43_model as VM
from params_sources import SECTOR_NAMES, REGION_NAMES
NS, NR = len(SECTOR_NAMES), len(REGION_NAMES)

# ---- patched run: same code, f_t line generalised, saving vector exported -------------------------------
src = textwrap.dedent(inspect.getsource(VM.run))
src = src.replace("def run(", "def run_x(", 1)
src = src.replace("f_t = p.f0 * (1.0 - p.kappa * d)",
                  "gd = G(d)\n        f_t = p.f0 * (1.0 - p.kappa * gd)\n        out.setdefault('Svec', []).append(p.f0 * gd * (L @ (Y - (YP_prev if feedback else 0.0))))")
assert "gd = G(d)" in src
NSP = dict(VM.__dict__); NSP["G"] = lambda d: d
exec(src, NSP); run_x = NSP["run_x"]

def runs(base, s, y, sc=C.UNC, **ov):
    """dE_soc relative to S0 at kappa = 0 and 0.04 with the patched run (G as currently set)."""
    r = {}
    for kap in (0.0, 0.04):
        o = {}
        for sc_ in ("S0", s):
            p, kw = C.B.make_params(base, sc_, "base", budget_scale=sc, kappa=kap, **ov)
            o[sc_] = run_x(p, **kw)
        r[kap] = o
    k = C.K[y]
    A = r[0.0][s]["E_soc"][k] - r[0.0]["S0"]["E_soc"][k]
    Bt = (A - (r[0.04][s]["E_soc"][k] - r[0.04]["S0"]["E_soc"][k])) / 0.04
    dAI = r[0.0][s]["E_AI"][k] - r[0.0]["S0"]["E_AI"][k]
    return dict(A=A, S=Bt, kstar=A / Bt, kstar_AI=dAI / Bt, E_AI=r[0.0][s]["E_AI"][k], Svec=r[0.0][s]["Svec"][k], out=r[0.0][s])

# sanity: identity G reproduces the frozen model exactly
base0 = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
chk = runs(base0, "S3", 2035)
p, kw = C.B.make_params(base0, "S3", "base", budget_scale=C.UNC, kappa=0.0); o_ref = C.run(p, **kw)
assert abs(chk["out"]["E_soc"][C.K[2035]] - o_ref["E_soc"][C.K[2035]]) < 1e-6
print("patched run reproduces frozen model; S3 2035 kappa* =", round(chk["kstar"], 4))

# ---- K1 -------------------------------------------------------------------------------------------------
rows = []
for c in (1.0, 4.0, 15.0, 50.0):
    b = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL), 0.30, c_agent=c)
    for n in (0.0, 0.0251, 0.044, 0.10, 0.20, 0.30, 0.43, 0.60):
        r = runs(b, "S3", 2035, n_agent=n)
        rows.append(dict(c_agent=c, n_agent=n, E_AI_2035=r["E_AI"], kstar_2035=r["kstar"], kstar_AI_2035=r["kstar_AI"], S_2035=r["S"]))
K1 = pd.DataFrame(rows); K1.to_csv("K1_map.csv", index=False)
print(K1.pivot(index="n_agent", columns="c_agent", values="kstar_2035").round(3))
print(K1.pivot(index="n_agent", columns="c_agent", values="E_AI_2035").round(0))

# ---- K2 -------------------------------------------------------------------------------------------------
dS3 = chk["out"]  # need dbar: adoption-weighted mean increment in 2035 for S3; recompute d from the run inputs
p3, kw3 = C.B.make_params(base0, "S3", "base", budget_scale=C.UNC)
x35 = p3.x_bar / (1 + np.exp(-p3.nu * (2035 - p3.t0))); x24 = p3.x_bar / (1 + np.exp(-p3.nu * (2024 - p3.t0)))
dbar = float(np.mean(x35 - x24))
rows = []
for th in (0.5, 1.0, 2.0):
    NSP["G"] = (lambda th: (lambda d: dbar * np.sign(d) * (np.abs(d) / dbar) ** th))(th)
    for s in ("S1", "S3"):
        for y in (2030, 2035):
            r = runs(base0, s, y)
            rows.append(dict(theta=th, scenario=s, year=y, kstar=r["kstar"], kstar_AI=r["kstar_AI"], S=r["S"], dE_at_kappa_used=None))
NSP["G"] = lambda d: d
K2 = pd.DataFrame(rows); K2["dbar_2035_S3"] = dbar; K2.to_csv("K2_nonlinear.csv", index=False)
print(K2.round(4).to_string())

# ---- K3 -------------------------------------------------------------------------------------------------
IND = ["MIN_ENERGY", "MIN_OTHER", "FOOD", "TEXT_WOOD_PAPER", "REFINING", "CHEM_PLASTIC", "NONMETAL_MIN", "METALS",
       "MACH_VEHICLES", "ELECTRONICS", "ELECTRICITY", "GAS_WATER_WASTE", "CONSTRUCTION"]
MFG = ["FOOD", "TEXT_WOOD_PAPER", "REFINING", "CHEM_PLASTIC", "NONMETAL_MIN", "METALS", "MACH_VEHICLES", "ELECTRONICS"]
SRV = ["TRADE_HOTELS", "TRANSPORT", "ICT", "FIN_REALEST_BUS", "PUBLIC_EDU_HEALTH", "OTHER_SERVICES"]
rows, rk = [], []
for s in ("S1", "S3"):
    for y in (2030, 2035):
        r = runs(base0, s, y)
        Sv = r["Svec"].reshape(NR, NS)  # region-major, sector inner (tau is tiled by region)
        sec = Sv.sum(0)
        for j, nm in enumerate(SECTOR_NAMES):
            rows.append(dict(scenario=s, year=y, sector=nm, S_TWh_per_unit_kappa=sec[j], share=sec[j] / sec.sum()))
        for g, L_ in (("all", SECTOR_NAMES), ("all except electricity", [x for x in SECTOR_NAMES if x != "ELECTRICITY"]), ("industry incl. energy", IND), ("manufacturing", MFG), ("services", SRV)):
            Sg = sum(sec[SECTOR_NAMES.index(x)] for x in L_)
            rk.append(dict(scenario=s, year=y, group=g, S_group=Sg, share_of_S=Sg / sec.sum(), kstar_if_only_group=r["A"] / Sg))
pd.DataFrame(rows).to_csv("K3_sector_saving.csv", index=False)
K3 = pd.DataFrame(rk); K3.to_csv("K3_sector_kstar.csv", index=False)
print(K3.round(4).to_string())
