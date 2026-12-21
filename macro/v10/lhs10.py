"""v10 LHS: same design, seed and draws as v5 E_lhs, rerun with sector accounts so the 2035 effect is available on the
delivered boundary (power sector excluded) and on the wider boundary (all energy-supply sectors excluded); plus, for draws
with the 88 TWh base, 2030 demand under the level rule (2025 fixed at 155 TWh)."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
import numpy as np, pandas as pd, time, core as C, build_params as BP, patched as PT
C.run = PT.run_x
N, SEED = 3000, 20261216
rng = np.random.default_rng(SEED)
P = {"kappa": (0.0, 0.06, None), "s_phi": (0.02, 0.15, None), "lam": (0.0, 1.0, None), "eta": (0.6, 1.0, None),
    "gamma": (0.20, 0.50, None), "I_sat": (4.0, 21.0, None), "c_agent": (np.log(1), np.log(50), "exp"),
    "n_agent": (0.0177, 0.0326, None), "n_assist": (0.0, 0.018, None), "n_auto": (0.0, 0.017, None),
    "agent2035": (0.20, 0.70, None), "omega2035": (0.10, 0.40, None), "E2024": (0.0, 1.0, None)}
names = list(P); d = len(names)
u = (np.argsort(rng.random((N, d)), axis=0) + rng.random((N, d))) / N
X = {}
for j, k in enumerate(names):
    lo, hi, tr = P[k]; v = lo + u[:, j] * (hi - lo); X[k] = np.exp(v) if tr == "exp" else v
X["E2024"] = np.where(X["E2024"] < 0.5, 88.0, 103.0)
dummy = np.random.default_rng(SEED + 1).random(N)
raws = {88.0: C.raw_base("EAI88"), 103.0: C.raw_base("main")}
SUPPLY = ["MIN_ENERGY", "REFINING", "ELECTRICITY", "GAS_WATER_WASTE"]
g0 = BP.PR["AIDC_growth_2025"]["value"]; _mp = BP.make_params
def _mp_unc(*a, **k):
    k.setdefault("budget_scale", C.UNC); return _mp(*a, **k)
rows = []; t0 = time.time()
for i in range(N):
    x = {k: float(X[k][i]) for k in names}; x["dummy"] = dummy[i]
    raw = dict(raws[x["E2024"]]); raw["n_agent"] = dict(C.N_FINAL, point=x["n_agent"], high=x["n_agent"])
    C.NWC["assist"].update(point=x["n_assist"], high=x["n_assist"]); C.NWC["auto"].update(point=x["n_auto"], high=x["n_auto"])
    r = dict(x)
    try:
        with C.pr_patch(I_sat_base=x["I_sat"], omega_train_2035=x["omega2035"]):
            base = C.B.prepare_intensity(raw, gamma=x["gamma"], c_agent=x["c_agent"])
            ov = dict(kappa=x["kappa"], s_phi=x["lam"] * x["s_phi"], eta=x["eta"], agent2035=x["agent2035"])
            R = C.grid(base, scen=["S0", "S3"], tiers=["base"], budget_scale=C.UNC, **ov)
            p, o, _ = R[("S3", "base")]; o0 = R[("S0", "base")][1]
            for y in (2030, 2035):
                k = C.K[y]; full = C.dE(R, "S3", "base", y)
                r[f"EAI_{y}"] = o["E_AI"][k]; r[f"dE_mixed_{y}"] = full; r[f"dEAI_{y}"] = C.dE(R, "S3", "base", y, "E_AI")
                r[f"dE_deliv_{y}"] = full - PT.sector_change(o, o0, k, ["ELECTRICITY"])
                r[f"dE_nosupply_{y}"] = full - PT.sector_change(o, o0, k, SUPPLY)
            if x["E2024"] == 88.0:
                BP.PR["AIDC_growth_2025"]["value"] = 155.0 / 88.0 - 1; BP.make_params = _mp_unc
                try:
                    bL = C.B.prepare_intensity(raw, gamma=x["gamma"], c_agent=x["c_agent"])
                finally:
                    BP.make_params = _mp; BP.PR["AIDC_growth_2025"]["value"] = g0
                RL = C.grid(bL, scen=["S3"], tiers=["base"], budget_scale=C.UNC, **ov)
                r["EAI_2030_level"] = RL[("S3", "base")][1]["E_AI"][C.K[2030]]
            r["ok"] = True
    except ValueError as e:
        r["ok"] = False; r["err"] = str(e)[:80]
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv("E_lhs_v10.csv", index=False)
print("seconds", round(time.time() - t0, 1), "ok", df.ok.sum(), "/", N)
old = pd.read_csv(str(ROOT/"macro/v5/E_lhs.csv"))
print("check vs v5 mixed 2035 max abs diff", float((old.u_dE_2035 - df.dE_mixed_2035).abs().max()))
