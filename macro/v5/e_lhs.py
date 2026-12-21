"""E. Latin hypercube joint exploration (uniform coverage of plausible ranges; shares are NOT probabilities).
Structure: S3 template (S0 reference) with every listed parameter overridden; unconstrained main model, plus the
IEA-budget stress test.  I_2025 recalibrated for every draw (gamma, c_agent, base year change the 2025 path)."""
import numpy as np, pandas as pd, time, core as C
N, SEED = 3000, 20261216
rng = np.random.default_rng(SEED)
P = {  # name: (low, high, transform)
    "kappa": (0.0, 0.06, None), "s_phi": (0.02, 0.15, None), "lam": (0.0, 1.0, None), "eta": (0.6, 1.0, None),
    "gamma": (0.20, 0.50, None), "I_sat": (4.0, 21.0, None), "c_agent": (np.log(1), np.log(50), "exp"),
    "n_agent": (0.0177, 0.0326, None), "n_assist": (0.0, 0.018, None), "n_auto": (0.0, 0.017, None),
    "agent2035": (0.20, 0.70, None), "omega2035": (0.10, 0.40, None), "E2024": (0.0, 1.0, None)}
names = list(P); d = len(names)
u = (np.argsort(rng.random((N, d)), axis=0) + rng.random((N, d))) / N   # LHS
X = {}
for j, k in enumerate(names):
    lo, hi, tr = P[k]; v = lo + u[:, j] * (hi - lo); X[k] = np.exp(v) if tr == "exp" else v
X["E2024"] = np.where(X["E2024"] < 0.5, 88.0, 103.0)
raws = {88.0: C.raw_base("EAI88"), 103.0: C.raw_base("main")}
rows = []; t0 = time.time()
for i in range(N):
    x = {k: float(X[k][i]) for k in names}
    raw = dict(raws[x["E2024"]]); raw["n_agent"] = dict(C.N_FINAL, point=x["n_agent"], high=x["n_agent"])
    C.NWC["assist"].update(point=x["n_assist"], high=x["n_assist"]); C.NWC["auto"].update(point=x["n_auto"], high=x["n_auto"])
    r = dict(x)
    try:
        with C.pr_patch(I_sat_base=x["I_sat"], omega_train_2035=x["omega2035"]):
            base = C.B.prepare_intensity(raw, gamma=x["gamma"], c_agent=x["c_agent"])
            ov = dict(kappa=x["kappa"], s_phi=x["lam"] * x["s_phi"], eta=x["eta"], agent2035=x["agent2035"])
            for mode, sc in (("u", C.UNC), ("b", 1.0)):
                R = C.grid(base, scen=["S0", "S3"], tiers=["base"], budget_scale=sc, **ov)
                p, o, _ = R[("S3", "base")]
                for y in (2030, 2035):
                    r[f"{mode}_EAI_{y}"] = o["E_AI"][C.K[y]]; r[f"{mode}_dE_{y}"] = C.dE(R, "S3", "base", y)
                    r[f"{mode}_dEAI_{y}"] = C.dE(R, "S3", "base", y, "E_AI")
                r[f"{mode}_ncon"] = int(C.hits(p, o)[1:].sum())
            r["I25"] = base["intensity_calibration"]["I_2025"]; r["ok"] = True
    except ValueError as e:
        r["ok"] = False; r["err"] = str(e)[:80]
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv("E_lhs.csv", index=False)
print("seconds", round(time.time() - t0, 1), "ok", df.ok.sum(), "/", N)
