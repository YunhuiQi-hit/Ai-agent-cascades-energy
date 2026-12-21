"""H. Recall-corrected n_agent as macro sensitivity: point 0.046 (S0-S2), upper 0.101 (S3-S4); recalibrated."""
import pandas as pd, core as C
rows = []
for lab, n in (("v5 main 0.0251/0.0326", C.N_FINAL), ("recall 0.046/0.101", dict(C.N_FINAL, point=0.046, low=0.036, high=0.101)),
               ("recall, no R2-L 0.035/0.035", dict(C.N_FINAL, point=0.035, high=0.035)), ("unknown=1 0.110/0.110", dict(C.N_FINAL, point=0.110, high=0.110))):
    base = C.B.prepare_intensity(C.raw_base(n_agent=n))
    for mode, sc in (("unconstrained", C.UNC), ("IEA_budget", 1.0)):
        R = C.grid(base, tiers=["base"], budget_scale=sc)
        for s in ("S1", "S2", "S3", "S4"):
            p, o, _ = R[(s, "base")]
            rows.append(dict(setting=lab, mode=mode, scenario=s, I25=base["intensity_calibration"]["I_2025"],
                             EAI30=o["E_AI"][C.K[2030]], EAI35=o["E_AI"][C.K[2035]], dE35=C.dE(R, s, "base", 2035)))
df = pd.DataFrame(rows); df.to_csv("H_recall_sensitivity.csv", index=False)
print(df[df["mode"] == "unconstrained"].pivot_table(index="setting", columns="scenario", values=["EAI30", "EAI35", "dE35"]).round(1).to_string())
