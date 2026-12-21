"""J (v6). Unified n_agent tier table. The same n is used in every scenario (point = high = n; n_assist/n_auto at
the v5 WildChat values). Unconstrained main model, base tier. Two calibration conventions:
  recal: I_2025 recalibrated on S1 with this n (the v5 main-run convention; H_recall used it)
  fixed: I_2025 calibrated once with the v5 main n (0.0251); only n changes (F_n_critical convention) -> pure cascade effect
Outputs per scenario/year: E_inf (inference run), E_train, E_AI, dE_AI and dE_soc (both relative to S0 under the same n)."""
import pandas as pd, core as C
NS = [0.0, 0.0251, 0.0326, 0.044, 0.097, 0.106, 0.125, 0.17, 0.43]
fixed_base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
rows = []
for n in NS:
    nd = dict(C.N_FINAL, point=n, low=n, high=n)
    for conv in ("recal", "fixed"):
        if conv == "recal":
            base = C.B.prepare_intensity(C.raw_base(n_agent=nd))
        else:
            base = dict(fixed_base); base["n_agent"] = nd
        R = C.grid(base, tiers=["base"], budget_scale=C.UNC)
        for s in ("S1", "S2", "S3", "S4"):
            p, o, _ = R[(s, "base")]
            for y in (2030, 2035):
                k = C.K[y]
                rows.append(dict(n_agent=n, calib=conv, scenario=s, year=y, I25=base["intensity_calibration"]["I_2025"],
                                 n_eff=o["n"][k], E_inf=o["E_AI"][k] - o["E_train_exec"][k], E_train=o["E_train_exec"][k],
                                 E_AI=o["E_AI"][k], dE_AI=C.dE(R, s, "base", y, "E_AI"), dE_soc=C.dE(R, s, "base", y)))
df = pd.DataFrame(rows); df.to_csv("J_n_tiers.csv", index=False)
for conv in ("recal", "fixed"):
    for s in ("S1", "S3"):
        d = df[(df.calib == conv) & (df.scenario == s)].pivot_table(index="n_agent", columns="year", values=["E_inf", "E_train", "E_AI", "dE_soc"])
        print(f"\n== {conv} {s}"); print(d.round(1).to_string())
