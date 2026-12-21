"""A. Unconstrained demand as main model; IEA budget as stress test. Base years 103 / 88 (89 approx)."""
import json, numpy as np, pandas as pd, core as C
out = {}
rows = []
IEA = {2030: 465.0, 2035: 650.0}
def setting(tag, E_AI=None, n=C.N_FINAL):
    raw = C.raw_base(tag, n_agent=n)
    if E_AI is not None: raw["E_AI_2024"] = E_AI
    return C.B.prepare_intensity(raw)
bases = {"103": setting("main"), "88": setting("EAI88"), "89(approx: 88 MRIO, E_AI=89)": setting("EAI88", 89.0)}
for bk, base in bases.items():
    for mode, sc in (("unconstrained", C.UNC), ("IEA_budget", 1.0)):
        R = C.grid(base, budget_scale=sc)
        for (s, t), (p, o, kw) in R.items():
            h = C.hits(p, o)
            for y in (2025, 2030, 2035):
                k = C.K[y]
                rows.append(dict(base=bk, mode=mode, scenario=s, tier=t, year=y, E_AI=o["E_AI"][k],
                                 E_pot_total=o["E_pot"][k] + p.E_train[k], IEA_budget=p.E_budget[k] if sc == 1 else
                                 p.E_budget[k] / sc, psi=o["psi"][k], constrained=bool(h[k]),
                                 dE_soc=C.dE(R, s, t, y), dE_AI=C.dE(R, s, t, y, "E_AI"),
                                 dE_nonAI=C.dE(R, s, t, y, "E_nonAI"), dE_P=C.dE(R, s, t, y, "E_P"),
                                 I25=base["intensity_calibration"]["I_2025"]))
df = pd.DataFrame(rows); df.to_csv("A_unconstrained_vs_budget.csv", index=False)
u = df[(df["mode"] == "unconstrained")]
u = u.assign(ratio_to_IEA=u.E_AI / u.IEA_budget)
print(u[(u.tier == "base") & (u.year.isin([2030, 2035]))][["base", "scenario", "year", "E_AI", "IEA_budget", "ratio_to_IEA", "dE_soc"]].round(2).to_string())
print(u[(u.year == 2030) & (u.scenario != "S0")].groupby(["base", "tier"]).apply(lambda g: (g.ratio_to_IEA.min(), g.ratio_to_IEA.max()), include_groups=False))
b = df[(df["mode"] == "IEA_budget") & (df.base == "103") & (df.tier == "base") & (df.year == 2035)]
print(b[["scenario", "E_AI", "dE_soc"]].round(1).to_string())
