"""v9: two IEA calibration rules when the 2024 base changes. Rule G (current): 2025 growth fixed at +50%.
Rule L: 2025 level fixed at the IEA 155 TWh, i.e. growth = 155/E_2024 - 1. Unconstrained, base tier, all scenarios."""
import pandas as pd, core as C, build_params as BP
rows = []
_mp = BP.make_params
def _mp_unc(*a, **k):
    k.setdefault("budget_scale", C.UNC); return _mp(*a, **k)
g0 = BP.PR["AIDC_growth_2025"]["value"]
for tag, E24 in (("main", 103.0), ("EAI88", 88.0)):
    for rule in ("G_growth50", "L_level155"):
        BP.PR["AIDC_growth_2025"]["value"] = g0 if rule == "G_growth50" else 155.0 / E24 - 1.0
        BP.make_params = _mp_unc
        base = C.B.prepare_intensity(C.raw_base(tag, n_agent=C.N_FINAL))
        BP.make_params = _mp
        R = C.grid(base, budget_scale=C.UNC)
        for (s, t), (p, o, kw) in R.items():
            if t != "base": continue
            for y in (2025, 2030, 2035):
                k = C.K[y]
                rows.append(dict(E2024=E24, rule=rule, scenario=s, year=y, E_AI=o["E_AI"][k], ratio_IEA=o["E_AI"][k] / {2025: 155, 2030: 465, 2035: 650}[y],
                                 dE_soc=C.dE(R, s, t, y), I25=base["intensity_calibration"]["I_2025"]))
BP.PR["AIDC_growth_2025"]["value"] = g0
D = pd.DataFrame(rows); D.to_csv("K9_iea_rules.csv", index=False)
print(D[D.year > 2024].pivot_table(index=["E2024", "rule", "year"], columns="scenario", values="E_AI").round(0).to_string())
print(D[D.year == 2030].groupby(["E2024", "rule"]).ratio_IEA.agg(["min", "max"]).round(2))
