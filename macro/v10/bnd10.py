"""v10: S1-S4 2035 on three exclusion sets: power only (main), power + refining + gas/heat/water, all energy supply."""
import pandas as pd, core as C, patched as PT
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
SETS = {"power": ["ELECTRICITY"], "power+refining+gas/heat": ["ELECTRICITY", "REFINING", "GAS_WATER_WASTE"],
        "all energy supply": ["ELECTRICITY", "REFINING", "GAS_WATER_WASTE", "MIN_ENERGY"]}
rows = []
for y in (2030, 2035):
    for s in ("S1", "S2", "S3", "S4"):
        o = {}
        for kap in (0.0, 0.04):
            for sc in ("S0", s):
                p, kw = C.B.make_params(base, sc, "base", budget_scale=C.UNC, kappa=kap); o[(sc, kap)] = PT.run_x(p, **kw)
        ks = {"S1": .06, "S2": .06, "S3": .04, "S4": .06}[s]; k = C.K[y]
        for nm, L in SETS.items():
            v = {kap: o[(s, kap)]["E_soc"][k] - o[("S0", kap)]["E_soc"][k] - PT.sector_change(o[(s, kap)], o[("S0", kap)], k, L) for kap in (0.0, 0.04)}
            S = (v[0.0] - v[0.04]) / 0.04
            rows.append(dict(year=y, scenario=s, exclusion=nm, dE=v[0.0] - ks * S, kstar=v[0.0] / S, S=S))
D = pd.DataFrame(rows); D.to_csv("B10_boundary_sets.csv", index=False)
print(D.pivot_table(index=["year", "exclusion"], columns="scenario", values=["dE", "kstar"]).round(3).to_string())
