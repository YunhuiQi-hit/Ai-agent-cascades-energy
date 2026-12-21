"""A2. Unconstrained 2030/2035 demand vs IEA projection across gamma (recalibrated I_2025 each time)."""
import numpy as np, pandas as pd, core as C
rows = []
for tag, E in (("main", None), ("EAI88", None)):
    raw = C.raw_base(tag, n_agent=C.N_FINAL)
    for g in np.round(np.arange(0.20, 0.61, 0.01), 2):
        try:
            base = C.B.prepare_intensity(raw, gamma=float(g))
        except ValueError as e:
            rows.append(dict(base=tag, gamma=g, err=str(e)[:60])); continue
        for s in ("S1", "S2", "S3", "S4"):
            p, kw = C.B.make_params(base, s, "base", budget_scale=C.UNC); o = C.run(p, **kw)
            rows.append(dict(base=tag, gamma=g, scenario=s, E30=o["E_AI"][C.K[2030]], E35=o["E_AI"][C.K[2035]]))
df = pd.DataFrame(rows); df.to_csv("A2_gamma_unconstrained.csv", index=False)
for tag in ("main", "EAI88"):
    d = df[(df.base == tag) & df.scenario.notna()]
    mx = d.groupby("gamma")[["E30", "E35"]].max()
    g30 = mx.index[(mx.E30 <= 465)].min(); g35 = mx.index[(mx.E35 <= 650)].min()
    g30_S1 = d[d.scenario == "S1"].set_index("gamma").E30; g30s1 = g30_S1.index[g30_S1 <= 465].min()
    print(tag, "all four <= IEA 2030 at gamma >=", g30, "; 2035 >=", g35, "; S1/S2 2030 >=", g30s1)
