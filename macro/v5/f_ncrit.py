"""F. How large must n_agent be for cascades to matter? S3 template, unconstrained, intensity calibration held fixed
(calibration on S1 with measured n), n_assist/n_auto at S3 values."""
import numpy as np, pandas as pd, core as C
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
rows = []
for c in (4.0, 50.0):
    for g in (0.20, 0.30, 0.50):
        b = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL), gamma=g, c_agent=c)
        ref = None
        for n in [0.0, 0.026, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            p, kw = C.B.make_params(b, "S3", "base", budget_scale=C.UNC, n_agent=n); o = C.run(p, **kw)
            E = o["E_AI"][C.K[2035]]; ref = E if n == 0 else ref
            rows.append(dict(c_agent=c, gamma=g, n_agent=n, n_eff_2035=o["n"][C.K[2035]], E_AI_2035=E, add_vs_n0=E - ref,
                             add_pct=(E / ref - 1) * 100))
df = pd.DataFrame(rows); df.to_csv("F_n_critical.csv", index=False)
print(df[(df.c_agent == 4) & (df.gamma == 0.30)].round(3).to_string())
for (c, g), d in df.groupby(["c_agent", "gamma"]):
    d = d.sort_values("n_agent")
    n10 = np.interp(10, d.add_pct, d.n_agent); n100 = np.interp(100, d.add_vs_n0, d.n_agent)
    print(f"c={c:g} gamma={g}: n_agent for +10% 2035 AI electricity = {n10:.2f}; for +100 TWh = {n100:.2f}; measured adds {d[d.n_agent==0.026].add_vs_n0.iloc[0]:.1f} TWh")
