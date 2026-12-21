"""G. Placeholder n (assist 0.05, auto 0.10, agent 0.6 / 0.95 in S3-S4) vs measured, unconstrained main + budget."""
import numpy as np, pandas as pd, core as C
meas = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
old = dict(C.NWC["assist"]), dict(C.NWC["auto"])
C.NWC["assist"].update(point=0.05, high=0.05); C.NWC["auto"].update(point=0.10, high=0.10)
ph = C.B.prepare_intensity(C.raw_base(n_agent=dict(point=0.6, low=0.3, high=0.95, beta=80.2)))
rows = []
for lab, base, nwc in (("placeholder", ph, ((0.05,) * 2, (0.10,) * 2)), ("measured", meas, None)):
    if nwc is None:
        C.NWC["assist"].update(old[0]); C.NWC["auto"].update(old[1])
    for mode, sc in (("unconstrained", C.UNC), ("IEA_budget", 1.0)):
        for t in ("low", "base", "high"):
            R = C.grid(base, tiers=[t], budget_scale=sc)
            for s in ("S1", "S2", "S3", "S4"):
                p, o, _ = R[(s, t)]
                rows.append(dict(n=lab, mode=mode, tier=t, scenario=s, n_eff35=o["n"][C.K[2035]],
                                 Epot35=o["E_pot"][C.K[2035]], EAI35=o["E_AI"][C.K[2035]], dE35=C.dE(R, s, t, 2035)))
C.NWC["assist"].update(old[0]); C.NWC["auto"].update(old[1])
df = pd.DataFrame(rows); df.to_csv("G_placeholder.csv", index=False)
pv = df.pivot_table(index=["mode", "tier", "scenario"], columns="n", values=["EAI35", "dE35", "Epot35"]).round(0)
print(pv.to_string())
