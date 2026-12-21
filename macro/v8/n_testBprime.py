"""N (v8). Post hoc test B': model energy-weighted growth 2025->2026 (S1, unconstrained, by tier) for test B'."""
import numpy as np, core as C
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL), 0.30)
R = C.grid(base, scen=["S0","S1"], tiers=["low","base","high"], budget_scale=C.UNC)
for t in ["low","base","high"]:
    p,o,_=R[("S1",t)]
    print(t, sorted(k for k in o if not k.startswith('_'))[:30]) if t=="low" else None
    E=o["E_ext"] if "E_ext" in o else None
    print(t, "E_ext", None if E is None else (E[1]/E[0], E[2]/E[1]), "E_AI", o["E_AI"][1]/o["E_AI"][0], o["E_AI"][2]/o["E_AI"][1])
