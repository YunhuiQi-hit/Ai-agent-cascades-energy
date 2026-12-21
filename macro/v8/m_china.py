"""M (v8). China adoption sensitivity (china_relative = 0.80) under the v5 main configuration (unconstrained)."""
import core as C
raw = C.raw_base(n_agent=C.N_FINAL)
print(sorted(raw.keys()))
out = {}
for tag, adopt in (("main", raw["adopt"]), ("china080", C.B.adoption_block(china_relative=0.80))):
    r = dict(raw, adopt=adopt)
    base = C.B.prepare_intensity(r, 0.30)
    R = C.grid(base, scen=["S0", "S1", "S3"], tiers=["base"], budget_scale=C.UNC)
    out[tag] = {s: (C.dE(R, s, "base", 2035), R[(s, "base")][1]["E_AI"][C.K[2035]]) for s in ("S1", "S3")}
    print(tag, out[tag], "CHN rel", adopt["rel"]["CHN"])
for s in ("S1", "S3"):
    print(s, "dE diff", out["china080"][s][0] - out["main"][s][0], "E_AI diff", out["china080"][s][1] - out["main"][s][1])
