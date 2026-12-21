"""v9: (1) delivered-energy boundary for S1-S4; (2) rebound closure variants A/B/C. Frozen V4.3 code, patched copy in memory."""
import inspect, textwrap, numpy as np, pandas as pd, core as C, v43_model as VM
from params_sources import SECTOR_NAMES, REGION_NAMES
NS, NR = len(SECTOR_NAMES), len(REGION_NAMES); ELEC = SECTOR_NAMES.index("ELECTRICITY")
src = textwrap.dedent(inspect.getsource(VM.run)).replace("def run(", "def run_x(", 1)
old_Y = "Y = p.Ybase[k] * (p_prev ** (-p.eta) if feedback else 1.0) + (YP_prev if feedback else 0.0)"
assert old_Y in src
src = src.replace(old_Y, "Y = YF(p.Ybase[k], p_prev, p.eta, feedback) + (YP_prev if feedback else 0.0)")
old_E = "E_P = float(f_t @ L @ YP_in)"
assert old_E in src
src = src.replace(old_E, old_E + "\n        out.setdefault('Evec', []).append(f_t * (L @ Y))")
NSP = dict(VM.__dict__)
def YF_A(Yb, pp, eta, fb): return Yb * (pp ** (-eta) if fb else 1.0)
def YF_B(Yb, pp, eta, fb):   # nominal final expenditure fixed: same composition as A, rescaled so sum(p*Y) = sum(Ybase), by region
    if not fb: return Yb
    Y = Yb * pp ** (-eta); Y = Y.reshape(NR, NS); P = pp.reshape(NR, NS); B = Yb.reshape(NR, NS)
    return (Y * (B.sum(1) / (P * Y).sum(1))[:, None]).ravel()
def YF_C(Yb, pp, eta, fb):   # quantities fixed at base; the nominal saving is respent at base expenditure shares, by region
    if not fb: return Yb
    P = pp.reshape(NR, NS); B = Yb.reshape(NR, NS)
    sav = ((1 - P) * B).sum(1); sh = B / B.sum(1)[:, None]
    return (B + sh * sav[:, None] / P).ravel()
NSP["YF"] = YF_A; exec(src, NSP); run_x = NSP["run_x"]
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
p, kw = C.B.make_params(base, "S3", "base", budget_scale=C.UNC); ref = C.run(p, **kw); chk = run_x(p, **kw)
assert abs(ref["E_soc"][C.K[2035]] - chk["E_soc"][C.K[2035]]) < 1e-6
rows = []
for var, fn in (("A_current", YF_A), ("B_nominal_fixed", YF_B), ("C_saving_respent", YF_C)):
    NSP["YF"] = fn
    o = {}
    for kap in (0.0, 0.04):
        for s in ("S0", "S1", "S2", "S3", "S4"):
            p, kw = C.B.make_params(base, s, "base", budget_scale=C.UNC, kappa=kap); o[(s, kap)] = run_x(p, **kw)
    for s in ("S1", "S2", "S3", "S4"):
        for y in (2030, 2035):
            k = C.K[y]; r = {}
            for kap in (0.0, 0.04):
                a, b = o[(s, kap)], o[("S0", kap)]
                dv = a["Evec"][k] - b["Evec"][k]; dv = dv.reshape(NR, NS)
                dAI = a["E_AI"][k] - b["E_AI"][k]
                r[kap] = dict(full=a["E_soc"][k] - b["E_soc"][k], deliv=a["E_soc"][k] - b["E_soc"][k] - dv[:, ELEC].sum(), dAI=dAI,
                              elec=dv[:, ELEC].sum())
            for bnd in ("full", "deliv"):
                A0 = r[0.0][bnd]; S = (A0 - r[0.04][bnd]) / 0.04
                rows.append(dict(variant=var, scenario=s, year=y, boundary=bnd, dE_kappa0=A0, S=S, dE_at_0p04=r[0.04][bnd],
                                 kstar=A0 / S, dAI=r[0.0]["dAI"], kstar_AI=r[0.0]["dAI"] / S,
                                 elec_change_k0=r[0.0]["elec"], elec_change_k004=r[0.04]["elec"]))
R = pd.DataFrame(rows); R.to_csv("K9_boundary_rebound.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(4).to_string())
