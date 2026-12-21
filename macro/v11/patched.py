"""In-memory variants of the frozen V4.3 run (no source file changed). Flags:
 MODE_RES: mode-resolved cascades, C/(1-n_eff) = sum_m s_m c_m/(1-n_m)
 GBREAK: factor applied to gamma after 2030 (1 = frozen model)
 FIXBASE: v11 auxiliary run; base-year external (human-initiated) demand fixed at E_inf_base, so cascades in 2024 add on top
          instead of being absorbed by the base-year normalisation E_inf_base*(1-n)
Exports out['Evec'] = f_t * (L @ Y) by region-sector for boundary accounts."""
import inspect, textwrap, numpy as np, v43_model as VM
from params_sources import SECTOR_NAMES, REGION_NAMES
NS, NR = len(SECTOR_NAMES), len(REGION_NAMES)
SEC = {k: SECTOR_NAMES.index(k) for k in SECTOR_NAMES}
FLAGS = dict(MODE_RES=False, GBREAK=1.0, FIXBASE=False)
src = textwrap.dedent(inspect.getsource(VM.run)).replace("def run(", "def run_x(", 1)
reps = [("n, C = float(s @ p.n_m), float(s @ p.c_m)",
         "C = float(s @ p.c_m)\n        n = (1.0 - C / float(np.sum(s * p.c_m / (1.0 - p.n_m)))) if FLAGS['MODE_RES'] else float(s @ p.n_m)"),
        ("e = C * np.exp(-p.gamma * (t - tb)) * p.pue[k]",
         "e = C * np.exp(-p.gamma * (min(t - tb, 2030 - tb) + FLAGS['GBREAK'] * max(t - 2030, 0))) * p.pue[k]"),
        ("scale = p.E_inf_base * (1 - n) / (B * e)", "scale = p.E_inf_base * (1 - (0.0 if FLAGS['FIXBASE'] else n)) / (B * e)"),
        ("E_P = float(f_t @ L @ YP_in)", "E_P = float(f_t @ L @ YP_in)\n        out.setdefault('Evec', []).append(f_t * (L @ Y))")]
for a, b in reps:
    assert src.count(a) == 1, a; src = src.replace(a, b)
NSP = dict(VM.__dict__); NSP["FLAGS"] = FLAGS; exec(src, NSP); run_x = NSP["run_x"]
def sector_change(o, o0, k, names):
    dv = (o["Evec"][k] - o0["Evec"][k]).reshape(NR, NS)
    return float(sum(dv[:, SEC[x]].sum() for x in names))
