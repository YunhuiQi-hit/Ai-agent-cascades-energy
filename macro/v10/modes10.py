"""v10: (1) materiality thresholds (1, 5, 10, 20% of 2035 S3 AI electricity) for mode-mixed vs mode-resolved cascades;
(2) structural dependence of the demand peak (gamma halved after 2030; no usage saturation)."""
import numpy as np, pandas as pd, core as C, patched as PT
C.run = PT.run_x
def eai(base, n, s="S3", y=2035, **ov):
    p, kw = C.B.make_params(base, s, "base", budget_scale=C.UNC, n_agent=n, **ov); return PT.run_x(p, **kw)["E_AI"][C.K[y]]
rows = []
NG = np.round(np.arange(0, 0.601, 0.005), 3)
for g in (0.20, 0.30):
    for c in (1.0, 4.0, 15.0, 50.0):
        b = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL), g, c_agent=c)
        for mode in (False, True):
            PT.FLAGS["MODE_RES"] = mode
            E0 = eai(b, 0.0); vals = np.array([eai(b, n) for n in NG]) / E0 - 1
            r = dict(gamma=g, c_agent=c, mode="resolved" if mode else "mixed", E0=E0)
            for thr in (0.01, 0.05, 0.10, 0.20):
                j = np.argmax(vals >= thr); r[f"n_{int(thr*100)}pct"] = float(np.interp(thr, vals[j-1:j+1], NG[j-1:j+1])) if vals[-1] >= thr else np.nan
            for n in (0.0251, 0.0326, 0.044, 0.097, 0.125, 0.43):
                r[f"inc_at_{n}"] = float(np.interp(n, NG, vals))
            rows.append(r)
PT.FLAGS["MODE_RES"] = False
T = pd.DataFrame(rows); T.to_csv("M10_mode_thresholds.csv", index=False)
pd.set_option("display.width", 250); print(T.round(4).to_string())
# peak dependence
b = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
pk = []
for lab, gb, isat in (("frozen", 1.0, None), ("gamma halved after 2030", 0.5, None), ("no usage saturation (I_sat=1000)", 1.0, 1000.0), ("both", 0.5, 1000.0)):
    PT.FLAGS["GBREAK"] = gb
    with C.pr_patch(**({"I_sat_base": isat} if isat else {})):
        bb = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
        for s in ("S1", "S3"):
            p, kw = C.B.make_params(bb, s, "base", budget_scale=C.UNC); o = PT.run_x(p, **kw)
            e = o["E_AI"]; k = int(np.argmax(e))
            pk.append(dict(case=lab, scenario=s, peak_year=C.YEARS[k], peak=e[k], E2030=e[C.K[2030]], E2035=e[C.K[2035]]))
PT.FLAGS["GBREAK"] = 1.0
PK = pd.DataFrame(pk); PK.to_csv("M10_peak.csv", index=False); print(PK.round(1).to_string())
