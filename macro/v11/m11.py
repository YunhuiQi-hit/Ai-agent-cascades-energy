"""v11: (1) why the mode-resolved 10% threshold rises at c_agent = 50 (base-year normalisation; auxiliary run with fixed
base-year external demand); (2) exact runs for the firm-hours mapping h; (3) ED Table 3 and ED Fig. 2 on the power-excluded
boundary. Frozen code, in-memory patch (patched.py)."""
import json, numpy as np, pandas as pd, core as C, patched as PT
C.run = PT.run_x
EL = ["ELECTRICITY"]
def pex(R, s, t, y):
    k = C.K[y]; o = R[(s, t)][1]; o0 = R[("S0", t)][1]
    return C.dE(R, s, t, y) - PT.sector_change(o, o0, k, EL)
out = {}
# ---- (1) thresholds with fixed base-year external demand, and agentic cost shares
NG = np.round(np.arange(0, 0.601, 0.005), 3)
def eai(b, n):
    p, kw = C.B.make_params(b, "S3", "base", budget_scale=C.UNC, n_agent=n); o = PT.run_x(p, **kw)
    return o["E_AI"][C.K[2035]], o
rows = []
for g in (0.20, 0.30):
    for c in (1.0, 4.0, 15.0, 50.0):
        b = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL), g, c_agent=c)
        p, kw = C.B.make_params(b, "S3", "base", budget_scale=C.UNC)
        sh = {y: PT.NSP["mode_shares"](p, C.K[y]) for y in (2024, 2035)}
        cs = {y: float(sh[y][2] * p.c_m[2] / (sh[y] @ p.c_m)) for y in sh}
        for fix in (False, True):
            for mode in (False, True):
                PT.FLAGS.update(MODE_RES=mode, FIXBASE=fix)
                E0, o0 = eai(b, 0.0); vals = np.array([eai(b, n)[0] for n in NG]) / E0 - 1
                trs = o0["E_train_exec"][C.K[2035]] / E0
                r = dict(gamma=g, c_agent=c, mode="resolved" if mode else "mixed", base="fixed external" if fix else "frozen normalisation",
                         agent_cost_share_2024=cs[2024], agent_cost_share_2035=cs[2035], agent_share_2024=float(sh[2024][2]),
                         agent_share_2035=float(sh[2035][2]), training_share_2035=trs)
                j = np.argmax(vals >= 0.10); r["n_10pct"] = float(np.interp(0.10, vals[j-1:j+1], NG[j-1:j+1])) if vals[-1] >= 0.10 else np.nan
                r["inc_at_0.0251"] = float(np.interp(0.0251, NG, vals)); r["inc_at_0.125"] = float(np.interp(0.125, NG, vals))
                rows.append(r)
PT.FLAGS.update(MODE_RES=False, FIXBASE=False)
T = pd.DataFrame(rows); T.to_csv("M11_threshold_source.csv", index=False)
pd.set_option("display.width", 250); print(T.round(4).to_string())
# ---- (2) exact h runs: S3 2035, kappa* at s_phi = lam*s_firm/h; critical kappa_firm = h*kappa*
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
def kstar(sp):
    v = {}
    for kap in (0.0, 0.04):
        R = C.grid(base, scen=["S0", "S3"], tiers=["base"], budget_scale=C.UNC, kappa=kap, s_phi=sp); v[kap] = pex(R, "S3", "base", 2035)
    return v[0.0] / ((v[0.0] - v[0.04]) / 0.04)
hr = []
for sf in (0.035, 0.06):
    for lam in (1.0, 0.5):
        for h in (0.1, 0.25, 0.5, 1.0):
            ks = kstar(lam * sf / h)
            hr.append(dict(s_firm=sf, lam=lam, h=h, s_phi_model=lam * sf / h, kappa_firm_eq_0p02_model_kappa=0.02 / h, kstar_model=ks,
                           crit_kappa_firm_exact=h * ks, crit_kappa_firm_formula=h * 0.0289 + 0.455 * 0.8 * lam * sf))
H = pd.DataFrame(hr); H.to_csv("H11_firm_hours.csv", index=False); print(H.round(4).to_string())
# ---- (3) ED Table 3 (recal per row) and ED Fig. 2 on the power-excluded boundary
rows = []
for n in (0.0, 0.0251, 0.0326, 0.044, 0.097, 0.106, 0.125, 0.17, 0.43):
    nd = dict(C.N_FINAL, point=n, low=n, high=n); b = C.B.prepare_intensity(C.raw_base(n_agent=nd))
    R = C.grid(b, scen=["S0", "S1", "S3"], tiers=["base"], budget_scale=C.UNC)
    rows.append(dict(n_agent=n, S3_dE_mixed=C.dE(R, "S3", "base", 2035), S3_dE_pex=pex(R, "S3", "base", 2035),
                     S1_dE_mixed=C.dE(R, "S1", "base", 2035), S1_dE_pex=pex(R, "S1", "base", 2035),
                     S3_EAI=R[("S3", "base")][1]["E_AI"][C.K[2035]]))
J = pd.DataFrame(rows); J.to_csv("J11_n_tiers_pex.csv", index=False); print(J.round(1).to_string())
old = dict(C.NWC["assist"]), dict(C.NWC["auto"])
C.NWC["assist"].update(point=0.05, high=0.05); C.NWC["auto"].update(point=0.10, high=0.10)
ph = C.B.prepare_intensity(C.raw_base(n_agent=dict(point=0.6, low=0.3, high=0.95, beta=80.2)))
R = C.grid(ph, scen=["S0", "S3"], tiers=["base"], budget_scale=C.UNC)
gp = dict(placeholder_S3_dE_pex=pex(R, "S3", "base", 2035), placeholder_S3_dE_mixed=C.dE(R, "S3", "base", 2035),
          placeholder_EAI=R[("S3", "base")][1]["E_AI"][C.K[2035]], placeholder_neff=float(R[("S3", "base")][1]["n"][C.K[2035]]))
C.NWC["assist"].update(old[0]); C.NWC["auto"].update(old[1])
json.dump(gp, open("G11_placeholder_pex.json", "w"), indent=1); print(gp)
