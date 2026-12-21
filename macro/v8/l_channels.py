"""L (v8). Agent channels under one counterfactual convention, by cost of an agentic task.
S3 economics, unconstrained, gamma 0.30; usage intensity calibrated once per c_agent (on S1, measured n), then held
fixed so that only the varied setting changes. Cascade settings:
  all_off   : n_agent = n_assist = n_auto = 0 (base-year electricity then has no cascade share)
  agent_off : n_agent = 0, n_assist/n_auto at S3 values (0.018/0.017)
  measured  : n_agent = 0.0251;  recall : 0.044;  plus n_assist/n_auto at S3 values"""
import pandas as pd, core as C
orig = dict(C.NWC["assist"]), dict(C.NWC["auto"])
rows = []
for c in (1.0, 4.0, 15.0, 50.0):
    base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL), 0.30, c_agent=c)
    for a35 in (0.20, 0.70):
        for casc, nag in (("all_off", 0.0), ("agent_off", 0.0), ("measured", 0.0251), ("upper", 0.0326), ("recall", 0.044)):
            if casc == "all_off":
                C.NWC["assist"].update(point=0.0, high=0.0); C.NWC["auto"].update(point=0.0, high=0.0)
            else:
                C.NWC["assist"].update(orig[0]); C.NWC["auto"].update(orig[1])
            R = C.grid(base, scen=["S0", "S3"], tiers=["base"], budget_scale=C.UNC, agent2035=a35, n_agent=nag)
            p, o, _ = R[("S3", "base")]
            for y in (2030, 2035):
                rows.append(dict(c_agent=c, agent2035=a35, cascade=casc, year=y, E_AI=o["E_AI"][C.K[y]], n_eff=o["n"][C.K[y]],
                                 n_eff_2024=o["n"][0], dE_soc=C.dE(R, "S3", "base", y)))
C.NWC["assist"].update(orig[0]); C.NWC["auto"].update(orig[1])
D = pd.DataFrame(rows); D.to_csv("L_channels.csv", index=False)
out = []
for c in (1.0, 4.0, 15.0, 50.0):
    d = D[(D.c_agent == c) & (D.year == 2035)].set_index(["agent2035", "cascade"]).E_AI
    out.append(dict(c_agent=c, E_AI_S3=d[(0.7, "measured")],
        share_effect_agent_off=d[(0.7, "agent_off")] - d[(0.2, "agent_off")],
        agent_casc_20=d[(0.2, "measured")] - d[(0.2, "agent_off")], agent_casc_70=d[(0.7, "measured")] - d[(0.7, "agent_off")],
        agent_casc_70_upper=d[(0.7, "upper")] - d[(0.7, "agent_off")], agent_casc_70_recall=d[(0.7, "recall")] - d[(0.7, "agent_off")],
        all_casc_70=d[(0.7, "measured")] - d[(0.7, "all_off")], all_casc_20=d[(0.2, "measured")] - d[(0.2, "all_off")]))
T = pd.DataFrame(out); T.to_csv("L_channels_summary.csv", index=False); print(T.round(1).to_string())
