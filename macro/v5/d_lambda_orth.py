"""C. Price pass-through lambda: p_t = 1 - lambda (phi . d_t)^T L.  phi = labour share * s_phi enters only here,
so lambda is exactly equivalent to s_phi -> lambda*s_phi (no code change).
D. Orthogonal design: agent share 2035 {0.20, 0.70} x cascade {measured, off}, economic parameters fixed at the S3
values (kappa 0.04, s_phi 0.07, eta 0.8, rho_P 0), n at point values, intensity calibration shared."""
import numpy as np, pandas as pd, core as C
base = C.B.prepare_intensity(C.raw_base(n_agent=C.N_FINAL))
rows = []
for mode, sc in (("unconstrained", C.UNC), ("IEA_budget", 1.0)):
    for lam in (0, 0.25, 0.5, 0.75, 1.0):
        for s in ("S1", "S2", "S3", "S4"):
            sp = C.B.scenario_spec(s, base["n_agent"])["s_phi"]
            R = C.grid(base, scen=["S0", s], tiers=["base"], budget_scale=sc, s_phi=lam * sp)
            for y in (2030, 2035):
                rows.append(dict(mode=mode, lam=lam, scenario=s, year=y, dE_soc=C.dE(R, s, "base", y),
                                 dE_AI=C.dE(R, s, "base", y, "E_AI"), dE_nonAI=C.dE(R, s, "base", y, "E_nonAI")))
L = pd.DataFrame(rows); L.to_csv("C_lambda.csv", index=False)
print(L[(L.year == 2035)].pivot_table(index=["mode", "lam"], columns="scenario", values="dE_soc").round(0))
print(L[(L.year == 2030)].pivot_table(index=["mode", "lam"], columns="scenario", values="dE_soc").round(0))

# ---- D orthogonal
orig = dict(C.NWC["assist"]), dict(C.NWC["auto"])
rows = []
for mode, sc in (("unconstrained", C.UNC), ("IEA_budget", 1.0)):
    for a35 in (0.20, 0.70):
        for casc in ("measured", "off"):
            if casc == "off":
                C.NWC["assist"].update(point=0.0, high=0.0); C.NWC["auto"].update(point=0.0, high=0.0)
                nag = 0.0
            else:
                C.NWC["assist"].update(orig[0]); C.NWC["auto"].update(orig[1]); nag = C.N_FINAL["point"]
            # S3 economics (kappa .04, s_phi .07, eta .8, rho 0); agent share overridden; S3 spec uses n_agent high -> override
            R = C.grid(base, scen=["S0", "S3"], tiers=["base"], budget_scale=sc, agent2035=a35, n_agent=nag)
            p, o, _ = R[("S3", "base")]
            for y in (2030, 2035):
                rows.append(dict(mode=mode, agent2035=a35, cascade=casc, year=y, E_AI=o["E_AI"][C.K[y]],
                                 n_eff=o["n"][C.K[y]], dE_soc=C.dE(R, "S3", "base", y),
                                 dE_AI=C.dE(R, "S3", "base", y, "E_AI"), dE_nonAI=C.dE(R, "S3", "base", y, "E_nonAI")))
C.NWC["assist"].update(orig[0]); C.NWC["auto"].update(orig[1])
D = pd.DataFrame(rows); D.to_csv("D_orthogonal.csv", index=False)
print(D.round(3).to_string())
for mode in ("unconstrained", "IEA_budget"):
    for y in (2030, 2035):
        d = D[(D["mode"] == mode) & (D.year == y)].set_index(["agent2035", "cascade"])
        for v in ("E_AI", "dE_soc"):
            a = d[v]
            agent = a[(0.7, "off")] - a[(0.2, "off")]; casc20 = a[(0.2, "measured")] - a[(0.2, "off")]
            casc70 = a[(0.7, "measured")] - a[(0.7, "off")]
            print(mode, y, v, "agent share effect (cascade off) %.1f; cascade effect @20%% %.2f @70%% %.2f; interaction %.2f"
                  % (agent, casc20, casc70, casc70 - casc20))
