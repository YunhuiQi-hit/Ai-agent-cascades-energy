"""V4.3 tests: V4.2 suite (unchanged checks, one PASS/FAIL per line) + usage-intensity index I_t."""
import dataclasses
import numpy as np
from v43_model import Params, run, year_excitation, potential_year, n_star_finite

rng = np.random.default_rng(1)
R, S = 2, 3
N, years = R * S, np.arange(2024, 2036)
T = len(years)
_A = rng.uniform(0.02, 0.12, (N, N)); _A *= 0.6 / np.abs(np.linalg.eigvals(_A)).max()
_Y0, _F = rng.uniform(50, 150, N), rng.uniform(0.5, 3.0, N)
ok = lambda c: "PASS" if c else "FAIL"


def P(**kw):
    p = Params(
        years=years, A=_A, f0=_F, Ybase=np.outer(1.02 ** np.arange(T), _Y0),
        tau=np.tile([0.2, 1.0, 3.0], R), x_bar=np.tile([0.3, 0.6, 0.9], R),
        t0=np.repeat([2026.0, 2029.0], S), nu=0.6, hh_adopt=np.linspace(1.0, 3.0, T), w_hh=0.4,
        agent_share=0.05 + 0.40 / (1 + np.exp(-0.5 * (years - 2030))), assist_frac=0.6,
        n_m=np.array([0.05, 0.15, 0.9]), c_m=np.array([1.0, 1.5, 4.0]), gamma=0.25,
        pue=np.linspace(1.3, 1.2, T), beta=365.0, E_inf_base=80.0,
        E_train=np.linspace(40, 120, T), E_budget=np.linspace(200, 900, T),
        eta=0.5, phi=np.tile([0.02, 0.05, 0.10], R), kappa=np.tile([0.05, 0.02, 0.0], R),
        rho_P=0.3, w_P=np.tile([0.5, 0.3, 0.2], R) / R)
    return dataclasses.replace(p, **kw) if kw else p


base = run(P())
tightP = P(E_budget=np.linspace(170, 200, T)); tight = run(tightP)

print("== Structural tests carried over from V4")
for nm, o, pp in [("base", base, P()), ("tight", tight, tightP)]:
    tot = o["E_run_ext"] + o["E_run_desc"] + o["E_train_exec"]
    print(f"  T1 budget ({nm}): max excess {np.max(tot - pp.E_budget):.2e}", ok(np.all(tot <= pp.E_budget + 1e-9)))
print("  T2 identity:", ok(np.allclose(base["E_soc"], base["E_nonAI"] + base["E_AI"] + base["E_P"])))
o2 = run(P(rho_P=3.0))
fd = np.argmax(~np.isclose(base["E_soc"], o2["E_soc"]))
print(f"  T3 spill-over first differs in {years[fd]}", ok(fd == 1))
off = run(P(), feedback=False)
print("  T5 feedback off -> f0' L Ybase:",
      ok(np.allclose(off["E_nonAI"], [_F @ off["L"] @ P().Ybase[k] for k in range(T)])))
print(f"  T6a base-year potential {base['E_pot'][0]:.6f} vs 80", ok(abs(base["E_pot"][0] - 80) < 1e-9))
print("  T6b task-scale x10 invariant:", ok(np.allclose(run(P(tau=P().tau * 10, hh_adopt=P().hh_adopt * 10))["E_soc"], base["E_soc"])))

print("== R1 exogenous jump with n = 0 (reviewer A1)")
E_desc, _ = year_excitation(h0=0.0, r_ext=2.0, n=0.0, beta=365.0, cap=np.inf)
print(f"  potential = {2.0 + E_desc} (V4 gave 1.99726)", ok(abs(E_desc) < 1e-12))
o_n0 = run(P(n_m=np.zeros(3), E_budget=np.full(T, 1e9)))
print("  full model, n=0: E_pot == E_ext every year:", ok(np.allclose(o_n0["E_pot"], o_n0["E_ext"])))

print("== R2 budget tightens then recovers")
bud = np.linspace(200, 900, T).copy(); bud[4:7] = 150.0
rP = P(E_budget=bud); rr = run(rP)
tot = rr["E_run_ext"] + rr["E_run_desc"] + rr["E_train_exec"]
unc = run(P(E_budget=np.full(T, 1e9)))
print("  budget respected:", ok(np.all(tot <= bud + 1e-9)),
      f"| psi in dip years {np.round(rr['psi'][4:7],3)}")
gap = np.abs(rr["E_run_ext"] + rr["E_run_desc"] - (unc["E_run_ext"] + unc["E_run_desc"]))[8:]
print(f"  AI inference after recovery vs never-constrained path: max gap {gap.max():.3f} TWh "
      "(nonzero only via lagged price/spill-over feedback)")
rr_nf = run(rP, feedback=False); unc_nf = run(P(E_budget=np.full(T, 1e9)), feedback=False)
g2 = np.abs((rr_nf["E_run_ext"] + rr_nf["E_run_desc"]) - (unc_nf["E_run_ext"] + unc_nf["E_run_desc"]))[8:]
print(f"  same without economic feedback: max gap {g2.max():.2e}", ok(g2.max() < 1e-6))

print("== R3 n > 1 with binding budget: fluid rule vs stochastic Hawkes with thinning")


def stoch(mu_ev, n, beta, cap_ev, years_=2, reps=40, dt_frac=40):
    dt = 1.0 / (beta * dt_frac)
    steps = int(round(years_ / dt))
    h = np.zeros(reps)
    run_desc = np.zeros((reps, years_))
    for s_ in range(steps):
        y = int(s_ * dt)
        ext = rng.poisson(mu_ev * dt, reps)
        desc = rng.poisson(h * dt)
        keep = np.minimum(1.0, cap_ev / np.maximum(h, 1e-12))
        desc_run = rng.binomial(desc, keep)
        run_desc[:, y] += desc_run
        h = h * np.exp(-beta * dt) + beta * n * (ext + desc_run)
    return run_desc.mean(0), h.mean()


scale = 2000.0                                      # events per TWh
for n_, E_ext_, B_ in [(1.10, 1.0, 2.0), (0.80, 1.0, 3.0), (1.30, 1.0, 1.5)]:
    cap = B_ - E_ext_
    h = 0.0; fl = []
    for _ in range(2):
        d, h = year_excitation(h, E_ext_, n_, 365.0, cap); fl.append(d)
    sim, h_sim = stoch(E_ext_ * scale, n_, 365.0, cap * scale)
    rel = np.max(np.abs(np.array(fl) - sim / scale) / np.maximum(np.array(fl), 1e-9))
    print(f"  n={n_}, ext={E_ext_}, budget={B_}: fluid desc {np.round(fl,3)}, stochastic "
          f"{np.round(sim/scale,3)}, h_end fluid {h:.3f} vs {h_sim/scale:.3f}; max rel err {rel:.3f}",
          ok(rel < 0.03))
    pot = potential_year(E_ext_, 0.0, n_, 365.0)
    print(f"      unconstrained potential first year = {pot:.3g} TWh (V4 would scale state from this)")

print("== R4 base-year normalisation (reviewer A3)")
print(f"  2024 mean price index = {base['price_mean'][0]:.12f}", ok(abs(base["price_mean"][0] - 1) < 1e-12))
fz = run(P(E_budget=np.full(T, 1e9)), freeze_adoption=True)
print("  adoption frozen at 2024: price stays 1 every year:", ok(np.allclose(fz["price_mean"], 1.0)))

print("== Edge cases")
tr = np.full(T, 500.0); tr[:2] = 40.0          # base year stays observable; overshoot from 2026
eb = run(P(E_train=tr, E_budget=np.full(T, 300.0)))
print("  training > budget: total AI <= budget:", ok(np.all(eb["E_AI"] <= 300 + 1e-9)),
      f"| inference run = {eb['E_run_ext'][3] + eb['E_run_desc'][3]:.1f}")
d0, hend = year_excitation(h0=5.0, r_ext=0.0, n=0.5, beta=365.0, cap=np.inf)
print(f"  E_ext=0 with inherited excitation: descendants still run ({d0:.4f} TWh = 5/(beta(1-n)) "
      f"= {5/(365*0.5):.4f})", ok(abs(d0 - 5 * (1 - np.exp(-182.5)) / 182.5) < 1e-9))
print(f"  n_real vs n (tight): {np.round(tight['n_real'][-3:],3)} vs {np.round(tight['n'][-3:],3)} "
      "(reported, no inequality imposed)")

print("== n_star: reviewer stress case and model path")
print(f"  E_ext=1, lambda0=2.5 (h0=1.5), B=1000: stationary 0.99900, finite "
      f"{n_star_finite(1.0, 1.5, 1000.0, 365.0)[0]:.5f}")
print("  base path, max |n*_fin - n*_stat| =",
      f"{np.max(np.abs(base['n_star_fin'] - base['n_star_stat'])):.4f}")
for k in [0, 6, 11]:
    print(f"  {years[k]}: n={base['n'][k]:.3f} n*_stat={base['n_star_stat'][k]:.3f} "
          f"n*_fin={base['n_star_fin'][k]:.3f} E_run={base['E_run_ext'][k]+base['E_run_desc'][k]:.1f}")

print("== Round-3 fixes")
from v43_model import growth_decomposition, validate
from scipy.integrate import solve_ivp

# (1) exact growth decomposition, including supercritical years
for nm, pp in [("subcritical", P(E_budget=np.full(T, 1e9))),
               ("supercritical", P(n_m=np.array([0.05, 0.15, 2.5]), E_budget=np.full(T, 1e9)))]:
    o = run(pp); c = growth_decomposition(o, pp)
    resid = c["dlnE_pot"] - (c["dlnB"] + c["dlnC"] + c["minus_gamma"] + c["dlnPUE"] + c["dlnM"])
    print(f"  decomposition {nm}: max n={o['n'].max():.2f}, max |residual|={np.max(np.abs(resid)):.1e}",
          ok(np.max(np.abs(resid)) < 1e-10 and np.all(np.isfinite(c["dlnM"]))),
          f"| stationary reference defined in {int(np.isfinite(c['stationary_ref_minus_dln1mn']).sum())}/{T-1} steps")

# (2) n_star status on the reviewer's counterexamples
for args, want in [((10.0, 0.0, 5.0, 365.0), "exceeded"), ((0.0, 0.0, 50.0, 365.0), "none"),
                   ((1.0, 1.5, 1000.0, 365.0), "ok"), ((1.0, 0.0, 1000.0, 1.0), "above_bound")]:
    v, st = n_star_finite(*args)
    print(f"  n_star{args[:3]} -> {st} {v:.5f}" if st == "ok" else f"  n_star{args[:3]} -> {st}",
          ok(st == want))

# (3) base-year domain checks
for nm, kw in [("budget below observed use", dict(E_budget=np.full(T, 50.0))),
               ("n0 = 1.05", dict(n_m=np.array([1.05, 1.05, 1.05])))]:
    try:
        run(P(**kw)); print(f"  {nm}: not caught", ok(False))
    except ValueError as e:
        print(f"  {nm}: rejected ({str(e)[:70]}...)", ok(True))

# independent ODE check of the piecewise solver (as the reviewer did)
errs = []
for _ in range(120):
    n_ = rng.uniform(0, 1.5); beta_ = rng.uniform(5, 400); h0_ = rng.uniform(0, 5)
    r_ = rng.uniform(0, 3); cap_ = rng.uniform(0.05, 5)
    E, hE = year_excitation(h0_, r_, n_, beta_, cap_)
    f = lambda u, y: [-beta_ * y[0] + beta_ * n_ * (r_ + min(y[0], cap_)), min(y[0], cap_)]
    sol = solve_ivp(f, (0, 1), [h0_, 0.0], method="LSODA", rtol=1e-11, atol=1e-12, max_step=0.2 / beta_)
    errs.append(max(abs(sol.y[0, -1] - hE), abs(sol.y[1, -1] - E)))
print(f"  piecewise solver vs ODE integrator, 120 random cases: max abs err {max(errs):.1e}",
      ok(max(errs) < 1e-6))

# speed: 200 sectors, L reused
import time
N2 = 200; A2 = rng.uniform(0, 1, (N2, N2)); A2 *= 0.6 / np.abs(np.linalg.eigvals(A2)).max()
big = dataclasses.replace(P(), A=A2, f0=rng.uniform(0.5, 3, N2), Ybase=np.outer(1.02 ** np.arange(T), rng.uniform(50, 150, N2)),
      tau=rng.uniform(0.2, 3, N2), x_bar=rng.uniform(0.3, 0.9, N2), t0=rng.uniform(2026, 2029, N2),
      phi=rng.uniform(0, 0.1, N2), kappa=rng.uniform(0, 0.05, N2), w_P=np.full(N2, 1 / N2))
L2 = np.linalg.inv(np.eye(N2) - A2)
t_ = time.time()
for _ in range(20):
    run(big, L=L2)
print(f"  200 sectors x 12 years: {(time.time() - t_) / 20 * 1000:.0f} ms per run with L reused")

print("== V4.3 usage-intensity index I_t")
import v42_model as v42
I_path = 1.0 + 1.5 / (1 + np.exp(-0.8 * (years - 2027.0)))        # S-shaped, I_2024 normalised below
I_path = I_path / I_path[0]
ref = v42.run(v42.Params(**{f.name: getattr(P(), f.name) for f in dataclasses.fields(v42.Params)}))
same = all(np.array_equal(base[k], ref[k]) for k in ref if k not in ("L", "n_star_status")) \
    and base["n_star_status"] == ref["n_star_status"]
print("  I = 1: identical to V4.2 in every year and output:", ok(same))
oI = run(P(intensity=I_path)); oI10 = run(P(intensity=10 * I_path))
print("  I x 10: results unchanged (only I_t/I_0 enters):",
      ok(all(np.allclose(oI[k], oI10[k], rtol=1e-12, atol=1e-12) for k in oI if k not in ("L", "n_star_status"))))
for nm, pp in [("budget off", P(intensity=I_path, E_budget=np.full(T, 1e9))), ("budget on", P(intensity=I_path))]:
    o = run(pp); c = growth_decomposition(o, pp)
    resid = c["dlnE_pot"] - (c["dlnI"] + c["dlnB_breadth"] + c["dlnC"] + c["minus_gamma"] + c["dlnPUE"] + c["dlnM"])
    split = np.max(np.abs(c["dlnB"] - c["dlnI"] - c["dlnB_breadth"]))
    print(f"  six-term decomposition ({nm}): max |residual| {np.max(np.abs(resid)):.1e}, "
          f"max |dlnB - dlnI - dlnB~| {split:.1e}", ok(np.max(np.abs(resid)) < 1e-10 and split < 1e-12))
# same factor in B (V4.3) vs in e (via PUE path): only the E9 carry-over conversion differs
uP = dict(E_budget=np.full(T, 1e9))
inB = run(P(intensity=I_path, **uP)); inE = run(P(pue=P().pue * I_path, **uP))
rels = {k: np.max(np.abs(inB[k] - inE[k]) / np.abs(inE[k])) for k in ["E_pot", "E_AI", "E_soc"]}
print(f"  factor in B vs in e (beta=365): max rel diff E_pot {rels['E_pot']:.1e}, E_AI {rels['E_AI']:.1e}, "
      f"E_soc {rels['E_soc']:.1e}", ok(max(rels.values()) < 0.01))
inB1 = run(P(intensity=I_path, beta=5.0, **uP)); inE1 = run(P(pue=P().pue * I_path, beta=5.0, **uP))
print(f"      for reference at beta=5/yr: max rel diff E_pot "
      f"{np.max(np.abs(inB1['E_pot'] - inE1['E_pot']) / inE1['E_pot']):.1e} (difference grows with slow decay)")
for nm, bad in [("I_2027 = 0", np.where(years == 2027, 0.0, 1.0)), ("I_2030 < 0", np.where(years == 2030, -1.0, 1.0))]:
    try:
        run(P(intensity=bad)); print(f"  {nm}: not caught", ok(False))
    except ValueError as e:
        print(f"  {nm}: rejected ({str(e)[:50]}...)", ok(True))
fzI = run(P(intensity=I_path, E_budget=np.full(T, 1e9)), freeze_adoption=True)
fz0 = run(P(E_budget=np.full(T, 1e9)), freeze_adoption=True)
print("  adoption frozen: I frozen at 2024 too (same path as with I = 1):",
      ok(np.allclose(fzI["I_ratio"], 1.0) and np.allclose(fzI["E_soc"], fz0["E_soc"], rtol=1e-13)))
# calibration of I_2025 (step 0): exact, and refuses a budget-bound calibration year
from v43_model import calibrate_intensity, inference_growth_target
pc = P(E_budget=np.full(T, 1e9))
G_inf = inference_growth_target(1.5, pc.E_inf_base, pc.E_train[0], pc.E_train[1])
I25 = calibrate_intensity(pc, G_inf)
oc = run(dataclasses.replace(pc, intensity=np.r_[1.0, I25, np.full(T - 2, I25)]))
G_tot = (oc["E_pot"][1] + pc.E_train[1]) / (oc["E_pot"][0] + pc.E_train[0])
print(f"  calibrate I_2025 to total AI growth +50%: inference target x{G_inf:.4f}, I_2025={I25:.4f}, "
      f"model total growth x{G_tot:.6f}", ok(abs(G_tot - 1.5) < 1e-9))
try:
    calibrate_intensity(P(E_budget=np.r_[200.0, 150.0, np.full(T - 2, 1e9)]), G_inf)
    print("  budget-bound calibration year: not caught", ok(False))
except ValueError as e:
    print(f"  budget-bound calibration year: rejected ({str(e)[:45]}...)", ok(True))

print("== V4.3 I_sat as absolute level (I_2024 = 1), decision 2026-12-07")
from v43_model import logistic_intensity
Ip = logistic_intensity(years, I25, 4.0)
print(f"  logistic path: I_2024 = 1, I_2025 = I25, monotone, below I_sat (I_2035 = {Ip[-1]:.3f}):",
      ok(Ip[0] == 1.0 and abs(Ip[1] - I25) < 1e-12 and np.all(np.diff(Ip) > 0) and np.all(Ip < 4.0)))
g24, g25 = np.log(Ip[1] / Ip[0]), np.log(Ip[2] / Ip[1])
print(f"  2025 growth carried into 2026 (dlnI 2025 {g24:.4f}, 2026 {g25:.4f}, logistic so slightly lower):",
      ok(0 < g25 < g24 * 1.0001 and abs(g25 - g24) / g24 < 0.25))
ov = run(dataclasses.replace(pc, intensity=Ip, I_sat=4.0))
print("  run() accepts the path with I_sat set; identical to running without I_sat:",
      ok(np.array_equal(ov["E_soc"], run(dataclasses.replace(pc, intensity=Ip))["E_soc"])))
for nm, Is in [("I_sat = I_2025", I25), ("I_sat < I_2025 (low tier too low)", 0.9 * I25)]:
    try:
        logistic_intensity(years, I25, Is); print(f"  path builder, {nm}: not caught", ok(False))
    except ValueError as e:
        print(f"  path builder, {nm}: rejected ({str(e)[:40]}...)", ok(True))
for nm, Is in [("I_sat below I_2025", 0.9 * I25), ("I_sat below later path", 0.5 * (I25 + Ip[-1]))]:
    try:
        run(dataclasses.replace(pc, intensity=Ip, I_sat=Is)); print(f"  validate, {nm}: not caught", ok(False))
    except ValueError as e:
        print(f"  validate, {nm}: rejected ({str(e)[:40]}...)", ok(True))
print("  I_sat is relative to I_2024: scaling the whole path x10 with the same I_sat passes validate:",
      ok(np.allclose(run(dataclasses.replace(pc, intensity=10 * Ip, I_sat=4.0))["E_soc"], ov["E_soc"], rtol=1e-13)))
