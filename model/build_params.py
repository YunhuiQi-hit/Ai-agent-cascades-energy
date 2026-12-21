"""Assemble a v43_model.Params object from data + literature parameters.

    base = build_base(data_dir)            # MRIO, tau, adoption fits (data-dependent, done once)
    p, kw = make_params(base, "S3", "base") # Params + run() kwargs for one scenario x budget tier
    out = run(p, **kw)

Data discovery under data_dir (missing pieces fall back to flagged stand-ins):
  IOT_2024_ixi.zip                    EXIOBASE 3.11.2
  aei/  (any AEI release folders)     Anthropic Economic Index CSVs incl. O*NET task statements
  oews/ or nat4d_M2024_dl.xlsx        BLS OEWS May 2024 national industry-specific
  micro_results.json                  n_agent replacement interface (see N_AGENT_DEFAULT)
"""
import json
import os
import numpy as np

from v43_model import Params, calibrate_intensity, inference_growth_target, logistic_intensity
import params_sources as S
from params_sources import PARAMS as PR, YEARS, REGION_NAMES, SECTOR_NAMES
import data_exio
import data_tau

T = len(YEARS)
NR, NS = len(REGION_NAMES), len(SECTOR_NAMES)
N = NR * NS
yrs = np.array(YEARS, float)

# ----------------------------------------------------------------------------- n_agent interface
N_AGENT_DEFAULT = dict(point=PR["n_agent"]["value"], low=PR["n_agent"]["low"], high=PR["n_agent"]["high"],
                       beta=PR["beta"]["value"], source="scenario interval (micro pilot pending)")


def load_n_agent(data_dir):
    """micro_results.json, written by the micro pilot, e.g.
       {"n_agent_point": 0.55, "n_agent_low": 0.42, "n_agent_high": 0.68, "beta": 410,
        "status": "identified" | "statistical_proxy", "source": "AIDev pilot v1"}
    status 'statistical_proxy' (pilot failed) keeps the values only as a scenario reference."""
    f = os.path.join(data_dir or "", "micro_results.json")
    if not (data_dir and os.path.isfile(f)):
        return dict(N_AGENT_DEFAULT)
    with open(f) as fh:
        d = json.load(fh)
    return dict(point=d["n_agent_point"], low=d.get("n_agent_low", d["n_agent_point"]),
                high=d.get("n_agent_high", d["n_agent_point"]), beta=d.get("beta", N_AGENT_DEFAULT["beta"]),
                source=f"{d.get('source', 'micro_results.json')} [{d.get('status', 'unknown')}]")


# ----------------------------------------------------------------------------- helpers
def logit(p):
    return np.log(p / (1 - p))


def interp_log(points, years):
    ys, vs = zip(*sorted(points.items()))
    return np.exp(np.interp(years, ys, np.log(vs)))


def fit_logistic(points, xbar):
    """Least squares of logit(x/xbar) = nu (t - t0)."""
    t = np.array([p[0] for p in points])
    y = logit(np.array([p[1] for p in points]) / 100.0 / xbar)
    nu, c = np.polyfit(t, y, 1)
    return nu, -c / nu


def adoption_block(x_bar=None, hh_xbar=None, *, china_relative=None):
    """Work adoption x (region t0), household index H. Model evaluates x at integer years; t0 is
    shifted by -0.5 so x(t) equals the mid-year (annual-average) value."""
    x_bar = PR["x_bar"]["value"] if x_bar is None else x_bar
    hh_xbar = PR["hh_xbar"]["value"] if hh_xbar is None else hh_xbar
    nu, t0_us = fit_logistic(S.FRED_HOURS, x_bar)
    x_us_mid25 = x_bar / (1 + np.exp(-nu * (2025.5 - t0_us)))
    share = {r: sum(v * w for _, v, w in lst) / sum(w for _, _, w in lst) for r, lst in S.MS_SHARE_H2_2025.items()}
    rel = {r: share[r] / share["USA"] for r in REGION_NAMES}
    if china_relative is not None:
        rel["CHN"] = china_relative
    t0_r = {}
    for r in REGION_NAMES:
        target = min(rel[r] * x_us_mid25, 0.95 * x_bar)
        t0_r[r] = 2025.5 - logit(target / x_bar) / nu
    t0_vec = np.repeat([t0_r[r] - 0.5 for r in REGION_NAMES], NS)
    nu_h, t0_h = fit_logistic(S.MS_WORLD, hh_xbar)
    pop = 1.009 ** (yrs - 2024)                      # UN WPP-order world adult population growth (approx.)
    hh_share = hh_xbar / (1 + np.exp(-nu_h * (yrs + 0.5 - t0_h)))
    H = pop * hh_share
    return dict(nu=nu, t0_us=t0_us, t0_vec=t0_vec, rel=rel, share=share, x_bar=x_bar,
                nu_hh=nu_h, t0_hh=t0_h, hh_share=hh_share, hh_adopt=H)


def agent_path(a2035, a2024=None, amax=None):
    a2024 = PR["agent_2024"]["value"] if a2024 is None else a2024
    amax = PR["agent_max"]["value"] if amax is None else amax
    l0, l1 = logit(a2024 / amax), logit(a2035 / amax)
    return amax / (1 + np.exp(-(l0 + (l1 - l0) * (yrs - 2024) / 11.0)))


def budget_paths(tier, *, E_AI_2024=None, wide_budget=False):
    E_AI_2024 = PR["E_AI_2024"]["value"] if E_AI_2024 is None else E_AI_2024
    base = interp_log({2024: E_AI_2024, 2025: PR["E_AIDC_2025"]["value"],
                       2030: PR["AI_base_2030"]["value"], 2035: PR["AI_base_2035"]["value"]}, yrs)
    if tier == "base":
        f = np.ones(T)
    else:
        factor_key = f"wide_{tier}" if wide_budget else tier
        f30, f35 = (PR[f"{factor_key}_factor_{year}"]["value"] for year in (2030, 2035))
        f = np.interp(yrs, [2024, 2025, 2030, 2035], [1, 1, f30, f35])
    budget = base * f
    omega = np.interp(yrs, [2024, 2030, 2035], [PR["omega_train_2024"]["value"],
                                                PR["omega_train_2030"]["value"], PR["omega_train_2035"]["value"]])
    E_train = omega * budget
    budget[0] = E_AI_2024 * (1 + 1e-9)   # 2024 = observed; tiny slack for float rounding
    return budget, E_train, omega


def gdp_index(data_dir=None):
    if data_dir:
        from data_gdp import load_gdp
        return load_gdp(data_dir)[0]
    g = np.zeros((T, NR))
    for r, rn in enumerate(REGION_NAMES):
        g25, g26, g27, g2831, g3235, _ = S.GDP_GROWTH[rn]
        rates = {2025: g25, 2026: g26, 2027: g27}
        idx = [1.0]
        for y in YEARS[1:]:
            rt = rates.get(y, g2831 if y <= 2031 else g3235)
            idx.append(idx[-1] * (1 + rt / 100))
        g[:, r] = idx
    return g


# ----------------------------------------------------------------------------- base (data)
def build_base(data_dir=None, residual_rule="report", *, E_AI_2024=None, china_relative=None):
    E_AI = PR["E_AI_2024"]["value"] if E_AI_2024 is None else E_AI_2024
    zipf = data_dir and next((os.path.join(data_dir, f) for f in os.listdir(data_dir)
                              if f.startswith("IOT_2024_ixi") and f.endswith(".zip")), None)
    mrio = data_exio.load_exiobase(zipf, E_AI, residual_rule=residual_rule) if zipf else \
        data_exio.standin_mrio(E_AI, residual_rule=residual_rule)
    x_us = mrio["x0"][REGION_NAMES.index("USA") * NS:(REGION_NAMES.index("USA") + 1) * NS]
    tau_s, tau_diag = data_tau.standin_tau()
    if data_dir:
        aei = os.path.join(data_dir, "aei")
        if not os.path.isdir(aei):
            aei = data_dir  # released AEI folders may sit directly under DATA
        oews = next((os.path.join(data_dir, f) for f in ("oews", "nat4d_M2024_dl.xlsx")
                     if os.path.exists(os.path.join(data_dir, f))), None)
        if os.path.isdir(aei) and oews:
            tau_s, tau_diag = data_tau.build_tau(aei, oews, x_us)
            if tau_diag["task_share_matched"] < 0.6:
                raise ValueError("STOP: tau task_share_matched < 0.6")
            if tau_diag["soc_share_in_oews"] < 0.8:
                raise ValueError("STOP: corrected OEWS coverage < 80%")
    gi = gdp_index(data_dir)
    Ybase = np.vstack([mrio["Y0"] * np.repeat(gi[k], NS) for k in range(T)])
    return dict(mrio=mrio, tau=np.tile(tau_s, NR), tau_sector=tau_s, tau_diag=tau_diag,
                Ybase=Ybase, gdp_index=gi, adopt=adoption_block(china_relative=china_relative),
                E_AI_2024=E_AI, n_agent=load_n_agent(data_dir),
                is_standin=("STAND-IN" in mrio["source"]), tau_standin=("STAND-IN" in tau_diag.get("source", "")))


# ----------------------------------------------------------------------------- scenarios
def scenario_spec(name, nag):
    v = lambda k: PR[k]["value"]
    base = dict(freeze=False, agent2035=v("agent_2035_mid"), n_agent=nag["point"], gamma=v("gamma"),
                kappa=v("kappa"), eta=v("eta"), s_phi=v("s_phi"), rho_P=0.0)
    s1 = dict(base, agent2035=v("agent_2035_low"), gamma=v("gamma"), kappa=v("kappa_high"),
              eta=PR["eta"]["low"], rho_P=0.0)
    specs = {
        "S0": dict(base, freeze=True),
        "S1": s1,
        "S2": dict(s1, eta=PR["eta"]["high"], s_phi=v("s_phi_high")),
        "S3": dict(s1, eta=v("eta"), kappa=v("kappa"), agent2035=v("agent_2035_high"), n_agent=nag["high"]),
        "S4": dict(s1, eta=PR["eta"]["high"], s_phi=v("s_phi_high"), agent2035=v("agent_2035_high"),
                   n_agent=nag["high"], rho_P=v("rho_P_high")),
    }
    return specs[name]


def make_params(base, scen="S1", tier="base", *, c_agent=None, wide_budget=False, **override):
    """Build a scenario, optionally with the paths from prepare_intensity()."""
    sp = dict(scenario_spec(scen, base["n_agent"]))
    intensity = base.get("intensity_calibration")
    if intensity is not None:
        sp["gamma"] = intensity["gamma"]
        if c_agent is None:
            c_agent = intensity.get("c_agent")
    if c_agent is None:
        c_agent = PR["c_agent"]["value"]
    budget_scale = override.pop("budget_scale", 1.0)
    agent_override = override.pop("agent_share", None)
    sp.update(override)
    m, ad = base["mrio"], base["adopt"]
    E_AI = base.get("E_AI_2024", PR["E_AI_2024"]["value"])
    budget, E_train, omega = budget_paths(tier, E_AI_2024=E_AI, wide_budget=wide_budget)
    budget[1:] *= budget_scale
    E_inf_base = E_AI * (1 - omega[0])
    E_train[0] = E_AI * omega[0]
    pue = np.interp(yrs, [2024, 2035], [PR["pue_2024"]["value"], PR["pue_2035"]["value"]])
    agent = agent_path(sp["agent2035"]) if agent_override is None else np.asarray(agent_override, float)
    # McKinsey categories mapped into aggregated electronics and construction sectors
    w_P = np.zeros(N)
    for s, weight in (("ELECTRONICS", PR["w_P_electronics"]["value"]), ("CONSTRUCTION", PR["w_P_construction"]["value"])):
        j = SECTOR_NAMES.index(s)
        cols = [r * NS + j for r in range(NR)]
        w_P[cols] = m["x0"][cols] / m["x0"][cols].sum() * weight
    ls = np.nan_to_num(m["labour_share"], nan=0.3)
    p = Params(
        years=np.array(YEARS), A=m["A"], f0=m["f0"], Ybase=base["Ybase"], tau=base["tau"],
        x_bar=np.full(N, ad["x_bar"]), t0=ad["t0_vec"], nu=float(ad["nu"]),
        hh_adopt=ad["hh_adopt"], w_hh=PR["w_hh"]["value"],
        agent_share=agent, assist_frac=PR["assist_frac"]["value"],
        n_m=np.array([PR["n_assist"]["value"], PR["n_auto"]["value"], sp["n_agent"]]),
        c_m=np.array([PR["c_assist"]["value"], PR["c_auto"]["value"], c_agent]),
        gamma=sp["gamma"], pue=pue, beta=base["n_agent"]["beta"],
        E_inf_base=E_inf_base, E_train=E_train, E_budget=budget,
        eta=sp["eta"], phi=ls * sp["s_phi"], kappa=np.full(N, sp["kappa"]),
        rho_P=sp["rho_P"], w_P=w_P)
    if intensity is not None and scen != "S0" and not sp["freeze"]:
        p.intensity = intensity["paths"][tier].copy()
        p.I_sat = intensity["I_sat"][tier]
    return p, dict(feedback=True, freeze_adoption=sp["freeze"])


def prepare_intensity(base, gamma=None, *, c_agent=None):
    """Calibrate S1 base once per input set, then build the three shared paths."""
    uncalibrated = {k: v for k, v in base.items() if k != "intensity_calibration"}
    p, _ = make_params(uncalibrated, "S1", "base",
                       gamma=PR["gamma"]["value"] if gamma is None else gamma, c_agent=c_agent)
    total_target = 1 + PR["AIDC_growth_2025"]["value"]
    g_inf = inference_growth_target(total_target, p.E_inf_base, p.E_train[0], p.E_train[1])
    i25 = calibrate_intensity(p, g_inf)
    saturation = {tier: PR[f"I_sat_{tier}"]["value"] for tier in ("low", "base", "high")}
    paths = {}
    for tier, level in saturation.items():
        try:
            paths[tier] = logistic_intensity(p.years, i25, level)
        except ValueError as error:
            raise ValueError(f"{tier} tier (I_sat={level}, I_2025={i25:.12g}): {error}") from error
    return dict(base, intensity_calibration=dict(
        total_target=total_target, G_inf=g_inf, I_2025=i25, I_sat=saturation, paths=paths,
        gamma=p.gamma, c_agent=float(p.c_m[2]),
    ))
