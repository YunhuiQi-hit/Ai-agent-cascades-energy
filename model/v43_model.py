"""Six-layer AI energy model, V4.3 (V4.2 + usage-intensity index I_t in E4; the only structural revision at data hookup).

V4.2 (review round 3): exact growth decomposition via M_t = E_pot/E_ext;
n_star returns a status; base-year domain checks; faster bisection.

V4.1 notes follow.

Changes from V4 (review round 2):
 - Hawkes state carried across years is the excitation h only; the year's
   intensity is lambda = E_ext_t + h.                                   (A1)
 - Budget truncation is dynamic inside the year: exogenous power r_ext and
   descendant power min(h, cap) under a uniform within-year power budget;
   only executed tasks excite h. Piecewise-exact solution, <= 1 switch.  (A2)
 - Prices and non-AI energy intensity are increments relative to 2024.  (A3)
 - Budget-breaking threshold n_star is solved on the finite-horizon solution;
   1 - E_ext/B is kept as the stationary reference.                     (III)
 - Conventions: training capped at budget; E_ext = 0 -> psi = 1.        (IV)

Units: energy (TWh/yr). No absolute task counts anywhere.
"""
from dataclasses import dataclass, replace
import numpy as np


@dataclass
class Params:
    years: np.ndarray
    A: np.ndarray
    f0: np.ndarray            # observed 2024 non-AI energy intensity (AI DC power removed)
    Ybase: np.ndarray         # (T x N)
    tau: np.ndarray
    x_bar: np.ndarray
    t0: np.ndarray
    nu: float
    hh_adopt: np.ndarray
    w_hh: float
    agent_share: np.ndarray
    assist_frac: float
    n_m: np.ndarray
    c_m: np.ndarray
    gamma: float
    pue: np.ndarray
    beta: float
    E_inf_base: float
    E_train: np.ndarray
    E_budget: np.ndarray
    eta: float
    phi: np.ndarray
    kappa: np.ndarray
    rho_P: float
    w_P: np.ndarray
    intensity: np.ndarray = None   # usage intensity I_t (V4.3); None -> all ones; only I_t/I_0 is used
    I_sat: float = None            # saturation level of I_t, relative to I_2024 = 1 (not a multiple of I_2025);
                                   # optional, used only by validate() to check I_sat > I_2025 and I_t <= I_sat


# ---------------------------------------------------------------- layer 4/6 core
def _lin(h0, a, k, tau):
    """dh/du = a - k h on [0, tau]: returns (h(tau), integral of h)."""
    if abs(k) < 1e-12:
        return h0 + a * tau, h0 * tau + 0.5 * a * tau * tau
    hs = a / k
    if -k * tau > 700:
        return np.inf, np.inf
    d = np.exp(-k * tau)
    return hs + (h0 - hs) * d, hs * tau + (h0 - hs) * (1 - d) / k


def _hit_time(h0, a, k, target):
    """first u > 0 with h(u) = target under dh/du = a - k h, or inf."""
    if abs(k) < 1e-12:
        return (target - h0) / a if a != 0 and (target - h0) / a > 0 else np.inf
    hs = a / k
    if h0 == hs or target == h0:           # at equilibrium, or already on the boundary
        return np.inf
    ratio = (target - hs) / (h0 - hs)
    if not np.isfinite(ratio) or ratio <= 0:
        return np.inf
    u = -np.log(ratio) / k
    return u if u > 0 else np.inf


def year_excitation(h0, r_ext, n, beta, cap):
    """Mean-field Hawkes excitation over one year with executed exogenous power
    r_ext and descendant power min(h, cap). Only executed tasks excite h.
    Returns (executed descendant energy, h at year end, integral of potential h)."""
    u, h, E_desc = 0.0, h0, 0.0
    sat_a = beta * n * (r_ext + cap) if np.isfinite(cap) else 0.0
    # regime at start; on the boundary, saturated only if S-dynamics push upward
    sat = np.isfinite(cap) and (h > cap or (h == cap and sat_a - beta * h >= 0))
    for _ in range(3):                     # at most one regime switch; 3 is a guard
        if u >= 1.0:
            break
        rem = 1.0 - u
        if not sat:                        # unsaturated: all descendants run
            a, k = beta * n * r_ext, beta * (1 - n)
            tau = min(rem, _hit_time(h, a, k, cap)) if np.isfinite(cap) else rem
            h_new, integ = _lin(h, a, k, tau)
            E_desc += integ
        else:                              # saturated: descendants run at cap
            a, k = sat_a, beta
            tau = min(rem, _hit_time(h, a, k, cap))
            h_new, _ = _lin(h, a, k, tau)
            E_desc += cap * tau
        if tau < rem:                      # boundary reached: switch regime
            u, h, sat = u + tau, cap, not sat
        else:
            u, h = 1.0, h_new
    return E_desc, h


def potential_year(E_ext, h0, n, beta):
    """Unconstrained expected inference energy in the year (reporting, n_star)."""
    E_desc, _ = year_excitation(h0, E_ext, n, beta, np.inf)
    return E_ext + E_desc


def n_star_finite(E_ext, h0, B_inf, beta, n_hi=3.0, tol=1e-10):
    """Budget-breaking threshold on the finite-horizon solution.
    Returns (value, status). status: 'ok', 'exceeded' (budget broken already at
    n = 0), 'none' (no task source at all), 'above_bound' (not reached by n_hi).
    Potential energy is non-decreasing in n for E_ext, h0 >= 0, so bisection is valid."""
    if E_ext <= 0 and h0 <= 0:
        return np.nan, "none"
    if B_inf <= 0 or potential_year(E_ext, h0, 0.0, beta) >= B_inf:
        return np.nan, "exceeded"
    v_hi = potential_year(E_ext, h0, n_hi, beta)
    if np.isfinite(v_hi) and v_hi < B_inf:
        return np.nan, "above_bound"
    lo, hi = 0.0, n_hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        v = potential_year(E_ext, h0, mid, beta)
        if not np.isfinite(v) or v >= B_inf:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi), "ok"


def intensity_path(p):
    return np.ones(len(p.years)) if p.intensity is None else np.asarray(p.intensity, dtype=float)


def validate(p):
    """Domain checks on the shared 2024 base state (stops on violation)."""
    s0 = mode_shares(p, 0)
    n0 = float(s0 @ p.n_m)
    errs = []
    if not (0.0 <= n0 < 1.0):
        errs.append(f"base-year branching ratio n0={n0:.3f} must lie in [0, 1) for a stationary start")
    if p.E_inf_base <= 0:
        errs.append("E_inf_base must be positive")
    if p.E_budget[0] < p.E_train[0] + p.E_inf_base:
        errs.append(f"2024 budget {p.E_budget[0]} < training {p.E_train[0]} + observed inference "
                    f"{p.E_inf_base}: calibration year must be unconstrained")
    if np.any(p.n_m < 0) or np.any(p.c_m <= 0) or p.beta <= 0:
        errs.append("n_m >= 0, c_m > 0, beta > 0 required")
    if np.any(p.agent_share < 0) or np.any(p.agent_share > 1) or not (0 <= p.assist_frac <= 1):
        errs.append("mode shares must lie in [0, 1]")
    I = intensity_path(p)
    if I.shape != (len(p.years),) or np.any(~np.isfinite(I)) or np.any(I <= 0):
        errs.append("usage intensity I_t must be finite and > 0 in every year")
    elif p.I_sat is not None:
        Ir = I / I[0]
        if not np.isfinite(p.I_sat) or len(Ir) < 2 or not (p.I_sat > Ir[1]):
            errs.append(f"I_sat={p.I_sat} must exceed the calibrated I_2025={Ir[1]:.4f} (both relative to I_2024 = 1); "
                        f"this tier's saturation level is below the observed 2025 intensity")
        elif np.any(Ir > p.I_sat * (1 + 1e-12)):
            errs.append(f"usage intensity path exceeds I_sat={p.I_sat} (max I_t/I_2024 = {Ir.max():.4f})")
    if errs:
        raise ValueError("; ".join(errs))
    return n0


def growth_decomposition(out, p):
    """Exact identity (V4.3, six terms): dln E_pot = dln I + dln B~ + dln C - gamma + dln PUE + dln M,
    with dln B = dln I + dln B~ and M = E_pot/E_ext.
    Valid for any n whenever E_ext > 0 and E_pot is finite. The subcritical stationary
    reference -dln(1-n) is returned alongside for interpretation (nan when n >= 1)."""
    M = out["E_pot"] / out["E_ext"]
    comp = {
        "dlnE_pot": np.diff(np.log(out["E_pot"])),
        "dlnB": np.diff(np.log(out["B"])),
        "dlnI": np.diff(np.log(out["I_ratio"])),            # V4.3: dlnB = dlnI + dlnB_breadth
        "dlnB_breadth": np.diff(np.log(out["B_breadth"])),
        "dlnC": np.diff(np.log(out["C"])),
        "minus_gamma": -p.gamma * np.diff(p.years.astype(float)),
        "dlnPUE": np.diff(np.log(p.pue)),
        "dlnM": np.diff(np.log(M)),
    }
    n = out["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = -np.diff(np.log(np.where(n < 1, 1 - n, np.nan)))
    comp["stationary_ref_minus_dln1mn"] = ref
    return comp


# ---------------------------------------------------------------- full recursion
def mode_shares(p, k):
    a = p.agent_share[k]
    return np.array([(1 - a) * p.assist_frac, (1 - a) * (1 - p.assist_frac), a])


def run(p: Params, feedback=True, freeze_adoption=False, L=None):
    validate(p)
    T, N = len(p.years), len(p.f0)
    if L is None:                          # pass L to reuse it across Monte Carlo draws
        L = np.linalg.inv(np.eye(N) - p.A)
    tb = p.years[0]
    keys = ["B", "B_breadth", "I_ratio", "C", "n", "E_ext", "E_pot", "E_run_ext", "E_run_desc", "E_train_exec",
            "psi", "n_real", "n_star_stat", "n_star_fin", "E_nonAI", "E_P", "E_AI",
            "E_soc", "h_end", "price_mean"]
    out = {k: np.zeros(T) for k in keys}
    out["n_star_status"] = [""] * T
    I = intensity_path(p)
    p_prev, YP_prev = np.ones(N), np.zeros(N)
    scale = h_prev = e_prev = B0p = H0 = xpsi0 = None

    for k, t in enumerate(p.years):
        tt = tb if freeze_adoption else t
        kk = 0 if freeze_adoption else k
        # (1)
        Y = p.Ybase[k] * (p_prev ** (-p.eta) if feedback else 1.0) + (YP_prev if feedback else 0.0)
        # (2)
        X = L @ Y
        x = p.x_bar / (1.0 + np.exp(-p.nu * (tt - p.t0)))
        Bp = np.sum(x * p.tau * X)
        if k == 0:
            B0p, H0 = Bp, p.hh_adopt[0]
        B_br = (1 - p.w_hh) * Bp / B0p + p.w_hh * p.hh_adopt[kk] / H0   # adoption breadth B~
        I_r = I[kk] / I[0]                                                # usage intensity (E4, V4.3)
        B = I_r * B_br
        # (3)
        s = mode_shares(p, kk)
        n, C = float(s @ p.n_m), float(s @ p.c_m)
        e = C * np.exp(-p.gamma * (t - tb)) * p.pue[k]
        if k == 0:
            scale = p.E_inf_base * (1 - n) / (B * e)
        E_ext = scale * B * e
        # (4) year-start excitation: carried h only (A1)
        h0 = n * E_ext / (1 - n) if k == 0 else h_prev * e / e_prev
        E_pot = potential_year(E_ext, h0, n, p.beta)
        # (6) budget with uniform within-year power (A2)
        E_tr = min(p.E_train[k], p.E_budget[k])
        B_inf = p.E_budget[k] - E_tr
        r_ext = min(E_ext, B_inf)
        psi = r_ext / E_ext if E_ext > 0 else 1.0
        E_desc, h_end = year_excitation(h0, r_ext, n, p.beta, B_inf - r_ext)
        E_run = r_ext + E_desc
        n_real = E_desc / E_run if E_run > 0 else 0.0
        # (3, cont.) increments relative to 2024 (A3)
        xpsi = x * psi
        if k == 0:
            xpsi0 = xpsi.copy()
        d = (xpsi - xpsi0) if feedback else np.zeros(N)
        f_t = p.f0 * (1.0 - p.kappa * d)
        price = 1.0 + (-(p.phi * d)) @ L
        # (5)
        YP_in = YP_prev if feedback else np.zeros(N)
        E_nonAI = float(f_t @ L @ (Y - YP_in))
        E_P = float(f_t @ L @ YP_in)
        E_AI = E_run + E_tr
        vals = dict(B=B, B_breadth=B_br, I_ratio=I_r, C=C, n=n, E_ext=E_ext, E_pot=E_pot, E_run_ext=r_ext, E_run_desc=E_desc,
                    E_train_exec=E_tr, psi=psi, n_real=n_real,
                    n_star_stat=(1 - E_ext / B_inf) if B_inf > 0 else np.nan,
                    n_star_fin=np.nan,
                    E_nonAI=E_nonAI, E_P=E_P, E_AI=E_AI, E_soc=E_nonAI + E_AI + E_P,
                    h_end=h_end, price_mean=float(price.mean()))
        vals["n_star_fin"], out["n_star_status"][k] = n_star_finite(E_ext, h0, B_inf, p.beta)
        for kk2, v in vals.items():
            out[kk2][k] = v
        p_prev, YP_prev = price, p.rho_P * E_desc * p.w_P
        h_prev, e_prev = h_end, e
    out["L"] = L
    return out


# ---------------------------------------------------------------- V4.3 calibration of I_2025
def inference_growth_target(G_total, E_inf0, E_train0, E_train1):
    """Step 0 (scope alignment). IEA's growth G_total covers all AI-focused DC electricity, training
    included; the model's counterpart is E_AI = inference + training. Using the model's own training
    path, the inference-only growth that reproduces G_total is
        G_inf = (G_total * (E_inf0 + E_train0) - E_train1) / E_inf0.
    With a constant training share this reduces to G_total."""
    G = (G_total * (E_inf0 + E_train0) - E_train1) / E_inf0
    if G <= 0:
        raise ValueError("training growth alone exceeds the total target")
    return G


def logistic_intensity(years, I25, I_sat):
    """V4.3 scenario path of I_t, with I_sat as an absolute level relative to I_2024 = 1
    (decision 2026-12-07: no longer a multiple of I_2025):
        I_2024 = 1;  I_t = I_sat / (1 + (I_sat/I25 - 1) exp(-nu_I (t - 2025))) for t >= 2025,
        nu_I = ln(I25) / (1 - I25/I_sat)  (2025 growth rate carried into 2026).
    Requires 1 < I25 < I_sat; a tier with I_sat <= I25 is rejected, not silently clipped."""
    years = np.asarray(years, dtype=float)
    if years[0] != 2024 or len(years) < 2 or years[1] != 2025:
        raise ValueError("years must start 2024, 2025")
    if not (np.isfinite(I25) and I25 > 1.0):
        raise ValueError(f"I_2025={I25} must exceed 1 for a rising logistic path")
    if not (np.isfinite(I_sat) and I_sat > I25):
        raise ValueError(f"I_sat={I_sat} must exceed the calibrated I_2025={I25:.4f} (I_2024 = 1)")
    nu = np.log(I25) / (1.0 - I25 / I_sat)
    I = I_sat / (1.0 + (I_sat / I25 - 1.0) * np.exp(-nu * (years - 2025.0)))
    I[0] = 1.0
    return I


def calibrate_intensity(p, G_inf, k=1, **run_kw):
    """Return I_k (with I_0..I_{k-1} as in p) so that unconstrained inference in year k equals
    G_inf * E_inf_base. Year-k potential is affine in I_k (E_ext is proportional to I_k; the inherited
    excitation and the lagged feedback do not depend on I_k), so two runs give the exact answer.
    The calibration year must be budget-unconstrained, otherwise observed use is not demand."""
    I = intensity_path(p).copy()
    def pot(v):
        Iv = I.copy(); Iv[k] = v
        o = run(replace(p, intensity=Iv), **run_kw)
        return o["E_pot"][k], o
    a1, _ = pot(1.0); a2, _ = pot(2.0)
    slope = a2 - a1
    Ik = 1.0 + (G_inf * p.E_inf_base - a1) / slope
    if Ik <= 0:
        raise ValueError("target below the model's non-intensity potential; I_k would be <= 0")
    val, o = pot(Ik)
    if o["psi"][k] < 1 - 1e-12 or o["E_run_desc"][k] < o["E_pot"][k] - o["E_ext"][k] - 1e-9:
        raise ValueError(f"budget binds in calibration year {p.years[k]}: calibrate on an unconstrained year")
    return Ik
