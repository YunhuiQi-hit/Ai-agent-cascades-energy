"""MRIO block: EXIOBASE 3.11.2 ixi -> 10 regions x 20 sectors, f0 with AI data-centre deduction.

Two sources, same output dict (keys below), so everything downstream is identical:
  load_exiobase(zip_path)  real data (IOT_2024_ixi.zip from Zenodo record 23039074)
  standin_mrio()           synthetic stand-in, ONLY for plumbing tests; flagged 'STAND-IN'

Output dict:
  A (N,N)          technical coefficients, M EUR / M EUR
  Y0 (N,)          2024 final demand by producing region-sector (all destinations, all categories), M EUR
  x0 (N,)          2024 gross output, M EUR
  E0 (N,)          2024 energy use of each region-sector, TWh (chosen energy row, TJ/3600)
  elec (N,)        2024 electricity use row if found (TWh), else NaN
  labour_share (N,) compensation of employees / output
  f0 (N,)          non-AI energy intensity after AI-DC deduction, TWh / M EUR
  deduction (dict) per-region deduction, coverage diagnostics
  source (str)
"""
import re
import numpy as np
import pandas as pd

from params_sources import REGIONS, REGION_NAMES, SECTOR_NAMES, ICT, DC_REGION_SHARE, exio_code_to_sector

NR, NS = len(REGION_NAMES), len(SECTOR_NAMES)
N = NR * NS
TJ_PER_TWH = 3600.0


def idx(r, s):
    return r * NS + s


# ----------------------------------------------------------------------------- deduction
def apply_ai_deduction(E0, elec, x0, E_AI_2024, coverage_cap=0.9, residual_rule="report", Z_agg=None):
    """Remove 2024 AI data-centre electricity (inference + training, facility level) from the
    ICT sector of each region.  Amount = E_AI_2024 x DC_REGION_SHARE[r].

    Boundary note: deduction is at the meter (final electricity). Upstream generation losses
    for that electricity stay in the electricity sector's own energy use and are reached through
    L via the ICT sector's monetary purchases, which are not altered (documented limitation).

    If the EXIOBASE ICT electricity of a region is smaller than its AI share (the energy balance
    puts data centres in 'commercial and public services' and EXIOBASE splits that pool by
    monetary proxies), only coverage_cap x ICT electricity is removed and the remainder is
      residual_rule='report'            : left in place and reported as an unresolved gap
      residual_rule='services_pro_rata' : removed pro rata from the region's service sectors
      residual_rule='elec_purchase_pro_rata': allocate the FULL regional amount over services
        by monetary electricity purchases from ALL supplying regions; do not cap or clip.
    """
    E = E0.copy()
    diag = {}
    service = [SECTOR_NAMES.index(s) for s in
               ("TRADE_HOTELS", "TRANSPORT", "ICT", "FIN_REALEST_BUS", "PUBLIC_EDU_HEALTH", "OTHER_SERVICES")]
    if residual_rule == "elec_purchase_pro_rata" and Z_agg is None:
        raise ValueError("elec_purchase_pro_rata requires aggregated Z")
    for r, rn in enumerate(REGION_NAMES):
        want = E_AI_2024 * DC_REGION_SHARE[rn]
        i = idx(r, ICT)
        avail_basis = elec[i] if np.isfinite(elec[i]) else E0[i]
        if residual_rule == "elec_purchase_pro_rata":
            cols = [idx(r, s) for s in service]
            suppliers = [idx(rr, SECTOR_NAMES.index("ELECTRICITY")) for rr in range(NR)]
            purchases = Z_agg[np.ix_(suppliers, cols)].sum(axis=0)
            if not np.isfinite(purchases).all() or (purchases < 0).any() or purchases.sum() <= 0:
                raise ValueError(f"{rn}: electricity-purchase weights undefined")
            weights = purchases / purchases.sum()
            allocated = want * weights
            E[cols] -= allocated
            take = float(allocated[service.index(ICT)])
            diag[rn] = dict(ai_twh=want, ict_energy_twh=E0[i], ict_elec_twh=elec[i],
                            removed_from_ict=take, moved_pro_rata=float(allocated.sum()-take),
                            unresolved_gap=float(want-allocated.sum()),
                            ratio_ai_to_ict_basis=want / avail_basis if avail_basis > 0 else np.inf,
                            electricity_purchase_weights={SECTOR_NAMES[s]: float(w) for s, w in zip(service, weights)},
                            removed_by_sector={SECTOR_NAMES[s]: float(a) for s, a in zip(service, allocated)},
                            negative_energy_twh={SECTOR_NAMES[s]: float(E[idx(r, s)]) for s in service if E[idx(r, s)] < 0})
            continue
        cap = coverage_cap * avail_basis
        take = min(want, cap)
        E[i] -= take
        resid = want - take
        moved = 0.0
        if resid > 0 and residual_rule == "services_pro_rata":
            pool = np.array([E[idx(r, s)] for s in service if s != ICT])
            if pool.sum() > resid:
                for s, w in zip([s for s in service if s != ICT], pool / pool.sum()):
                    E[idx(r, s)] -= resid * w
                moved = resid
        diag[rn] = dict(ai_twh=want, ict_energy_twh=E0[i], ict_elec_twh=elec[i],
                        removed_from_ict=take, moved_pro_rata=moved, unresolved_gap=resid - moved,
                        ratio_ai_to_ict_basis=want / avail_basis if avail_basis > 0 else np.inf)
    f0 = np.where(x0 > 0, E / np.maximum(x0, 1e-12), 0.0)
    return f0, diag


# ----------------------------------------------------------------------------- real data
def _pick_row(index, patterns):
    labels = [str(i if not isinstance(i, tuple) else " ".join(map(str, i))) for i in index]
    for pat in patterns:
        hits = [k for k, l in enumerate(labels) if re.search(pat, l, re.I)]
        if hits:
            return hits, [labels[k] for k in hits]
    return [], []


def load_exiobase(zip_path, E_AI_2024, energy_patterns=None, residual_rule="report"):
    import pymrio
    io = pymrio.parse_exiobase3(zip_path)
    Y = io.Y
    Z = io.Z if io.Z is not None else io.A * io.x.values.ravel()[None, :]   # some releases ship A + x only
    regions = list(Z.index.get_level_values(0).unique())
    sectors = list(Z.index.get_level_values(1).unique())
    if len(sectors) != 163:
        raise ValueError(f"expected 163 ixi industries, found {len(sectors)}")
    cls = pymrio.get_classification("exio3_ixi").sectors
    name2code = dict(zip(cls.ExioName, cls.ExioCode))
    codes = [name2code.get(s) for s in sectors]
    if any(c is None for c in codes):  # names changed: fall back to order (same 163 order)
        codes = list(cls.ExioCode)
    sec_map = {s: SECTOR_NAMES.index(exio_code_to_sector(c)) for s, c in zip(sectors, codes)}
    reg_map = {}
    for r, rn in enumerate(REGION_NAMES):
        for c in REGIONS[rn]:
            reg_map[c] = r
    missing = set(regions) - set(reg_map)
    if missing:
        raise ValueError(f"EXIOBASE regions not in concordance: {missing}")

    rows = np.array([idx(reg_map[r], sec_map[s]) for r, s in Z.index])
    G = np.zeros((N, len(rows)))
    G[rows, np.arange(len(rows))] = 1.0
    Zv = Z.values
    Zagg = G @ Zv @ G.T
    yv = Y.values.sum(axis=1)
    x_full = Zv.sum(axis=1) + yv
    x0 = G @ x_full
    Y0 = G @ yv
    A = np.where(x0[None, :] > 0, Zagg / np.maximum(x0[None, :], 1e-12), 0.0)

    ext = {n: getattr(io, n) for n in io.get_extensions()}
    en_name = next((n for n in ext if "energy" in n.lower()), None)
    if en_name is None:
        raise ValueError(f"no energy extension among {list(ext)}")
    F = ext[en_name].F
    patterns = energy_patterns or [r"^Energy use - Net$", r"Energy Carrier Net Total", r"Energy Carrier Use Total",
                                   r"Total.*energy.*use", r"Net.*Total"]
    k, lab = _pick_row(F.index, patterns)
    if not k:
        raise ValueError("energy row not found; inspect F.index and pass energy_patterns")
    unit = "TJ"
    try:
        unit = str(ext[en_name].unit.iloc[k[0], 0])
    except Exception:
        pass
    conv = {"TJ": 1 / TJ_PER_TWH, "TWh": 1.0, "GWh": 1e-3}.get(unit.strip(), 1 / TJ_PER_TWH)
    E0 = G @ (F.values[k[0]] * conv)
    ke, labe = _pick_row(F.index, [r"Energy Carrier Net ELEC", r"Energy Carrier Use.*Electricity",
                                   r"Net.*Electricity", r"Electricity"])
    elec = G @ (F.values[ke[0]] * conv) if ke else np.full(N, np.nan)

    fi_name = next((n for n in ext if "factor" in n.lower()), None)
    labour_share = np.full(N, np.nan)
    if fi_name:
        kf, _ = _pick_row(ext[fi_name].F.index, [r"Compensation of employees"])
        if kf:
            comp = G @ ext[fi_name].F.values[kf].sum(axis=0)
            labour_share = np.where(x0 > 0, comp / np.maximum(x0, 1e-12), 0.0)

    f0, diag = apply_ai_deduction(E0, elec, x0, E_AI_2024, residual_rule=residual_rule, Z_agg=Zagg)
    energy_totals = {rn: dict(industry_twh=float(E0[r*NS:(r+1)*NS].sum()))
                     for r, rn in enumerate(REGION_NAMES)}
    FY = ext[en_name].F_Y
    if FY is not None:
        household = [j for j, col in enumerate(FY.columns)
                     if "household" in str(col[-1] if isinstance(col, tuple) else col).lower()]
        for r, rn in enumerate(REGION_NAMES):
            cols = [j for j in household if FY.columns[j][0] in REGIONS[rn]]
            energy_totals[rn]["household_direct_twh"] = float(FY.iloc[k[0], cols].sum()*conv)
    neg = int((Y0 < 0).sum())
    Y0 = np.maximum(Y0, 0.0)
    return dict(A=A, Y0=Y0, x0=x0, E0=E0, elec=elec, labour_share=labour_share, f0=f0,
                deduction=diag, energy_totals=energy_totals, source=f"EXIOBASE 3.11.2 ixi ({zip_path}); energy row '{lab[0]}' [{unit}]; "
                f"electricity row '{labe[0] if ke else 'none'}'; {neg} negative Y entries clipped")


# ----------------------------------------------------------------------------- stand-in
def standin_mrio(E_AI_2024, seed=7, residual_rule="report"):
    """Synthetic 10x20 economy with roughly realistic scale (world GDP ~ 100 tn EUR, industrial
    energy ~ 100,000 TWh). Plumbing test only: NOT data. Every output carrying it is tagged."""
    rng = np.random.default_rng(seed)
    gdp_share = np.array([0.17, 0.26, 0.175, 0.05, 0.038, 0.027, 0.036, 0.08, 0.07, 0.094])
    sec_w = np.array([4, 2, 1, 4, 3, 1.5, 4, 1.5, 4, 6, 4, 2, 1.5, 9, 14, 6, 6, 20, 15, 4], float)
    sec_w /= sec_w.sum()
    e_int = np.array([1.5, 4, 2, 0.8, 0.8, 8, 3, 6, 4, 0.6, 0.4, 25, 3, 0.4, 0.3, 4, 0.35, 0.15, 0.3, 0.3])
    Y0 = np.outer(gdp_share, sec_w).ravel() * 1.0e8          # M EUR
    A = np.zeros((N, N))
    base = rng.uniform(0.0, 1.0, (NS, NS)) ** 3
    base = 0.45 * base / base.sum(axis=0, keepdims=True)
    for r in range(NR):
        for r2 in range(NR):
            w = 0.88 if r == r2 else 0.12 * gdp_share[r] / (1 - gdp_share[r2])
            A[r * NS:(r + 1) * NS, r2 * NS:(r2 + 1) * NS] = base * w
    x0 = np.linalg.solve(np.eye(N) - A, Y0)
    E0 = x0 * np.tile(e_int, NR)
    E0 *= 1.0e5 / E0.sum()                                     # TWh
    elec = 0.35 * E0
    elec[[idx(r, ICT) for r in range(NR)]] = 0.9 * E0[[idx(r, ICT) for r in range(NR)]]
    labour_share = np.tile(np.array([0.2, 0.15, 0.25, 0.15, 0.2, 0.05, 0.15, 0.2, 0.2, 0.25, 0.25,
                                     0.1, 0.15, 0.3, 0.35, 0.3, 0.35, 0.35, 0.55, 0.45]), NR)
    f0, diag = apply_ai_deduction(E0, elec, x0, E_AI_2024, residual_rule=residual_rule, Z_agg=A*x0[None, :])
    return dict(A=A, Y0=Y0, x0=x0, E0=E0, elec=elec, labour_share=labour_share, f0=f0,
                deduction=diag, source="STAND-IN synthetic MRIO (plumbing test only, not data)")
