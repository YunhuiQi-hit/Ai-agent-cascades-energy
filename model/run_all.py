"""Run S0-S4 x {low, base, high} with the shared 2025 intensity calibration.

usage:  python run_all.py [DATA_DIR]      (no DATA_DIR -> stand-in MRIO/tau, flagged)
"""
import json
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.simplefilter("error")          # framework convention: warnings are errors
from v43_model import run, growth_decomposition
from build_params import build_base, make_params, prepare_intensity, YEARS
from params_sources import make_table

OUT = "outputs"
SCEN, TIERS = ["S0", "S1", "S2", "S3", "S4"], ["low", "base", "high"]


def first_cross(out):
    hit = np.where(out["psi"] < 1 - 1e-9)[0]
    return int(YEARS[hit[0]]) if len(hit) else None


def scenario_grid(base, **ov):
    rows, paths = [], {}
    for s in SCEN:
        for t in TIERS:
            p, kw = make_params(base, s, t, **ov)
            o = run(p, **kw)
            paths[(s, t)] = o
            for k, y in enumerate(YEARS):
                rows.append(dict(scenario=s, tier=t, year=y, n=o["n"][k], n_real=o["n_real"][k],
                                 n_star_fin=o["n_star_fin"][k], n_star_status=o["n_star_status"][k],
                                 n_star_stat=o["n_star_stat"][k], E_ext=o["E_ext"][k], E_pot=o["E_pot"][k],
                                 E_run=o["E_run_ext"][k] + o["E_run_desc"][k], E_train=o["E_train_exec"][k],
                                 E_AI=o["E_AI"][k], budget=p.E_budget[k], psi=o["psi"][k],
                                 E_nonAI=o["E_nonAI"][k], E_P=o["E_P"][k], E_soc=o["E_soc"][k],
                                 price_mean=o["price_mean"][k]))
    return pd.DataFrame(rows), paths


def structural_checks(df, paths, base):
    """T1 budget, T2 accounting identity, T3 spill-over lag, decomposition residual."""
    res = {}
    res["T1_budget_respected"] = bool((df.E_AI <= df.budget * (1 + 1e-9)).all())
    res["T2_soc_identity_maxerr"] = float((df.E_soc - df.E_nonAI - df.E_AI - df.E_P).abs().max())
    res["T3_no_spillover_2024"] = bool((df[df.year == 2024].E_P.abs() < 1e-9).all())
    p, _ = make_params(base, "S3", "base")
    o = paths[("S3", "base")]
    c = growth_decomposition(o, p)
    resid = c["dlnE_pot"] - (c["dlnI"] + c["dlnB_breadth"] + c["dlnC"]
                            + c["minus_gamma"] + c["dlnPUE"] + c["dlnM"])
    res["decomposition_max_residual"] = float(np.abs(resid).max())
    res["calibration_E_pot_2024_equals_E_inf_base"] = float(abs(o["E_pot"][0] - p.E_inf_base))
    res["price_2024_equals_1"] = float(abs(o["price_mean"][0] - 1))
    return res


def calibration_growth_2025(df):
    energy = df.pivot(index=["scenario", "tier"], columns="year", values="E_AI")
    energy = energy.loc[[(scenario, tier) for scenario in SCEN[1:] for tier in TIERS]]
    return pd.DataFrame({
        "E_AI_2024_TWh": energy[2024],
        "E_AI_2025_TWh": energy[2025],
        "growth_2025": energy[2025] / energy[2024] - 1,
    }).reset_index()


def main(data_dir=None):
    if data_dir and not (Path(data_dir) / "micro_results.json").is_file():
        raise FileNotFoundError("Formal V4.3 run is waiting for DATA/micro_results.json")
    base = build_base(data_dir)
    base = prepare_intensity(base)
    tag = "STAND-IN" if base["is_standin"] else "EXIOBASE"
    df, paths = scenario_grid(base)
    checks = structural_checks(df, paths, base)
    growth = calibration_growth_2025(df)
    calibration = {key: value for key, value in base["intensity_calibration"].items()
                   if key != "paths"}
    budget_anchors = df.loc[(df.scenario == "S1") & df.year.isin([2025, 2030, 2035])]
    tier_budget = budget_anchors.pivot(index="year", columns="tier", values="budget")
    budget_factors = tier_budget.div(tier_budget["base"], axis=0).to_dict(orient="index")
    meta = dict(mrio_source=base["mrio"]["source"], tau=base["tau_diag"], n_agent=base["n_agent"],
                adoption=dict(nu=base["adopt"]["nu"], t0_us=base["adopt"]["t0_us"],
                              nu_hh=base["adopt"]["nu_hh"], t0_hh=base["adopt"]["t0_hh"],
                              rel=base["adopt"]["rel"], hh_adopt=list(base["adopt"]["hh_adopt"])),
                structural_checks=checks, intensity_calibration=calibration,
                budget_factors=budget_factors)

    output = Path(OUT) if data_dir else Path(OUT) / "v43_migration" / "step5a_standin"
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / f"scenarios_{tag}.csv", index=False)
    growth.to_csv(output / f"calibration_2025_{tag}.csv", index=False)
    pd.DataFrame(make_table(), columns=["param", "value", "range", "unit", "source", "treatment"]).to_csv(
        output / "parameter_table.csv", index=False)
    pd.DataFrame(base["mrio"]["deduction"]).T.to_csv(output / f"ai_deduction_{tag}.csv")
    (output / "run_meta.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    return df, growth, calibration, checks, base


if __name__ == "__main__":
    df, growth, calibration, checks, base = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print(base["mrio"]["source"])
    print(json.dumps(calibration, indent=2))
    print(json.dumps(checks, indent=2))
    print(growth.to_string(index=False))
