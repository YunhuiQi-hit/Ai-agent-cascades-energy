"""Shared helpers for the paper_v43 scripts (read-only use of build_params / run_all / v43_model).

- Real-data base is built once per 2024 AI base and cached (pickle) under paper_v43/_cache.
  build_base writes GDP diagnostics to ./outputs; we chdir into the cache dir so the formal outputs are untouched.
- Parameters that live only in params_sources.PARAMS are varied by temporarily changing the in-memory dict
  (context manager `pr_patch`, always restored); no source file is modified.
- Calibration rule (as sens_v43_real.py): every variant is passed through prepare_intensity, i.e. I_2025 is
  re-calibrated on S1 base; for parameters that do not enter the 2024-2025 S1 path this reproduces the main I_2025.
"""
import os, sys, pickle, hashlib, contextlib, copy
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
sys.path.insert(0, str(PIPE))
import build_params as B  # noqa: E402
from run_all import scenario_grid, SCEN, TIERS  # noqa: E402
from v43_model import run, growth_decomposition  # noqa: E402

sys.path.insert(0, str(PIPE.parent)); from paths import DATA as _DATA  # noqa: E402
DATA = str(_DATA)   # EXIOBASE, GDP, task-exposure inputs (see README)
OUT = PIPE / "outputs" / "paper_v43"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = HERE / "_cache"; CACHE.mkdir(exist_ok=True)
YEARS = list(B.YEARS)
PR = B.PR
FROZEN = ["v43_model.py", "v43_tests.py", "params_sources.py", "build_params.py", "run_all.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_hashes():
    return {f: sha(PIPE / f) for f in FROZEN}


def raw_base(E_AI_2024=None):
    key = "main" if E_AI_2024 is None else f"EAI{E_AI_2024:g}"
    f = CACHE / f"raw_{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    prev = Path.cwd(); os.chdir(CACHE)
    try:
        raw = B.build_base(DATA, E_AI_2024=E_AI_2024)
    finally:
        os.chdir(prev)
    assert not raw["is_standin"] and not raw["tau_standin"], "stand-in data detected"
    f.write_bytes(pickle.dumps(raw))
    return raw


@contextlib.contextmanager
def pr_patch(**kv):
    """Temporarily set PR[key]['value'] (in memory only)."""
    old = {k: copy.deepcopy(PR[k]) for k in kv}
    try:
        for k, v in kv.items():
            PR[k]["value"] = v
        yield
    finally:
        for k, v in old.items():
            PR[k].clear(); PR[k].update(v)


def hits(p, o):
    """budget-constrained flag per year (same rule as sens_v43_real.py)."""
    pot = o["E_pot"] + p.E_train
    return pot - o["E_AI"] > 1e-8 + 1e-9 * np.abs(pot)


def main_setting():
    """Main scheme: gamma 0.30, I_sat 4/12/21, c_agent 4, n_agent from micro_results.json."""
    return B.prepare_intensity(raw_base())


def parity_check(base):
    """Main run vs outputs/scenarios_EXIOBASE.csv; returns (max |dE_AI|, dict)."""
    df, paths = scenario_grid(base)
    formal = pd.read_csv(PIPE / "outputs" / "scenarios_EXIOBASE.csv")
    m = df.merge(formal, on=["scenario", "tier", "year"], suffixes=("", "_formal"))
    assert len(m) == len(df) == len(formal), (len(m), len(df), len(formal))
    par = {c: float((m[c] - m[c + "_formal"]).abs().max()) for c in ("E_AI", "E_soc", "E_nonAI", "E_P", "n", "psi")}
    return par, df, paths
