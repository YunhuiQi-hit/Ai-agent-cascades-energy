"""v5 helpers: frozen V4.3 code, real-data cache, WildChat n_assist/n_auto (as anchor1212_nWC), in-memory overrides only."""
import sys, pickle, copy, contextlib, hashlib
from pathlib import Path
import numpy as np, pandas as pd
PIPE = Path(__file__).resolve().parents[2] / "model"   # frozen V4.3 model code
sys.path.insert(0, str(PIPE))
import build_params as B
from v43_model import run, validate, growth_decomposition
from run_all import SCEN, TIERS
PR = B.PR; YEARS = list(B.YEARS); K = {y: i for i, y in enumerate(YEARS)}
FROZEN = {"v43_model.py": "bcfe6f2552acc707e5189686671114bda65de20be6c0485d91f4d80bfb83bf75",
          "params_sources.py": "2130d5bb0ae4811294b2cb6005a30ab407314151412d0d4bcceecf5268a4adda",
          "build_params.py": "d7d356d474d4710a899e58b8e210bb95774df9ce2950d5414630b1ad4233c71a",
          "run_all.py": "4ec6adb6e9d149996419dca463106575e5219ec908c612a8d8e9c203fdd92279"}
def check_frozen():
    for f, h in FROZEN.items():
        assert hashlib.sha256((PIPE / f).read_bytes()).hexdigest() == h, f
check_frozen()
# anchor1210 values
for k, d in {"kappa": dict(value=0.04, low=0.02, high=0.06), "kappa_high": dict(value=0.06),
             "s_phi": dict(value=0.07, low=0.02, high=0.15), "s_phi_high": dict(value=0.15)}.items():
    PR[k].update(d)
NWC = {"assist": dict(point=0.0, high=0.018), "auto": dict(point=0.0070, high=0.017)}
_orig = B.make_params
def make_params(base, scen="S1", tier="base", **kw):
    p, fl = _orig(base, scen, tier, **kw)
    key = "high" if scen in ("S3", "S4") else "point"
    p.n_m = np.array(p.n_m, float).copy(); p.n_m[0], p.n_m[1] = NWC["assist"][key], NWC["auto"][key]
    return p, fl
B.make_params = make_params
PR["n_assist"]["value"] = 0.0; PR["n_auto"]["value"] = 0.0070
CACHE = PIPE / "paper_v43" / "_cache"
def raw_base(tag="main", n_agent=None):
    r = pickle.loads((CACHE / f"raw_{tag}.pkl").read_bytes())
    if n_agent is not None:
        r["n_agent"] = dict(r["n_agent"], **n_agent)
    return r
N_FINAL = dict(point=0.0251, low=0.0177, high=0.0326, beta=80.2, source="kernel-free ratio, final labels 2026-12-16, size-stratified repo bootstrap")
def hits(p, o):
    pot = o["E_pot"] + p.E_train
    return pot - o["E_AI"] > 1e-8 + 1e-9 * np.abs(pot)
@contextlib.contextmanager
def pr_patch(**kv):
    old = {k: copy.deepcopy(PR[k]) for k in kv}
    try:
        for k, v in kv.items(): PR[k]["value"] = v
        yield
    finally:
        for k, v in old.items(): PR[k].clear(); PR[k].update(v)
UNC = 1e6   # budget_scale that removes the power budget (training path unchanged)
def grid(base, scen=SCEN, tiers=TIERS, **ov):
    R = {}
    for s in scen:
        for t in tiers:
            p, kw = B.make_params(base, s, t, **ov)
            R[(s, t)] = (p, run(p, **kw), kw)
    return R
def dE(R, s, t, y, key="E_soc"):
    return R[(s, t)][1][key][K[y]] - R[("S0", t)][1][key][K[y]]
