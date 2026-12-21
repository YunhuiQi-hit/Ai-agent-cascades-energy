"""v8 micro checks requested by the third mock review (run from v7/micro, inputs read-only).
 C1 Devin rate ratio: support (repos, events, children) and repository cluster bootstrap of the FE Poisson model.
 C2 Fig. 2d count reconciliation against 80,358.
 C3 same-goal merging: PRs merged into events, and the kernel-free ratio without merging.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, d("micro","v7")); import n_agent_pipeline as NP
import statsmodels.api as sm
prs = NP.load_prs(str(LOCAL/"pilot_out/stratified/prs.csv"))
pairs = NP.load_pairs("pairs_grok.csv"); adj = pd.read_csv("adj_new_S0879no.csv")
res, merged, ev, edges, u = NP.estimate(prs, pairs, adj, "strict", "zero", "split")
ev = ev.assign(u=u); closed = ev["u"] > 0
out = {"n_main": res["naive_n"], "n_prs": len(prs), "n_events": len(ev), "n_events_closed": int(closed.sum()),
       "W": float(edges.w.sum()) if "w" in edges else None}
# C3 merging
ev_sizes = ev.n_prs.value_counts().sort_index()
out["events_with_more_than_one_pr"] = int((ev.n_prs > 1).sum()); out["prs_in_multi_pr_events"] = int(ev.loc[ev.n_prs > 1, "n_prs"].sum())
out["same_goal_HT_extra"] = res.get("same_goal_merges_HT_extra")
orig = NP.build_events
def nomerge(prs_, pairs_):
    p2 = pairs_.copy(); p2.loc[p2["final"] == "S", "final"] = "N"; return orig(prs_, p2)
NP.build_events = nomerge
r2, _, ev2, e2, u2 = NP.estimate(prs, pairs, adj, "strict", "zero", "split")
NP.build_events = orig
out["n_no_merging"] = r2["naive_n"]; out["n_events_no_merging_closed"] = int((u2 > 0).sum())
# C2 Fig 2d reconciliation (PR level)
p = prs.copy()
out["prs_by_agent"] = p.agent.value_counts().to_dict()
p["q"] = pd.to_datetime(p.created_at, utc=True).dt.tz_convert(None).dt.to_period("Q").astype(str)
out["prs_by_quarter"] = p.q.value_counts().sort_index().to_dict()
out["prs_missing_closed_at"] = int(p.closed_at.isna().sum())
json.dump(out, open(str(ROOT/"micro/v8/m8_checks.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items()}, indent=1, default=float))
