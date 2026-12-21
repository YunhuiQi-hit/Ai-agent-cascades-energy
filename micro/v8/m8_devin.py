import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, d("micro","v7")); import n_agent_pipeline as NP
import statsmodels.api as sm
prs = NP.load_prs(str(LOCAL/"pilot_out/stratified/prs.csv"))
pairs = NP.load_pairs("pairs_grok.csv"); adj = pd.read_csv("adj_new_S0879no.csv")
res, merged, ev, edges, u = NP.estimate(prs, pairs, adj, "strict", "zero", "split")
ev = ev.assign(u=u); closed = ev["u"] > 0
# no-merging W and closed count
orig = NP.build_events
def nomerge(a, b):
    b2 = b.copy(); b2.loc[b2["final"] == "S", "final"] = "N"; return orig(a, b2)
NP.build_events = nomerge
r2, _, ev2, e2, u2 = NP.estimate(prs, pairs, adj, "strict", "zero", "split"); NP.build_events = orig
print("nomerge W", e2.w.sum(), "closed", (u2 > 0).sum(), "raw ratio", e2.w.sum() / (u2 > 0).sum(), "main W", edges.w.sum(), "closed", closed.sum())
E = edges[["parent", "child", "repo", "w"]]
pr_ev = prs.assign(key=prs.repo + "#" + prs.pr.astype(str)); _, pr2ev, _ = NP.build_events(prs, merged)
pr_ev["event"] = pr_ev["key"].map(pr2ev)
attr = pr_ev.sort_values("closed_at").groupby("event").agg(agent=("agent", "first")).reset_index()
D = ev[closed].merge(attr, on="event", how="left")
D["quarter"] = pd.to_datetime(D["created_at"], utc=True).dt.tz_convert(None).dt.to_period("Q").astype(str)
D["y"] = D["event"].map(E.groupby("parent")["w"].sum()).fillna(0.0)
D["agent"] = D["agent"].replace({"Cursor": "Other", "Google_Jules": "Other"})
D["quarter"] = D["quarter"].replace({"2024Q4": "<=2025Q1", "2025Q1": "<=2025Q1"})
Dk = D[D.groupby("repo")["y"].transform("sum") > 0].copy()
sup = Dk.groupby("agent").agg(events=("y", "size"), repos=("repo", "nunique"), events_with_child=("y", lambda s: int((s > 0).sum())), W=("y", "sum"))
sup["repos_with_child"] = Dk[Dk.y > 0].groupby("agent").repo.nunique()
print(sup)
# which repos contain Devin events, and do they also contain Claude Code events?
dv = Dk[Dk.agent == "Devin"].repo.unique(); print("Devin repos", len(dv))
print(Dk[Dk.repo.isin(dv)].groupby(["repo", "agent"]).agg(n=("y", "size"), W=("y", "sum")).unstack(fill_value=0).round(1))
def fit(d):
    X = pd.get_dummies(d[["agent", "quarter"]]).astype(float)
    X = X.drop(columns=[c for c in ["agent_Claude_Code", "quarter_2025Q3"] if c in X])
    FE = pd.get_dummies(d["repo"], drop_first=True).astype(float)
    Xf = pd.concat([X, FE], axis=1); Xf.insert(0, "const", 1.0)
    m = sm.GLM(d["y"].values, Xf.values, family=sm.families.Poisson()).fit(maxiter=100, disp=0)
    return dict(zip(Xf.columns, m.params))
rng = np.random.default_rng(20261221); repos = Dk.repo.unique(); G = {r: g for r, g in Dk.groupby("repo")}
bs = []
for b in range(300):
    pick = rng.choice(repos, len(repos)); d = pd.concat([G[r].assign(repo=f"{r}@{i}") for i, r in enumerate(pick)])
    try: p = fit(d)
    except Exception: continue
    bs.append({k: p.get(k, np.nan) for k in ["agent_Devin", "agent_Copilot", "agent_OpenAI_Codex", "quarter_2025Q4", "quarter_2026Q1"]})
B = pd.DataFrame(bs); q = np.exp(B.quantile([0.025, 0.5, 0.975]))
print(len(B)); print(q.round(2)); print("Devin draws with Devin absent:", B.agent_Devin.isna().mean())
q.to_csv(str(ROOT/"micro/v8/m8_fe_bootstrap.csv")); sup.to_csv(str(ROOT/"micro/v8/m8_agent_support.csv"))
