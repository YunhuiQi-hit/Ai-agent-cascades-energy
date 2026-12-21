"""v9 heterogeneity: leave-out-top-10 repos, grouped amplification, second-generation chain trace."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
import json, numpy as np, pandas as pd, n_agent_pipeline as NP
prs = NP.load_prs(str(LOCAL/"pilot_out/stratified/prs.csv"))
pairs = NP.load_pairs("pairs_grok.csv"); adj = pd.read_csv("adj_new_S0879no.csv")
res, merged, ev, edges, u = NP.estimate(prs, pairs, adj, "strict", "zero", "split")
ev = ev.assign(u=u); closed = ev.u > 0
P = pd.read_csv(str(LOCAL/"pilot_out/stratified/prs.csv"))
P["event"] = P.repo + "#" + P.pr.astype(str)
ev["agent"] = ev.event.map(P.set_index("event").agent)
print("agent missing", ev.agent.isna().sum(), ev.agent.value_counts().to_dict())
E = edges.copy()
SC = res["n_closed"]/float(closed.sum())  # same-goal merge adjustment, applied uniformly
print(E.columns.tolist(), ev.columns.tolist())
W = E.groupby("repo").w.sum(); N = ev[closed].groupby("repo").size().astype(float)*SC
R = pd.DataFrame({"N": N}).join(W.rename("W")).fillna(0.0)
n0 = R.W.sum()/R.N.sum(); out = {"n_all": n0, "W": R.W.sum(), "N": R.N.sum()}
top = R.W.sort_values(ascending=False)
out["top10_share_W"] = top.head(10).sum()/R.W.sum()
out["top10"] = [(r, round(R.W[r],1), int(R.N[r]), round(R.W[r]/R.N[r],3)) for r in top.head(10).index]
rng = np.random.default_rng(20261221)
def boot(Rx, B=2000):
    a = Rx[["W","N"]].values; k=len(a); s=[]
    for _ in range(B):
        t=a[rng.integers(0,k,k)].sum(0); s.append(t[0]/t[1])
    return [float(np.percentile(s,2.5)), float(np.percentile(s,97.5))]
out["ci_all"] = boot(R)
for k in (1,5,10):
    Rx = R.drop(top.head(k).index); out[f"n_drop_top{k}"] = Rx.W.sum()/Rx.N.sum(); out[f"ci_drop_top{k}"] = boot(Rx)
# grouped amplification
ev_c = ev[closed]
size = ev.groupby("repo").size()
bins = pd.cut(size, [0,50,200,1000,1e9], labels=["≤50","51–200","201–1000",">1000"])
R["size"] = bins.reindex(R.index)
agent_of = ev.groupby("repo").agent.agg(lambda s: s.value_counts().index[0]) if "agent" in ev else None
def amp(group_col):
    g = R.groupby(group_col).agg(N=("N","sum"), W=("W","sum")); g["n"]=g.W/g.N
    A = (g.N/(1-g.n)).sum()/g.N.sum(); return g, A
out["A_pooled"] = 1/(1-n0)
g, A = amp("size"); out["size_groups"] = g.round(4).reset_index().astype(str).values.tolist(); out["A_size"] = A
# agent grouping at event level: edges carry child agent?
if "agent" in ev.columns:
    Na = ev_c.groupby("agent").size().astype(float)*SC
    ch_agent = ev.set_index("event").agent
    Wa = E.assign(agent=E.child.map(ch_agent)).groupby("agent").w.sum()
    ga = pd.DataFrame({"N":Na}).join(Wa.rename("W")).fillna(0); ga["n"]=ga.W/ga.N
    out["agent_groups"] = ga.round(4).reset_index().astype(str).values.tolist()
    out["A_agent"] = (ga.N/(1-ga.n)).sum()/ga.N.sum()
    # agent x size
    ev2 = ev_c.assign(size=ev_c.repo.map(bins))
    Nas = ev2.groupby(["agent","size"]).size().astype(float)*SC
    Was = E.assign(agent=E.child.map(ch_agent), size=E.repo.map(bins)).groupby(["agent","size"]).w.sum()
    gas = pd.DataFrame({"N":Nas}).join(Was.rename("W")).fillna(0); gas["n"]=gas.W/gas.N
    out["A_agent_size"] = (gas.N/(1-gas.n)).sum()/gas.N.sum(); out["max_cell_n"] = float(gas.n.max())
# repo-level with shrinkage (empirical Bayes gamma-Poisson toward pooled n), not raw ratios
m = n0; k0 = 200.0  # prior strength in closed events
nr = (R.W + k0*m)/(R.N + k0)
out["A_repo_shrunk_k200"] = float((R.N/(1-nr)).sum()/R.N.sum()); out["max_repo_n_shrunk"] = float(nr.max())
for kk in (50, 1000):
    nr2=(R.W+kk*m)/(R.N+kk); out[f"A_repo_shrunk_k{kk}"]=float((R.N/(1-nr2.clip(upper=0.9))).sum()/R.N.sum())
for key in [x for x in out if x.startswith("A_")]: out["neff_"+key[2:]] = 1-1/out[key]
# second-generation chain trace
children=set(E.child); sec=E[E.parent.isin(children)]
mp = merged.set_index("pair_id") if "pair_id" in merged.columns else None
tr=[]
for _,e2 in sec.iterrows():
    e1 = E[E.child==e2.parent]
    tr.append({"gen2": e2.to_dict(), "gen1": e1.to_dict("records")})
out["second_gen"] = tr
json.dump(out, open("het9.json","w"), indent=1, default=str, ensure_ascii=False)
print(json.dumps({k:v for k,v in out.items() if k!="second_gen"}, indent=1, default=str, ensure_ascii=False))
print(json.dumps(tr, indent=1, default=str, ensure_ascii=False)[:3000])
