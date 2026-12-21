"""v7 micro analyses deferred in v6 (read-only on inputs; outputs next to this script).
 M1 cascade depth: observed chains of labelled links, and a Horvitz-Thompson estimate of the second-generation ratio
    (links whose parent is itself a child, per closed child event) compared with the first-generation ratio.
 M2 repository fixed-effects count model: Poisson pseudo-maximum likelihood of weighted children per closed parent event
    on agent product and parent quarter, with repository fixed effects and repository-clustered SEs; plus the share of
    variation in event-level children that lies between repositories.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
import json, numpy as np, pandas as pd, n_agent_pipeline as NP
import statsmodels.api as sm
prs = NP.load_prs(str(LOCAL/"pilot_out/stratified/prs.csv"))
pairs = NP.load_pairs("pairs_grok.csv"); adj = pd.read_csv("adj_new_S0879no.csv")
res, merged, ev, edges, u = NP.estimate(prs, pairs, adj, "strict", "zero", "split")
assert abs(res["naive_n"] - 0.02507) < 2e-4
ev = ev.assign(u=u); closed = ev["u"] > 0
out = {}

# ---------- M1 depth ----------
E = edges[["parent", "child", "repo", "w"]].copy()
children = set(E.child)
# observed chains: longest path in the labelled link graph
succ = E.groupby("parent")["child"].apply(list).to_dict()
memo = {}
def depth(x, seen=()):
    if x in memo: return memo[x]
    d = 1 + max([depth(c, seen + (x,)) for c in succ.get(x, []) if c not in seen] or [0])
    memo[x] = d; return d
roots = [p for p in succ if p not in children]
dist = pd.Series([depth(r) for r in roots]).value_counts().sort_index()
out["chain_length_links_from_roots"] = {int(k - 1): int(v) for k, v in dist.items()}
second = E[E.parent.isin(children)]
out["links_whose_parent_is_a_child"] = int(len(second)); out["links_total"] = int(len(E))
# HT second-generation ratio: sum over chains e1 (g->p) , e2 (p->c) of w1*w2, divided by estimated closed children sum w1
cl = set(ev.loc[closed, "event"])
w_child = E[E.child.isin(cl)].groupby("child")["w"].sum()        # estimated number of closed child events represented
num = 0.0
for _, e2 in second.iterrows():
    num += w_child.get(e2.parent, 0.0) * e2.w
den = float(w_child.sum())
n1 = res["naive_n"]; n2 = num / den if den > 0 else np.nan
# repository bootstrap of n2 and n1
rng = np.random.default_rng(20261221); repos = ev.repo.unique()
Er = {r: d for r, d in E.groupby("repo")}; Nc = ev[closed].groupby("repo").size()
per = []
for r in repos:
    d = Er.get(r); N1 = float(Nc.get(r, 0))
    if d is None: per.append((0.0, 0.0, 0.0, N1)); continue
    wc = d[d.child.isin(cl)].groupby("child")["w"].sum(); s2 = d[d.parent.isin(children)]
    per.append((float((s2.parent.map(wc).fillna(0) * s2.w).sum()), float(wc.sum()), float(d.w.sum()), N1))
per = np.array(per); bs = []
for b in range(2000):
    t = per[rng.integers(0, len(repos), len(repos))].sum(0)
    bs.append((t[0] / t[1] if t[1] else np.nan, t[2] / t[3]))
bs = np.array(bs)
out["n_first_generation_kernel_free_approx"] = n1
out["n_second_generation_HT"] = n2
out["n2_ci95"] = [float(np.nanpercentile(bs[:, 0], 2.5)), float(np.nanpercentile(bs[:, 0], 97.5))]
out["n2_over_n1"] = n2 / n1
out["P_bootstrap_n2_gt_n1"] = float(np.nanmean(bs[:, 0] > bs[:, 1]))

# ---------- M2 repository fixed effects ----------
pr_ev = prs.assign(key=prs.repo + "#" + prs.pr.astype(str))
_, pr2ev, _ = NP.build_events(prs, merged)
pr_ev["event"] = pr_ev["key"].map(pr2ev)
attr = pr_ev.sort_values("closed_at").groupby("event").agg(agent=("agent", "first")).reset_index()
D = ev[closed].merge(attr, on="event", how="left")
D["quarter"] = pd.to_datetime(D["created_at"], utc=True).dt.tz_convert(None).dt.to_period("Q").astype(str)
D["y"] = D["event"].map(E.groupby("parent")["w"].sum()).fillna(0.0)
D["agent"] = D["agent"].replace({"Cursor": "Other", "Google_Jules": "Other"})
D["quarter"] = D["quarter"].replace({"2024Q4": "<=2025Q1", "2025Q1": "<=2025Q1"})
# keep repositories with at least one weighted child (others drop out of the conditional likelihood anyway)
keep = D.groupby("repo")["y"].transform("sum") > 0
Dk = D[keep].copy()
X = pd.get_dummies(Dk[["agent", "quarter"]], drop_first=False).astype(float)
X = X.drop(columns=["agent_Claude_Code", "quarter_2025Q3"])
FE = pd.get_dummies(Dk["repo"], drop_first=True).astype(float)
Xf = pd.concat([X, FE], axis=1); Xf.insert(0, "const", 1.0)
m = sm.GLM(Dk["y"].values, Xf.values, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(Dk["repo"])[0]}, maxiter=200)
names = list(Xf.columns)
rr = []
for k in X.columns:
    i = names.index(k); b, se = m.params[i], m.bse[i]
    rr.append(dict(term=k, rate_ratio=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se))))
# pooled model without repository effects, same covariates, for comparison
Xp = X.copy(); Xp.insert(0, "const", 1.0)
mp = sm.GLM(Dk["y"].values, Xp.values, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(Dk["repo"])[0]})
for k in X.columns:
    i = list(Xp.columns).index(k); b, se = mp.params[i], mp.bse[i]
    rr.append(dict(term=k + " (pooled)", rate_ratio=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se))))
RR = pd.DataFrame(rr); RR.to_csv("M2_fe_rate_ratios.csv", index=False)
# between-repository share of variation in children per event (weighted y), and dispersion
g = D.groupby("repo")["y"]; tot = ((D.y - D.y.mean()) ** 2).sum()
betw = (g.size() * (g.mean() - D.y.mean()) ** 2).sum()
out["M2_repos_in_conditional_likelihood"] = int(Dk.repo.nunique()); out["M2_events"] = int(len(Dk))
out["between_repo_share_of_variance"] = float(betw / tot)
rep = D.groupby("repo").agg(W=("y", "sum"), N=("y", "size")); rep["n"] = rep.W / rep.N
out["repo_n_quantiles"] = {q: float(rep.n.quantile(q)) for q in (0.5, 0.75, 0.9, 0.99)}
out["share_repos_with_zero_links"] = float((rep.W == 0).mean())
out["top10_repos_share_of_W"] = float(rep.W.sort_values(ascending=False).head(10).sum() / rep.W.sum())
json.dump(out, open("micro_v7.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print(RR.round(3).to_string())
