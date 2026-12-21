import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
from common import *
fig=plt.figure(figsize=(180*MM,150*MM))
# a funnel
ax=fig.add_axes([0.14,0.73,0.30,0.235]); tag(ax,"a",-0.42)
st=[("Agent PRs\n(576 repositories)",80358),("Candidate pairs\nwith textual evidence",18158),("Sampled pairs\n(incl. 150 controls)",1839),("Sibling candidates\n(second stage)",306),("Parent–child links\nin final labels",465)]
y=np.arange(len(st))[::-1]
ax.barh(y,[v for _,v in st],color=["#257de0"]*3+["#9cc3ef","#257de0"],height=0.6,edgecolor="white")
for yy,(n,v) in zip(y,st): ax.text(v*1.15,yy,f"{v:,}",va="center",fontsize=6.3)
ax.set_xscale("log"); ax.set_xlim(100,4e5); ax.set_yticks(y); ax.set_yticklabels([n for n,_ in st])
ax.set_xlabel("Count (log scale)"); grid(ax,"x")
src=[("Title/body",4116),("Comments",4184),("Review",489),("Commit msg",5763),("Issue bridge",3606)]
ax.text(0.99,0.62,"Candidates by source:\n"+"\n".join(f"{a} {b:,}" for a,b in src),transform=ax.transAxes,ha="right",va="top",fontsize=5.6,color=MUTED)
# b agreement
ax=fig.add_axes([0.70,0.73,0.27,0.235]); tag(ax,"b",-0.62)
rows=[("Stage 1, all 1,839 pairs",0.832,0),("  batches 001–006b (300)",0.859,0),("  batches 007–037 (1,539)",0.826,0),("Stage 2, 306 siblings",0.796,0),
      ("Claude–GPT (007–037)",0.830,1),("Claude–Grok (007–037)",0.829,1),("GPT–Grok (007–037)",0.821,1),
      ("Second annotator vs final, 4 classes",0.813,2),("Second annotator vs final, link or not",0.890,2)]
y=np.arange(len(rows))[::-1]; pal=["#257de0","#9cc3ef","#f47230"]
ax.barh(y,[r[1] for r in rows],color=[pal[r[2]] for r in rows],height=0.6,edgecolor="white")
for yy,r in zip(y,rows): ax.text(r[1]+0.01,yy,f"{r[1]:.3f}",va="center",fontsize=6)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0.6,0.95)
ax.axvline(0.8,color=MUTED,lw=0.6,ls=(0,(2,2)))
ax.set_xlabel("Agreement (κ)"); grid(ax,"x")
ax.legend([plt.Rectangle((0,0),1,1,color=c) for c in pal],["Fleiss' κ, three models","Cohen's κ, model pairs","Cohen's κ, blind second annotator (300 pairs)"],loc="upper center",bbox_to_anchor=(0.2,-0.235),ncol=2,fontsize=5.6,borderaxespad=0)
# c estimates
ax=fig.add_axes([0.205,0.07,0.13,0.52]); tag(ax,"c",-1.45)
mv=json.load(open(MI+"micro_v5.json")); fw=mv["fixed_window"]; kf=mv["kernel_free"]
B="#257de0"; G="#5f6b7a"; O="#f47230"
var=[("Primary: links / closed events",0.0251,kf["ci95_repo_cluster_size_stratified"],B),
     ("Plain repository bootstrap",0.0251,kf["ci95_repo_cluster"],G)]
for d in ["7","14","30","60","90"]: var.append((f"Fixed {d}-day window",fw[d]["n"],fw[d]["ci95"],G))
var+=[("Hawkes MLE (timing extension)",0.0260,[0.0181,0.0344],G),
      ("Cannot tell at stratum rate",0.0259,None,G),("Cannot tell = link",0.0297,None,G),("Full credit to each parent",0.0348,None,G),
      ("Link + full credit (upper)",0.0397,None,G),("Positive control counted",0.0317,None,G),
      ("Blind second annotator (R = 0.99)",0.0249,[0.0251*0.904,0.0251*1.087],O),("Author audit of negatives (+6%)",0.0267,None,O),
      ("Recall-corrected (recall 0.57)",0.044,[0.035,0.097],O)]
y=np.arange(len(var))[::-1]
for yy,(l,n,ci,c) in zip(y,var):
    if ci: ax.plot(ci,[yy,yy],color=c,lw=1.2,solid_capstyle="round")
    ax.plot(n,yy,"o",ms=4.2,color=c,mec="white",mew=0.6)
    ax.text(1.04,yy,f"{n:.4f}"+(f"  [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""),va="center",fontsize=5.6,color=INK,transform=ax.get_yaxis_transform())
for sep in [len(var)-2.5,len(var)-7.5,len(var)-13.5]: ax.axhline(sep,color=GRID,lw=0.6)
ax.axvline(0.0251,color=B,lw=0.6,ls=(0,(2,2)))
ax.set_yticks(y); ax.set_yticklabels([v[0] for v in var]); ax.set_xlim(0,0.10)
ax.set_xlabel("Branching ratio, n$_{agent}$"); grid(ax,"x")
ax.text(1.04,1.01,"Estimate [95% CI]",transform=ax.transAxes,ha="left",fontsize=5.6,color=MUTED)
# d heterogeneity
ax=fig.add_axes([0.605,0.07,0.10,0.52]); tag(ax,"d",-1.5)
h=pd.read_csv(MI+"heterogeneity_30d.csv",encoding="utf-8-sig")
lab={"Claude_Code":"Claude Code","Copilot":"Copilot","OpenAI_Codex":"Codex","Devin":"Devin","Cursor":"Cursor","Google_Jules":"Jules",
     "L":"Large (≥500 candidates)","M":"Medium","S":"Small (≤54)","feature":"Feature","refactor/chore":"Refactor/chore","fix":"Fix","test":"Test","docs":"Docs",
     "True":"Human commented","False":"No human comment"}
order=[("agent",["Claude_Code","Copilot","OpenAI_Codex","Devin","Cursor"]),("quarter",["2025Q2","2025Q3","2025Q4","2026Q1"]),("size",["L","M","S"]),
       ("task_type",["feature","refactor/chore","fix","test","docs"]),("human_touch",["True","False"])]
rows=[]
for dim,gs in order:
    for g in gs:
        r=h[(h.dim==dim)&(h.group.astype(str)==g)].iloc[0]; rows.append((dim,lab.get(g,g),r.n30,r.ci95_lo,r.ci95_hi,int(r.events)))
    rows.append(None)
rows=rows[:-1]
yy=len(rows); cols={"agent":B,"quarter":O,"size":G,"task_type":"#00b894","human_touch":"#8a5d00"}
ylab=[];ypos=[]
for r in rows:
    yy-=1
    if r is None:
        ax.axhline(yy,color=GRID,lw=0.6); continue
    dim,l,n,lo,hi,ev=r
    if pd.notna(lo): ax.plot([lo,hi],[yy,yy],color=cols[dim],lw=1.2)
    ax.plot(n,yy,"o",ms=4,color=cols[dim],mec="white",mew=0.6); ylab.append(f"{l} ({ev:,})"); ypos.append(yy)
ax.set_yticks(ypos); ax.set_yticklabels(ylab,fontsize=5.6); ax.set_ylim(-0.7,len(rows)-0.3)
seps=[i for i,r in enumerate(rows) if r is None]; starts=[0]+[i+1 for i in seps]
for st,t in zip(starts,["Agent","Parent quarter","Repository size","Task type","Human involvement"]):
    ax.text(0.099,len(rows)-1-st+0.42,t,ha="right",va="center",fontsize=5.0,color=MUTED,style="italic")
ax.axvline(0.0222,color=B,lw=0.6,ls=(0,(2,2))); ax.set_xlim(0,0.10); ax.set_xticks([0,0.05,0.10])
ax.set_xlabel("n$_{agent}$, 30-day window"); grid(ax,"x")
ax.text(1.02,1.01,"Parent events in brackets; dashed: all events",transform=ax.transAxes,ha="right",fontsize=5.4,color=MUTED)
# e within-task
ax=fig.add_axes([0.885,0.07,0.095,0.52]); tag(ax,"e",-1.1)
f=json.load(open(str(ROOT/"data/derived/results_v2.json"))); o=f["overall"]; ba=f["by_agent"]
rows=[("Machine first",o["early"]["n_in_AI"],o["early"]["n_in_AI_ci95"],B),("Machine first, late order",o["late"]["n_in_AI"],o["late"]["n_in_AI_ci95"],B),
      ("Human first",o["early"]["human_priority"]["n_in_AI"],o["early"]["human_priority"]["n_in_AI_ci95"],B)]
for k in ["Claude_Code","Copilot","Cursor","Devin","OpenAI_Codex"]:
    if k in ba: rows.append((lab.get(k,k)+f" ({ba[k]['n_pr']})",ba[k]["early"]["n_in_AI"],ba[k]["early"]["n_in_AI_ci95"],G))
y=np.arange(len(rows))[::-1]
for yy,(l,n,ci,c) in zip(y,rows):
    ax.plot(ci,[yy,yy],color=c,lw=1.2); ax.plot(n,yy,"o",ms=4,color=c,mec="white",mew=0.6)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows],fontsize=5.6); ax.set_xlim(0,0.6)
ax.axhline(y[2]-0.5,color=GRID,lw=0.6); ax.set_xlabel("n$_{within}$"); grid(ax,"x")
save(fig,"Fig2")
