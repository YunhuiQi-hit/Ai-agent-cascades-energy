import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
from common import *
M9=d("macro","v9")
sm=pd.read_csv(M9+"K9_series.csv"); kg=pd.read_csv(M9+"K9_kstar_grid_deliv.csv")
sm["dE_enduse"]=sm.dE_nonAI-sm.dE_power_conv
fig=plt.figure(figsize=(180*MM,64*MM))
gs=fig.add_gridspec(1,3,width_ratios=[1.35,1,1],wspace=0.42,left=0.08,right=0.98,bottom=0.17,top=0.88)
ax=fig.add_subplot(gs[0]); tag(ax,"a",-0.17)
d=sm[sm.year==2035]
comps=[("dE_AI","AI electricity","#4d4d4d"),("dE_enduse","End-use sectors","#b8b8b8"),("dE_P","Physical spillovers","#000000")]
x=0; xt=[]; xl=[]
for s in ["S1","S2","S3","S4"]:
    for t in ["low","base","high"]:
        r=d[(d.scenario==s)&(d.tier==t)].iloc[0]; pos=0; neg=0
        for c,l,col in comps:
            val=r[c]
            if val>=0: ax.bar(x,val,bottom=pos,color=col,width=0.75,edgecolor="white",linewidth=0.5); pos+=val
            else: ax.bar(x,val,bottom=neg,color=col,width=0.75,edgecolor="white",linewidth=0.5); neg+=val
        ax.plot(x,r.dE_full,"o",ms=3.2,mfc="white",mec=SC[s],mew=0.8,zorder=5)
        ax.plot(x,r.dE_deliv,"D",ms=4,color=SC[s],mec="white",mew=0.6,zorder=6)
        if t=="base": ax.text(x,1170,f"{s}\n{r.dE_deliv:+.0f}",ha="center",va="bottom",fontsize=5.8,fontweight="bold",color=SC[s],linespacing=1.1)
        xt.append(x); xl.append({"low":"L","base":"B","high":"H"}[t]); x+=1
    x+=0.6
ax.axhline(0,color=INK,lw=0.6); ax.set_xticks(xt); ax.set_xticklabels(xl,fontsize=6)
ax.set_ylabel("Change vs S0, 2035 (TWh)"); ax.set_ylim(-1400,1500); grid(ax); ax.text(0.0,1.0,"Baseline-tier totals (B), power sector excluded",transform=ax.transAxes,fontsize=5.6,color=MUTED,va="bottom")
h=[plt.Rectangle((0,0),1,1,color=c) for _,_,c in comps]+[plt.Line2D([],[],marker="D",ls="",color="#555",ms=4),plt.Line2D([],[],marker="o",ls="",mfc="white",mec="#555",ms=3.2)]
ax.legend(h,[l for _,l,_ in comps]+["Total, power sector excluded","Total incl. power-plant losses"],loc="lower right",ncol=1,fontsize=5.4)
ax.text(1.0,-0.13,"Unconstrained, 2024 base 103 TWh; L, B, H: low, baseline, high tier",transform=ax.transAxes,ha="right",va="top",fontsize=5.6,color=MUTED)
ax=fig.add_subplot(gs[1]); tag(ax,"b",-0.27)
for s in ["S1","S2","S3","S4"]:
    cu={}
    for t in ["low","base","high"]:
        q=sm[(sm.scenario==s)&(sm.tier==t)&(sm.year>=2025)].sort_values("year"); cu[t]=(q.year.values,np.cumsum(q.dE_deliv.values)/1000)
    lo=np.minimum(cu["low"][1],cu["high"][1]); hi=np.maximum(cu["low"][1],cu["high"][1])
    ax.fill_between(cu["base"][0],lo,hi,color=SC[s],alpha=0.13,lw=0); ax.plot(*cu["base"],color=SC[s],lw=1.5)
    ax.text(2035.3,cu["base"][1][-1]+{"S2":0.25,"S3":-0.25}.get(s,0),s,color=SC[s],fontsize=6.5,va="center",fontweight="bold")
ax.axhline(0,color=INK,lw=0.6); ax.set_xlim(2025,2035); ax.set_xticks([2025,2028,2031,2035])
ax.set_ylabel("Cumulative change since 2025 (PWh)"); grid(ax)
ax=fig.add_subplot(gs[2]); tag(ax,"c",-0.27)
for yr,c in [(2030,"#257de0"),(2035,"#f47230")]:
    q=kg[kg.year==yr]; xv=q.eta*q.s_phi; ax.plot(xv,q.kstar,"o",ms=2.6,color=c,alpha=0.8)
    a=q.a.mean(); k0=q.c0.mean(); xx=np.linspace(0,0.16,20); ax.plot(xx,k0+a*xx,color=c,lw=1,label=f"{yr}")
xx=np.linspace(0,0.16,20); ax.plot(xx,0.0161+0.440*xx,color="#f47230",lw=0.8,ls=(0,(3,2)),label="2035, mixed boundary")
ax.add_patch(plt.Rectangle((0.8*0.035,0),0.8*0.025,0.02,fill=True,fc="#00000010",ec=MUTED,lw=0.6,ls=(0,(2,2))))
ax.text(0.8*0.035,0.0215,"realised",fontsize=5.6,color=MUTED)
ax.text(0.004,0.176,"AI saves energy",fontsize=6,color="#1b5fae",va="top"); ax.text(0.155,0.004,"AI adds energy",fontsize=6,color="#b5501f",ha="right")
ax.set_xlim(0,0.16); ax.set_ylim(0,0.18); ax.set_xlabel("Price rebound, η·λ·s$_φ$"); ax.set_ylabel("Break-even efficiency saving, κ*"); grid(ax,"both")
ax.legend(loc="upper left",bbox_to_anchor=(0,0.93),fontsize=5.6,handlelength=1.6)
save(fig,"Fig5")
