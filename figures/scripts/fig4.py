from common import *
A=pd.read_csv(M+"A_unconstrained_vs_budget.csv",dtype={"base":str}); g=pd.read_csv(M+"A2_gamma_unconstrained.csv",dtype={"base":str}); L=pd.read_csv(M+"E_lhs.csv")
fig=plt.figure(figsize=(180*MM,62*MM))
gs=fig.add_gridspec(1,3,wspace=0.42,left=0.07,right=0.98,bottom=0.17,top=0.88)
ax=fig.add_subplot(gs[0]); tag(ax,"a",-0.22)
u=A[(A["mode"]=="unconstrained")&(A.year==2030)&(A.scenario!="S0")]
bases=[("103","103 TWh"),("89(approx: 88 MRIO, E_AI=89)","89 TWh"),("88","88 TWh")]
for j,(bk,bl) in enumerate(bases):
    for i,s in enumerate(["S1","S2","S3","S4"]):
        q=u[(u.base==bk)&(u.scenario==s)].set_index("tier").E_AI/IEA30; x=i+(j-1)*0.24
        ax.plot([x,x],[q["low"],q["high"]],color=SC[s],lw=1.0,alpha=0.6)
        ax.plot(x,q["base"],["o","s","^"][j],ms=3.8,color=SC[s],mec="white",mew=0.5)
ax.axhline(1,color=INK,lw=0.8,ls=(0,(3,2)))
ax.set_xticks(range(4)); ax.set_xticklabels(["S1","S2","S3","S4"]); ax.set_ylabel("2030 demand / IEA projection"); grid(ax)
ax.legend([plt.Line2D([],[],marker=m,ls="",color="#555",ms=3.8) for m in "os^"]+[plt.Line2D([],[],color=INK,lw=0.8,ls=(0,(3,2)))],[b for _,b in bases]+["IEA 465 TWh"],title="2024 AI electricity",title_fontsize=5.8,loc="upper left")
ax.text(0.99,0.02,"Marker: baseline tier; bar: low–high tier",transform=ax.transAxes,ha="right",fontsize=5.5,color=MUTED)
ax=fig.add_subplot(gs[1]); tag(ax,"b",-0.22)
for bk,lab,ls in [("main","103 TWh","-"),("EAI88","88 TWh",(0,(2,1.2)))]:
    for s in ["S1","S3"]:
        d=g[(g.base==bk)&(g.scenario==s)].sort_values("gamma"); ax.plot(d.gamma,d.E30,color=SC[s],ls=ls,lw=1.3)
    mx=g[(g.base==bk)&(g.scenario!="S0")].groupby("gamma").E30.max(); thr=mx[mx<=IEA30].index.min()
    ax.axvline(thr,color=MUTED,lw=0.6,ls=ls); ax.text(thr+0.005,1000 if bk=="main" else 900,f"γ ≥ {thr:.2f}\n({lab})",fontsize=5.6,color=MUTED,va="top")
ax.axhline(IEA30,color=INK,lw=0.8,ls=(0,(3,2))); ax.axvline(0.30,color="#bbbbbb",lw=0.5); ax.text(0.302,1080,"central γ",fontsize=5.3,color=MUTED,rotation=90,va="top")
ax.set_xlabel("Hardware efficiency, γ (yr$^{-1}$)"); ax.set_ylabel("2030 AI electricity (TWh)"); ax.set_xlim(0.2,0.6); ax.set_ylim(0,1100); grid(ax)
ax.legend([plt.Line2D([],[],color=SC["S1"]),plt.Line2D([],[],color=SC["S3"]),plt.Line2D([],[],color="#555"),plt.Line2D([],[],color="#555",ls=(0,(2,1.2)))],["S1 (≈S2)","S3 (≈S4)","103 TWh base","88 TWh base"],loc="lower left",fontsize=5.6)
ax=fig.add_subplot(gs[2]); tag(ax,"c",-0.22)
L=L[L.ok==True]; bins=np.linspace(0,1500,46)
for e,c in [(103.0,"#257de0"),(88.0,"#f47230")]:
    v=L[L.E2024==e].u_EAI_2030; ax.hist(v,bins=bins,color=c,alpha=0.45,label=f"{e:.0f} TWh: {np.mean(v>IEA30):.0%} above",edgecolor="none")
ax.axvline(IEA30,color=INK,lw=0.8,ls=(0,(3,2)))
ax.set_xlabel("2030 AI electricity, joint draws (TWh)"); ax.set_ylabel("Draws"); grid(ax); ax.legend(title="2024 base",title_fontsize=5.8,loc="center right")
save(fig,"Fig4")
