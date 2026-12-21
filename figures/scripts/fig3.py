from common import *
sm=S("103"); dec=pd.read_csv(M+"I_decomposition.csv",dtype={"base":str}); orth=pd.read_csv(M+"D_orthogonal.csv"); k1=pd.read_csv(M7+"K1_map.csv")
fig=plt.figure(figsize=(180*MM,66*MM))
gs=fig.add_gridspec(1,4,width_ratios=[1.0,0.85,0.7,0.95],wspace=0.95,left=0.065,right=0.985,bottom=0.17,top=0.9)
# a ---------------------------------------------------------------
ax=fig.add_subplot(gs[0]); tag(ax,"a",-0.25)
for s in ["S0","S1","S2","S3","S4"]:
    d={t:sm[(sm.scenario==s)&(sm.tier==t)].sort_values("year") for t in ["low","base","high"]}
    if s in("S1","S3"): ax.fill_between(d["low"].year,d["low"].E_AI,d["high"].E_AI,color=SC[s],alpha=0.13,lw=0)
    ax.plot(d["base"].year,d["base"].E_AI,color=SC[s],lw=1.4 if s!="S0" else 1.1,ls="-" if s in("S0","S1","S3") else (0,(2,1.2)),zorder=3)
b=sm[(sm.scenario=="S1")&(sm.tier=="base")].sort_values("year"); b=b[b.year>=2025]
ax.plot(b.year,b.budget,color=INK,lw=0.9,ls=(0,(3,2)),zorder=4)
ax.set_xlim(2024,2035); ax.set_ylim(0,1200); ax.set_ylabel("AI electricity (TWh yr$^{-1}$)"); ax.set_xticks([2024,2027,2030,2035]); grid(ax)
# direct labels at the right edge
last={s:sm[(sm.scenario==s)&(sm.tier=="base")&(sm.year==2035)].E_AI.iloc[0] for s in SC}
ax.text(2031.2,760,"S3, S4",color="#00926f",fontsize=6,ha="center",va="bottom")
ax.text(2032.6,330,"S1, S2",color=SC["S1"],fontsize=6,ha="center",va="top")
ax.text(2034.8,last["S0"]+20,"S0",color=SC["S0"],fontsize=6,ha="right",va="bottom")
ax.text(2034.9,700,"IEA",fontsize=6,color=INK,ha="right",va="bottom")
ax.text(0.03,0.97,"Unconstrained demand\n2024 base 103 TWh\nShading: low–high tier",transform=ax.transAxes,va="top",fontsize=5.6,color=MUTED)
# b ---------------------------------------------------------------
ax=fig.add_subplot(gs[1]); tag(ax,"b",-0.72)
comp=[("dlnB_breadth","Adoption breadth"),("dlnI","Usage intensity"),("dlnC","Task cost"),("minus_gamma","Hardware (−γ)"),("dlnPUE","DC overhead"),("dlnM","Cascades"),("dlnE_pot","Total")]
y=np.arange(len(comp))[::-1]; hh=0.36
for s,off in [("S1",hh/2),("S3",-hh/2)]:
    r=dec[(dec.base=="103")&(dec.scenario==s)&(dec.tier=="base")].iloc[0]; vals=[r[c] for c,_ in comp]
    ax.barh(y+off,vals,height=hh-0.04,color=SC[s],label=s,edgecolor="white",linewidth=0.4)
    for yy,vv,(c,_) in zip(y,vals,comp):
        if c in("dlnM","dlnC","dlnE_pot"): ax.text(max(vv,0)+0.08,yy+off,f"{vv:+.2f}" if c!="dlnM" else f"{vv:+.3f}",va="center",ha="left",fontsize=5.5)
ax.axvline(0,color=INK,lw=0.6); ax.set_yticks(y); ax.set_yticklabels([n for _,n in comp]); ax.axhline(0.5,color=GRID,lw=0.6)
ax.set_xlabel("Growth 2024–2035 (log points)"); ax.set_xlim(-3.8,3.4); grid(ax,"x"); ax.legend(loc="lower left",handlelength=1,borderaxespad=0.2)
# c ---------------------------------------------------------------
ax=fig.add_subplot(gs[2]); tag(ax,"c",-0.45)
u=orth[(orth["mode"]=="unconstrained")&(orth.year==2035)].set_index(["agent2035","cascade"]).E_AI
bars=[("Agent share\n20% → 70%",u[(0.7,"off")]-u[(0.2,"off")],SC["S3"]),
      ("Measured cascades,\n70% share",u[(0.7,"measured")]-u[(0.7,"off")],"#7f5fb0"),
      ("Measured cascades,\n20% share",u[(0.2,"measured")]-u[(0.2,"off")],"#7f5fb0")]
yy=np.arange(len(bars))[::-1]
ax.barh(yy,[v for _,v,_ in bars],color=[c for *_,c in bars],height=0.6)
for y_,(_,v,_) in zip(yy,bars): ax.text(v+6,y_,f"+{v:.1f}" if v<10 else f"+{v:.0f}",va="center",fontsize=6)
ax.set_yticks(yy); ax.set_yticklabels([l for l,_,_ in bars],fontsize=6)
ax.set_xlim(0,290); ax.set_xlabel("Added 2035 AI electricity (TWh)"); grid(ax,"x")
ax.set_title("Same economy, S3 parameters",fontsize=6.2,loc="left",pad=3,color=MUTED)
# d ---------------------------------------------------------------
ax=fig.add_subplot(gs[3]); tag(ax,"d",-0.27)
col={1.0:"#9db8de",4.0:"#257de0",15.0:"#7f5fb0",50.0:"#f47230"}
for c,dd in k1.groupby("c_agent"):
    dd=dd.sort_values("n_agent"); ref=dd[dd.n_agent==0].E_AI_2035.iloc[0]
    ax.plot(dd.n_agent,(dd.E_AI_2035/ref-1)*100,color=col[c],lw=1.3,marker="o",ms=2,label=f"c$_{{agent}}$ = {c:g}")
ax.axhline(10,color=INK,lw=0.7,ls=(0,(3,2))); ax.text(0.595,6.5,"+10%",fontsize=5.8,ha="right")
ax.axvspan(0.0177,0.0326,color="#257de0",alpha=0.18,lw=0); ax.axvline(0.044,color=INK,lw=0.6,ls=":")
ax.annotate("measured",xy=(0.025,1),xytext=(0.15,44),fontsize=5.6,color="#1b5fae",arrowprops=dict(arrowstyle="-",lw=0.5,color="#1b5fae"))
ax.annotate("recall-corrected",xy=(0.044,2),xytext=(0.15,36),fontsize=5.6,color=INK,arrowprops=dict(arrowstyle="-",lw=0.5,color=INK))
ax.set_xlim(0,0.6); ax.set_ylim(0,70); ax.set_xticks([0,0.2,0.4,0.6])
ax.set_xlabel("n$_{agent}$ (S3, γ = 0.30)"); ax.set_ylabel("Added 2035 AI electricity vs n = 0 (%)"); grid(ax)
ax.legend(loc="upper left",fontsize=5.6,handlelength=1.5,borderaxespad=0.2)
save(fig,"Fig3")
for c,dd in k1.groupby("c_agent"):
    dd=dd.sort_values("n_agent"); ref=dd[dd.n_agent==0].E_AI_2035.iloc[0]; pct=(dd.E_AI_2035/ref-1)*100
    print(c, "n for +10%:", round(float(np.interp(10,pct,dd.n_agent)),3))
print({l:round(v,2) for l,v,_ in bars})
