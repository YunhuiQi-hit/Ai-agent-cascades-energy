from common import *
c=pd.read_csv(M10+"C10_lambda_deliv.csv")
fig=plt.figure(figsize=(150*MM,58*MM))
for i,yr in enumerate([2030,2035]):
    ax=fig.add_axes([0.085+i*0.39,0.17,0.31,0.72]); tag(ax,"ab"[i],-0.25)
    for s in ["S1","S2","S3","S4"]:
        for mode,ls in [("unconstrained","-"),("IEA_budget",(0,(2,1.2)))]:
            d=c[(c.scenario==s)&(c.year==yr)&(c["mode"]==mode)].sort_values("lam")
            ax.plot(d.lam,d.dE_deliv,color=SC[s],ls=ls,lw=1.3,marker="o" if mode=="unconstrained" else None,ms=2.5)
    ax.axhline(0,color=INK,lw=0.6); ax.set_xlabel("Price pass-through, λ"); ax.set_xticks([0,0.25,0.5,0.75,1])
    if i==0: ax.set_ylabel("Power-excluded energy change vs S0 (TWh)")
    ax.set_title(str(yr),fontsize=6.5,loc="left",pad=3); grid(ax)
ax.legend([plt.Line2D([],[],color=SC[s]) for s in ["S1","S2","S3","S4"]]+[plt.Line2D([],[],color="#555"),plt.Line2D([],[],color="#555",ls=(0,(2,1.2)))],["S1","S2","S3","S4","Unconstrained","IEA cap (stress test)"],loc="upper left",bbox_to_anchor=(1.03,1.0),fontsize=5.6)
save(fig,"ExtendedDataFig3")
