from common import *
k1=pd.read_csv(M10+"K10_map_deliv.csv"); k2=pd.read_csv(M10+"K10_nonlinear_deliv.csv"); k3=pd.read_csv(M7+"K3_sector_saving.csv"); k3g=pd.read_csv(M7+"K3_sector_kstar.csv")
fig=plt.figure(figsize=(180*MM,64*MM))
gs=fig.add_gridspec(1,3,width_ratios=[1.0,0.8,1.0],wspace=0.55,left=0.075,right=0.985,bottom=0.17,top=0.88)
# a: kappa* map
ax=fig.add_subplot(gs[0]); tag(ax,"a",-0.3)
pv=k1.pivot(index="n_agent",columns="c_agent",values="kstar_2035")
im=ax.imshow(pv.values,origin="lower",aspect="auto",cmap="Blues",vmin=0.02,vmax=0.3)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v=pv.values[i,j]; ax.text(j,i,f"{v:.3f}",ha="center",va="center",fontsize=5.3,color="white" if v>0.17 else INK)
ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels([f"{c:g}" for c in pv.columns]); ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels([f"{n:g}" for n in pv.index])
ax.set_xlabel("Cost of an agentic task, c$_{agent}$"); ax.set_ylabel("n$_{agent}$ (same in all scenarios)")
ax.set_title("Break-even κ*, S3 2035, delivered boundary",fontsize=6.3,loc="left",pad=3)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
# b: non-linear response
ax=fig.add_subplot(gs[1]); tag(ax,"b",-0.33)
for y,mk in ((2030,"o"),(2035,"s")):
    for s in ("S1","S3"):
        d=k2[(k2.year==y)&(k2.scenario==s)].sort_values("theta")
        ax.plot(d.theta,d.kstar,marker=mk,ms=3,color=SC[s],lw=1.1,ls="-" if y==2035 else (0,(2,1.2)),label=f"{s} {y}")
ax.set_xscale("log",base=2); ax.set_xticks([0.5,1,2]); ax.set_xticklabels(["0.5\nconcave","1\nlinear","2\nconvex"])
ax.set_xlabel("Shape of saving with adoption, θ"); ax.set_ylabel("Break-even κ*"); grid(ax); ax.legend(fontsize=5.6,loc="upper left")
# c: where savings accrue
ax=fig.add_subplot(gs[2]); tag(ax,"c",-0.42)
d=k3[(k3.scenario=="S3")&(k3.year==2035)].sort_values("share")
d=d[d.sector!="ELECTRICITY"].copy(); d["share"]=d.share/d.share.sum(); d=d[d.share>0.005]
ax.barh(range(len(d)),d.share*100,color="#257de0",height=0.7)
ax.set_yticks(range(len(d))); ax.set_yticklabels([x.replace("_"," ").title().replace("Ict","ICT").replace("Fin Realest Bus","Finance, real estate, business").replace("Public Edu Health","Public, education, health") for x in d.sector],fontsize=5.4)
ax.set_xlabel("Share of energy saved per unit κ (%)"); grid(ax,"x")
ax.set_title("Delivered boundary (power sector excluded)",fontsize=6.0,loc="left",pad=3)
g=k3g[(k3g.scenario=="S3")&(k3g.year==2035)].set_index("group").S_group; A=0.0544*g["all except electricity"]
ax.text(0.98,0.02,f"κ* (S3, 2035) if saving occurs in:\nall sectors {A/g['all except electricity']:.3f}\nmanufacturing only {A/g['manufacturing']:.3f}\nservices only {A/g['services']:.3f}",transform=ax.transAxes,ha="right",va="bottom",fontsize=5.4,color=INK)
save(fig,"ExtendedDataFig4")
