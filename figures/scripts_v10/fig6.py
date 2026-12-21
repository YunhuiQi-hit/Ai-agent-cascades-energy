from common import *
R=pd.read_csv(M10+"K10_index_robustness.csv"); L=pd.read_csv(M10+"E_lhs_v10.csv"); L=L[L.ok==True]
IBC=json.load(open(M10+"K10_wide_n.json"))
name={"kappa":"Efficiency saving κ","s_phi":"Labour-cost saving s$_φ$","lam":"Pass-through λ","eta":"Price elasticity η","gamma":"Hardware efficiency γ",
"I_sat":"Intensity saturation I$_{sat}$","c_agent":"Agentic task cost c$_{agent}$","n_agent":"n$_{agent}$ (cross-task cascades)","n_assist":"n$_{assist}$","n_auto":"n$_{auto}$",
"agent2035":"Agent share 2035","omega2035":"Training share ω$_{2035}$","E2024":"2024 AI electricity"}
bt=R[R.bins=="boot20"].set_index(["outcome","param"])
fig=plt.figure(figsize=(180*MM,70*MM))
ax=fig.add_axes([0.175,0.15,0.215,0.75]); tag(ax,"a",-0.72)
order=bt.loc["dE2035"].drop("dummy").S1.sort_values().index; y=np.arange(len(order)); h=0.36
for out,off,c,lab in (("dE2035",h/2,"#257de0","2035 change (power excl.)"),("EAI2030",-h/2,"#f47230","2030 AI electricity")):
    v=bt.loc[out].loc[order]
    ax.barh(y+off,v.S1,height=h,color=c,label=lab)
    ax.errorbar(v.S1,y+off,xerr=[v.S1-v.lo,v.hi-v.S1],fmt="none",ecolor=INK,elinewidth=0.5,capsize=0)
nf=max(bt.loc[("dE2035","dummy"),"hi"],bt.loc[("EAI2030","dummy"),"hi"])
ax.axvspan(0,nf,color="#bdbdbd",alpha=0.45,lw=0)
iy=list(order).index("n_agent")
ax.plot([IBC["B"],IBC["C"]],[iy+h/2]*2,"k^",ms=2.5,lw=0)
ax.set_yticks(y); ax.set_yticklabels([name[k] for k in order],fontsize=6)
ax.get_yticklabels()[iy].set_fontweight("bold")
ax.set_xlabel("First-order index (95% bootstrap CI)"); grid(ax,"x"); ax.set_xlim(0,0.37)
from matplotlib.patches import Patch
hd,lb=ax.get_legend_handles_labels()
hd+= [Patch(color="#bdbdbd",alpha=0.45),plt.Line2D([],[],marker="^",color="k",ls="",ms=3)]
lb+= ["Dummy (noise floor)","n$_{agent}$ 0.035–0.10, 0.10–0.43"]
ax.legend(hd,lb,loc="center right",bbox_to_anchor=(1.0,0.50),fontsize=5.0,borderaxespad=0.2,handlelength=1.0,handletextpad=0.4)
ax=fig.add_axes([0.475,0.15,0.215,0.75]); tag(ax,"b",-0.28)
pos=L.dE_deliv_2035>0
ax.scatter(L.kappa[pos],L.dE_deliv_2035[pos],s=2,color="#f47230",alpha=0.35,lw=0,label="ΔE > 0",rasterized=True)
ax.scatter(L.kappa[~pos],L.dE_deliv_2035[~pos],s=2,color="#257de0",alpha=0.35,lw=0,label="ΔE < 0",rasterized=True)
ax.axhline(0,color=INK,lw=0.6); ax.set_xlabel("Efficiency saving, κ"); ax.set_ylabel("Change vs S0, 2035, power excluded (TWh)"); grid(ax)
ax.set_ylim(-1200,4500)
ax.text(0.98,0.97,f"ΔE > 0 in {int(pos.mean()*100+0.5)}% of draws",transform=ax.transAxes,ha="right",va="top",fontsize=5.8,color=MUTED)
ax.legend(loc="lower left",markerscale=3,fontsize=5.8)
ax=fig.add_axes([0.785,0.15,0.2,0.75]); tag(ax,"c",-0.33)
ks=L.dEAI_2035/16541.6+0.455*L.eta*L.lam*L.s_phi
ax.scatter(ks[pos],L.kappa[pos],s=2,color="#f47230",alpha=0.35,lw=0,rasterized=True); ax.scatter(ks[~pos],L.kappa[~pos],s=2,color="#257de0",alpha=0.35,lw=0,rasterized=True)
ax.plot([0,0.2],[0,0.2],color=INK,lw=0.8)
ax.set_xlim(0,0.2); ax.set_ylim(0,0.062); ax.set_xticks([0,0.05,0.10,0.15,0.20])
ax.set_xlabel("Break-even κ*, reduced form"); ax.set_ylabel("Efficiency saving, κ"); grid(ax,"both")
ax.text(0.004,0.0605,"AI saves energy",fontsize=5.8,color="#1b5fae",va="top",bbox=dict(fc="white",ec="none",pad=0.5))
ax.text(0.195,0.002,"AI adds energy",fontsize=5.8,color="#b5501f",ha="right",bbox=dict(fc="white",ec="none",pad=0.5))
save(fig,"Fig6")
