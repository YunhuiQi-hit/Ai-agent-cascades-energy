from common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig=plt.figure(figsize=(180*MM,82*MM))
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,180); ax.set_ylim(0,82); ax.axis("off")
def box(x,y,w,h,txt,fc="#ffffff",ec="#333333",fs=6.4,bold=False,tc=INK,lw=0.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.6",fc=fc,ec=ec,lw=lw))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",color=tc,linespacing=1.25)
def arr(p,q,c="#333333",ls="-",rad=0,lw=0.9,txt=None,tp=None,fs=5.8):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=7,color=c,lw=lw,ls=ls,connectionstyle=f"arc3,rad={rad}",shrinkA=0,shrinkB=0))
    if txt: ax.text(*tp,txt,fontsize=fs,color=c,ha="center",va="center")
ax.text(3,78,"a",fontsize=8,fontweight="bold"); ax.text(8,78,"Task process and comparison with the IEA",fontsize=7,fontweight="bold")
ax.text(95,78,"b",fontsize=8,fontweight="bold"); ax.text(100,78,"Economy-wide response (MRIO, EXIOBASE 3.11.2)",fontsize=7,fontweight="bold")
# panel a
box(4,50,22,16,"Exogenous demand\nadoption × usage\nintensity I$_t$",fc="#f4f4f4")
cols=["#257de0","#00b894","#f47230"]
for i,(m,c,nv) in enumerate([("Assistive",cols[0],"n$_{assist}$"),("Automated",cols[1],"n$_{auto}$"),("Agentic",cols[2],"n$_{agent}$ = 0.025")]):
    yy=64-i*9
    box(34,yy-3.5,20,7,m+" tasks",ec=c,lw=1.1)
    arr((26,58),(34,yy),c="#555555")
box(62,47,24,22,"Execution\nenergy per task\nc$_m$·e$^{-γt}$ × PUE",fc="#f4f4f4")
for i in range(3): arr((54,64-i*9),(62,58),c="#555555")
# budget
box(62,24,24,13,"IEA projection\ncompared with demand;\ncap only in stress test",fc="#fff4d6",ec="#c48a00",lw=0.8,fs=5.8)
arr((74,37),(74,47),c="#c48a00",ls=(0,(3,2)),txt="stress test",tp=(81,42))
# feedback loop
arr((62,52),(44,40),c=cols[2],rad=-0.35,ls=(0,(3,2)))
ax.text(43,35.5,"Descendant tasks\nbranching ratio n = Σ s$_m$n$_m$\ncascade 1/(1 − n) ≈ 1.03 (S3, 2035)",fontsize=5.8,color="#9a4317",ha="center",va="center")
arr((44,38),(44,44),c=cols[2],ls=(0,(3,2)))
ax.text(4,15,"Measured:\nn$_{agent}$ 0.025 (AIDev, 80,358 PRs)\nn$_{assist}$ 0, n$_{auto}$ 0.007 (WildChat)\nn$_{within}$ 0.13–0.16, counted in task cost",fontsize=5.6,color=MUTED,va="center")
box(58,6,30,11,"AI electricity\nE$_{AI}$ = inference + training",fc="#e8f1fc",ec="#257de0",lw=1.1)
arr((86,58),(91,58),c="#555555"); ax.plot([91,91],[58,14],color="#555555",lw=0.9); arr((91,14),(88,14),c="#555555")
# panel b
box(100,52,30,14,"AI adoption by sector\nand region (20 sectors,\n10 regions)",fc="#f4f4f4")
box(140,60,36,10,"Efficiency saving κ\nless energy per unit output",ec="#257de0",lw=1.1)
box(140,45,36,12,"Price rebound η·λ·s$_φ$\npassed-through labour-cost\nsaving lowers prices",ec="#f47230",lw=1.1)
box(140,31,36,10,"Physical spillovers (S4)\ndescendant tasks buy goods, ρ$_P$",ec="#00b894",lw=1.1)
for yy in [65,51,36]: arr((130,59),(140,yy),c="#555555")
box(124,6,46,15,"Economy-wide energy change\nΔE$_{soc}$ = ΔE$_{AI}$ + ΔE$_{non-AI}$ + ΔE$_P$\nadds energy if κ < κ*$_{AI}$ + a·η·λ·s$_φ$",fc="#e8f1fc",ec="#257de0",lw=1.1)
for yy in [65,51,36]: ax.plot([176,179],[yy,yy],color="#555555",lw=0.9)
ax.plot([179,179],[65,13.5],color="#555555",lw=0.9); arr((179,13.5),(170,13.5),c="#555555")
arr((88,9),(124,9),c="#555555")
arr((100,59),(86,62),c="#555555",ls=(0,(3,2)),rad=0.2)
ax.text(93,66.5,"adoption\ndrives demand",fontsize=5.6,color=MUTED,ha="center")
ax.text(110,32,"prices p, spillover\ndemand Y$^P$ and\nHawkes residual h\ncarry to next year",fontsize=5.6,color=MUTED,ha="center",va="center")
save(fig,"Fig1")
