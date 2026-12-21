import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "CITATION.cff").exists())))
from paths import ROOT, LOCAL, FIGOUT, d  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, json
plt.rcParams.update({
 "font.family":"Liberation Sans","font.size":7,"axes.titlesize":7,"axes.labelsize":7,
 "xtick.labelsize":6.5,"ytick.labelsize":6.5,"legend.fontsize":6.5,"axes.linewidth":0.6,
 "xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":2.5,"ytick.major.size":2.5,
 "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"lines.linewidth":1.5,
 "pdf.fonttype":42,"svg.fonttype":"none","axes.edgecolor":"#333333","xtick.color":"#333333","ytick.color":"#333333",
 "axes.labelcolor":"#222222","text.color":"#222222"})
SC={"S0":"#8a8a8a","S1":"#257de0","S2":"#f47230","S3":"#00b894","S4":"#f2a600"}
NAME={"S0":"S0 reference","S1":"S1 efficient substitution","S2":"S2 demand-induced","S3":"S3 agentic expansion","S4":"S4 compound"}
INK="#222222"; MUTED="#6b6b6b"; GRID="#e6e6e6"
M=d("macro","v5"); MI=d("data","derived")
OUT=str(FIGOUT)+"/"; M6=d("macro","v6"); M7=d("macro","v7"); MI7=d("micro","v7"); M10=d("macro","v10"); M11=d("macro","v11")
MM=1/25.4
def tag(ax,s,x=-0.18,y=1.04):
    ax.text(x,y,s,transform=ax.transAxes,fontsize=8,fontweight="bold",va="bottom",ha="left")
def grid(ax,axis="y"):
    ax.grid(axis=axis,color=GRID,lw=0.5); ax.set_axisbelow(True)
def save(fig,name):
    FIGOUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT+name+".pdf"); fig.savefig(OUT+name+".png",dpi=300)
IEA30=465.0
def S(base="103",mode="unconstrained"):
    d=pd.read_csv(M+"I_series.csv",dtype={"base":str}); return d[(d.base==base)&(d["mode"]==mode)]
