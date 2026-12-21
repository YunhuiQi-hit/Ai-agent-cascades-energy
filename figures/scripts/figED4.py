from common import *
gp=pd.read_csv(M+"G_placeholder.csv")
q=gp[(gp["mode"]=="unconstrained")&(gp.tier=="base")].set_index(["n","scenario"])
fig=plt.figure(figsize=(120*MM,48*MM))
gs=fig.add_gridspec(1,3,wspace=0.5,left=0.12,right=0.98,bottom=0.2,top=0.82)
items=[("Effective branching\nratio, 2035","n_eff35","{:.3f}"),("AI electricity,\n2035 (TWh)","EAI35","{:,.0f}"),("Economy-wide change\nvs S0, 2035 (TWh)","dE35","{:+,.0f}")]
for i,(t,c,f) in enumerate(items):
    ax=fig.add_subplot(gs[i]); tag(ax,"abc"[i],-0.25 if i else -0.55,1.12)
    vals=[q.loc[("measured","S3"),c],q.loc[("placeholder","S3"),c]]
    ax.bar([0,1],vals,color=[SC["S3"],"#bdbdbd"],width=0.6)
    for x,v in zip([0,1],vals): ax.text(x,max(v,0)+max(vals)*0.03,f.format(v),ha="center",fontsize=5.8)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Measured","Placeholder"],fontsize=6); ax.set_title(t,fontsize=6.2,loc="left",pad=3)
    ax.set_ylim(0,max(vals)*1.2); grid(ax)
save(fig,"ExtendedDataFig2")
