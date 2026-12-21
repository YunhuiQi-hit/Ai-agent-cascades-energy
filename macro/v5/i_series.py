"""I. Annual series for v5 figures: unconstrained (main) and IEA-budget (stress) for bases 103/88; growth decomposition."""
import numpy as np, pandas as pd, core as C
def setting(tag, n=C.N_FINAL):
    return C.B.prepare_intensity(C.raw_base(tag, n_agent=n))
rows=[]; dec=[]
for bk,tag in (("103","main"),("88","EAI88")):
    base=setting(tag)
    for mode,sc in (("unconstrained",C.UNC),("IEA_budget",1.0)):
        R=C.grid(base,budget_scale=sc)
        for (s,t),(p,o,kw) in R.items():
            for y in C.YEARS:
                k=C.K[y]
                rows.append(dict(base=bk,mode=mode,scenario=s,tier=t,year=y,E_AI=o["E_AI"][k],E_pot=o["E_pot"][k]+p.E_train[k],
                    budget=p.E_budget[k]/sc,psi=o["psi"][k],n_eff=o["n"][k],dE_soc=C.dE(R,s,t,y),dE_AI=C.dE(R,s,t,y,"E_AI"),
                    dE_nonAI=C.dE(R,s,t,y,"E_nonAI"),dE_P=C.dE(R,s,t,y,"E_P")))
            if mode=="unconstrained":
                g=C.growth_decomposition(o,p); i0,i1=C.K[2024],C.K[2035]
                d={k:float(np.nansum(v[i0:i1])) for k,v in g.items()}
                dec.append(dict(base=bk,scenario=s,tier=t,**d))
pd.DataFrame(rows).to_csv("I_series.csv",index=False); pd.DataFrame(dec).to_csv("I_decomposition.csv",index=False)
df=pd.DataFrame(rows); u=df[(df["mode"]=="unconstrained")&(df.base=="103")&(df.tier=="base")&(df.year==2035)]
print(u[["scenario","E_AI","dE_soc","dE_AI","dE_nonAI","dE_P","n_eff"]].round(2).to_string())
print(pd.DataFrame(dec).query("base=='103' and tier=='base'").round(3).to_string())
