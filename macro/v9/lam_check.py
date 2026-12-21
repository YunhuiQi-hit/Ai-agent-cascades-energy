import core as C, k9
k9.NSP["YF"]=k9.YF_A
def dl(s,**ov):
    o={}
    for sc in ("S0",s):
        p,kw=C.B.make_params(k9.base,sc,"base",budget_scale=C.UNC,**ov); o[sc]=k9.run_x(p,**kw)
    k=C.K[2035]; el=(o[s]["Evec"][k]-o["S0"]["Evec"][k]).reshape(k9.NR,k9.NS)[:,k9.ELEC].sum()
    return o[s]["E_soc"][k]-o["S0"]["E_soc"][k]-el
print("S3 lambda0.5 deliv", dl("S3",s_phi=0.035))
