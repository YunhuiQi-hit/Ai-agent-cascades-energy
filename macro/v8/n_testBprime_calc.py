"""Test B' (post hoc): 2026 token growth = model E_ext growth 2025->2026 x exp(L), L = gamma + multi-year software/algorithmic trend.
E_ext growth from n_testBprime.py (S1, unconstrained): low 1.3974, base 1.4944, high 1.5101."""
import numpy as np, pandas as pd
E={"low":1.3974,"base":1.4944,"high":1.5101}; g=0.30
trend={"software only, ML.ENERGY 2024-25 (0.42/yr)":0.42,
       "algorithmic, Ho et al. 2024, halving 14 months":np.log(2)*12/14,
       "algorithmic, Ho et al. 2024, halving 8 months (central)":np.log(2)*12/8,
       "algorithmic, Ho et al. 2024, halving 5 months":np.log(2)*12/5}
rows=[dict(trend=k,L=g+v,energy_per_token_fall=np.exp(g+v),**{f"pred_{t}":E[t]*np.exp(g+v) for t in E}) for k,v in trend.items()]
rows.append(dict(trend="test B rule (2025 jump extrapolated)",L=np.nan,energy_per_token_fall=np.nan,pred_low=np.nan,pred_base=48.0,pred_high=np.nan))
D=pd.DataFrame(rows); D.to_csv("N_testBprime.csv",index=False); print(D.round(2).to_string())
obs={"Google all products 2025-05->2026-05":6.7,"Google API tokens/min 2025-10->2026-10":32/7,"Doubao daily 2025-05->2026-06 (annualised)":(1.8e14/1.64e13)**(12/13),"OpenAI API tokens/min 2025-10->2026-03 (annualised)":2.5**(12/5)}
print({k:round(v,1) for k,v in obs.items()})
