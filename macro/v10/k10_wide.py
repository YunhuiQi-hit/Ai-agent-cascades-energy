"""v10: indices and shares for the wider n_agent designs (0.035-0.10, 0.10-0.43) on the power-excluded boundary."""
import json, numpy as np, pandas as pd
from k10_indices import eta2, P
out = {}
for t in ("B", "C"):
    df = pd.read_csv(f"E_lhs{t}_v10.csv"); df = df[df.ok == True].reset_index(drop=True)
    idx = {k: eta2(df[k], df["dE_deliv_2035"], 20) for k in P}
    out[t] = idx["n_agent"]; out[t + "_idx"] = idx
    out[t + "_pos"] = float((df.dE_deliv_2035 > 0).mean())
    out[t + "_ex103"] = float((df[df.E2024 > 95].EAI_2030 > 465).mean()); out[t + "_ex88"] = float((df[df.E2024 < 95].EAI_2030 > 465).mean())
json.dump(out, open("K10_wide_n.json", "w"), indent=1)
for t in ("B", "C"):
    print(t, {k: round(v, 3) for k, v in sorted(out[t + "_idx"].items(), key=lambda x: -x[1])}, "pos %.3f ex103 %.3f ex88 %.3f" % (out[t+"_pos"], out[t+"_ex103"], out[t+"_ex88"]))
