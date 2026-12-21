"""三家标注合并 → 作者裁决表（召回率扩样）。2026-12-16。
用法（在 pilot_out/recall/ 下）：py -X utf8 merge_recall_labels.py
读 recall_pairs.csv、labels/labels_<claude|codex|grok>_*.csv。
规则：三家都标“不是”→ 直接定为不是；其余（任何一家标了 A引发B / 同目标 / 无法判断）→ 全部进作者裁决表。
诱饵对（source_id 为 S 编号）同样输出三家标签，用于质量检查（答案在云端，不在本机）。
输出：recall_labels_merged.csv（每对三家标签 + 是否需裁决）、作者裁决表_召回率.csv（待填 final 列）。"""
import glob, pandas as pd
r = pd.read_csv("recall_pairs.csv")
labs = {}
for m in ["claude", "codex", "grok"]:
    fs = sorted(glob.glob(f"labels/labels_{m}_*.csv"))
    if not fs: raise SystemExit(f"缺 {m} 的标签文件")
    d = pd.concat([pd.read_csv(f, dtype=str) for f in fs])
    labs[m] = d.drop_duplicates("id", keep="last").set_index("id")
out = r[["pair_id", "source_id", "repo", "A", "B", "A_url", "B_url", "A_closed_at", "B_created_at", "batch"]].copy()
for m, d in labs.items():
    out[f"label_{m}"] = out.pair_id.map(d["label"])
    out[f"reason_{m}"] = out.pair_id.map(d["reason"])
    out[f"quote_{m}"] = out.pair_id.map(d["evidence_quote"])
miss = out[[f"label_{m}" for m in labs]].isna().any(axis=1)
if miss.any(): raise SystemExit(f"{miss.sum()} 对缺标签，例如 {out.pair_id[miss].head().tolist()}")
allN = (out[[f"label_{m}" for m in labs]] == "不是").all(axis=1)
out["need_adjudication"] = (~allN).astype(int)
out["final"] = out.where(allN)["label_claude"]
out.to_csv("recall_labels_merged.csv", index=False, encoding="utf-8-sig")
adj = out[out.need_adjudication == 1].copy()
# 裁决表隐去模型名：每行把三家的标签/理由/引文按随机顺序放进 意见1–3（种子 20261218），对应关系另存
import numpy as np
rng = np.random.default_rng(20261218); ms = list(labs); rows = []; keymap = []
for _, x in adj.iterrows():
    order = rng.permutation(3); row = {c: x[c] for c in ["pair_id", "repo", "A", "B", "A_url", "B_url", "A_closed_at", "B_created_at", "batch"]}
    for j, k in enumerate(order, 1):
        m = ms[k]; row[f"意见{j}_标签"] = x[f"label_{m}"]; row[f"意见{j}_理由"] = x[f"reason_{m}"]; row[f"意见{j}_引文"] = x[f"quote_{m}"]
        keymap.append(dict(pair_id=x.pair_id, slot=j, model=m))
    row["final"] = ""; row["discovery_timing"] = ""; row["note"] = ""; rows.append(row)
pd.DataFrame(rows).to_csv("作者裁决表_召回率.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(keymap).to_csv("裁决表_意见对应模型_裁完再看.csv", index=False, encoding="utf-8-sig")
print("总对数", len(out), "三家都标不是", int(allN.sum()), "待作者裁决", len(adj))
print(out.loc[~allN, [f"label_{m}" for m in labs]].value_counts().head(20))
