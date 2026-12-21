"""核对三家标注输出与材料文件是否对得上。

用法：python -X utf8 check_labels.py recall_pairs_001.md labels_codex_001.csv [labels_claude_001.csv ...]
"""
import csv
import re
import sys
from collections import Counter

LABELS = {"A引发B", "同目标", "不是", "无法判断"}
TIMINGS = {"A关闭前", "A关闭后", "不明"}
COLS = ["id", "label", "discovery_timing", "evidence_quote", "reason", "confidence"]
NO_QUOTE = "（材料中无提到A的文字）"


def material_ids(path):
    ids = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if line.lstrip().startswith("#"):
                m = re.search(r"\bZ\d{4}\b", line)
                if m and m.group(0) not in ids:
                    ids.append(m.group(0))
    return ids


def norm(s):
    return re.sub(r"\s+", "", s).lower()


def check(mat_ids, mat_text, path):
    errs, warns = [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        cols = list(rows[0].keys()) if rows else []
    if cols != COLS:
        errs.append(f"列名不符：{cols}")
    ids = [r.get("id", "").strip() for r in rows]
    if len(rows) != len(mat_ids):
        errs.append(f"行数 {len(rows)} ≠ 材料对数 {len(mat_ids)}")
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        errs.append(f"重复编号：{dup}")
    missing = [i for i in mat_ids if i not in ids]
    extra = [i for i in ids if i not in mat_ids]
    if missing:
        errs.append(f"缺少：{missing}")
    if extra:
        errs.append(f"材料中不存在：{extra}")
    if not missing and not extra and not dup and ids != mat_ids:
        errs.append("顺序与材料不一致")
    labels = {}
    for r in rows:
        i, lab, t = r.get("id", ""), (r.get("label") or "").strip(), (r.get("discovery_timing") or "").strip()
        labels[i] = lab
        if lab not in LABELS:
            errs.append(f"{i} 标签非法：{lab!r}")
        elif lab == "不是" and t:
            errs.append(f"{i} 标“不是”但发现时间非空：{t}")
        elif lab != "不是" and t not in TIMINGS:
            errs.append(f"{i} 发现时间非法：{t!r}")
        if (r.get("confidence") or "").strip() not in {"高", "中", "低"}:
            errs.append(f"{i} 置信度非法：{r.get('confidence')!r}")
        q = (r.get("evidence_quote") or "").strip()
        if not q:
            errs.append(f"{i} 引文为空")
        elif q != NO_QUOTE and norm(q).strip("….\"'“”") not in mat_text:
            warns.append(f"{i} 引文在材料中找不到原文：{q}")
        if not (r.get("reason") or "").strip():
            errs.append(f"{i} 理由为空")
    return errs, warns, labels


def main():
    mat, outs = sys.argv[1], sys.argv[2:]
    mat_ids = material_ids(mat)
    with open(mat, encoding="utf-8-sig") as f:
        mat_text = norm(f.read())
    print(f"材料 {mat}：{len(mat_ids)} 对，{mat_ids[0] if mat_ids else '-'} … {mat_ids[-1] if mat_ids else '-'}")
    all_labels = {}
    for p in outs:
        errs, warns, labels = check(mat_ids, mat_text, p)
        all_labels[p] = labels
        print(f"\n== {p}：{'PASS' if not errs else 'FAIL'}；分布 {dict(Counter(labels.values()))}")
        for e in errs:
            print("  错误", e)
        for w in warns:
            print("  提示", w)
    if len(outs) > 1:
        diff = [i for i in mat_ids if len({all_labels[p].get(i) for p in outs}) > 1]
        print(f"\n不一致 {len(diff)} 对：{' '.join(diff)}")


if __name__ == "__main__":
    main()
