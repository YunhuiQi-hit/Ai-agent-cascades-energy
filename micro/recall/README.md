# 候选生成阶段召回率（无文本证据对照扩样）

见上级目录 `补强n代理_结果与操作说明_2026-12-16.md` 第 3 节。
- `build_noevidence_frame.py`：建抽样框、语义分层、抽样（种子 20261216），输出 frame_counts.csv、new_controls.csv。需在本机带 pull_request.parquet 运行；`--no-text` 只按 rank 分档。
- `decoys.csv`：50 对已标注的有证据对，作为诱饵混入（标签在 `不要给标注者/decoys_key.csv`，不得给 Codex 或标注者）。
- `给Codex的提示词_导出无证据对照材料.md`：本机导出 + 自检 + 标注步骤。
- `estimate_recall.py`：召回率、漏检后代、校正后 n；主方案层预先登记，另报“无法判断算 1”和“含 R3|L”两个敏感性。已用现有 150 对对照测通（召回率 0.79，n 0.033）。
