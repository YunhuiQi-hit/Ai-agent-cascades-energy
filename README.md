# Agent cascades and AI electricity demand: code and derived data

Code and derived data for the article *Weak cross-task cascades among coding agents and their implications for AI electricity demand* (Yunhui Qi). This README matches manuscript version 11.

## Contents

| Folder | What it holds |
| --- | --- |
| `paths.py` | Repository-relative paths used by every script (`ROOT`, `DATA`, `LOCAL`, `FIGOUT`). |
| `micro/estimator/` | Branching-ratio estimators (`n_agent_pipeline.py`) and the WildChat version (`n_pipeline_wildchat.py`). The estimator uses the kernel-free ratio with Horvitz–Thompson weights, same-goal merging and an exponential Hawkes fit. |
| `micro/v7`, `micro/v8`, `micro/v9` | Cascade depth, repository fixed effects, Devin and quarter checks, repository heterogeneity and grouped amplification. |
| `micro/recall/` | Candidate-stage recall: frame construction, label checks and the recall-corrected estimate. |
| `model/` | The frozen macro model V4.3 and its supporting files (see below). |
| `macro/build_cache.py` | Builds the real-data model inputs once and caches them. |
| `macro/v5` … `macro/v11` | Scripts and outputs for every run reported in the paper. Each folder's `core.py` loads the frozen model from `model/` and checks its SHA-256. |
| `data/labels/` | Final labels for the 2,145 sampled AIDev pull-request pairs (`pairs_grok.csv`) and the author's adjudication file. |
| `data/recall/` | Recall-sample results by stratum. |
| `data/wildchat/` | WildChat pair labels and estimates (hashed identifiers only). |
| `data/I_t_test/` | Public token-volume panel with source URLs. |
| `data/derived/` | Aggregated micro outputs used by the figures, and `micro_results.json` (the model's n_agent interface). |
| `figures/scripts_v11/` | Scripts for every figure in version 11, plus the TikZ source of Fig. 1. |

The `model/` folder holds:
- `v43_model.py` (SHA-256 bcfe6f2552acc707e5189686671114bda65de20be6c0485d91f4d80bfb83bf75);
- 45 unit tests (`v43_tests.py`);
- the parameter builder and the parameter file, which gives a source for every value (`params_sources.py`);
- data loaders;
- `paper_v43/common.py`, the cache builder.

## Third-party data (not included)

Place these in `datasets/`, or point the environment variable `AICE_DATA` to another folder:

- **AIDev**, release v5: Hugging Face `hao-li/AIDev`.
- **WildChat-4.8M**: Hugging Face `allenai/WildChat-4.8M`.
- **EXIOBASE 3.11.2**: https://doi.org/10.5281/zenodo.23039074 (`IOT_2024_ixi.zip`).
- **Anthropic Economic Index**: Hugging Face `Anthropic/EconomicIndex`, releases 2025-02-10 and 2025-09-15 (O*NET 20.1 task statements).
- **BLS OEWS**, May 2024 industry-specific estimates (`oesm24in4.zip`).
- **IMF World Economic Outlook**, October 2026.

The micro scripts also read one AIDev-derived working file, which is not redistributed: `pilot_out/stratified/prs.csv`, with one row per agent PR in the 576 analysed repositories (repo, pr, created_at, closed_at, state, merged, agent). It is built from `pull_request.parquet` with the repository filters given in Methods. Put it under `AICE_LOCAL` (default `datasets/local`).

## Reproduction

Use Python 3.11+ with numpy, pandas, scipy, statsmodels, matplotlib and pyarrow. Run each script from its own folder (`cd macro/v10 && python bnd10.py`).

1. **Unit tests** (no data needed): `cd model && python v43_tests.py`. Expected output: 45 lines ending in `PASS`.
2. **Model inputs**: `python macro/build_cache.py`. This writes `model/paper_v43/_cache/raw_{main,EAI88,EAI89,EAI115}.pkl`, which every macro script reads.
3. **Formal stand-alone run** (optional): copy `data/derived/micro_results.json` into `datasets/`, then run `python model/run_all.py datasets`. It prints the calibration and the structural checks: budget respected and accounting identity error below 1e−10. Without that file, `run_all.py` stops on purpose, because the formal run must not use placeholder ratios. The paper's analysis scripts do not need it; they set n_agent through `core.N_FINAL`. The JSON fields are `n_agent_point`, `n_agent_low`, `n_agent_high`, `beta`, `status` and `source`. They come from `micro/estimator/n_agent_pipeline.py` applied to `data/labels/`.
4. **Analyses**: run the scripts listed below. Each writes its CSV or JSON next to itself. The figure scripts then read those outputs and write to `figures/out/`.

The scripts use in-memory patched copies of the model run (`patched.py`); no frozen file is changed. When running two Latin-hypercube scripts at once, set `OMP_NUM_THREADS=2`.

## Where each result comes from (version 11)

| Paper item | Script(s) | Output(s) | Figure script |
| --- | --- | --- | --- |
| n_agent, CIs, sensitivities (Fig. 2a–c) | `micro/estimator/n_agent_pipeline.py`, `micro/v7`, `micro/v8` | JSON from the estimator; `data/derived/micro_v5.json` | `fig2.py` |
| Heterogeneity, within-task rounds (Fig. 2d,e) | `micro/v9/het9.py` | `data/derived/heterogeneity_30d.csv`, `results_v2.json` | `fig2.py` |
| Recall correction, R3-L | `micro/recall/` | `data/recall/` | – |
| Scenarios, decomposition, agent channels (Fig. 3) | `macro/v5/i_series.py`, `d_lambda_orth.py`; `macro/v7/k_extra.py` | `I_series.csv`, `I_decomposition.csv`, `D_orthogonal.csv`, `K1_map.csv` | `fig3.py` |
| IEA comparison (Fig. 4) | `macro/v5/a_unconstrained.py`, `b_gamma.py`; `macro/v9/k9_iea.py`; `macro/v10/lhs10.py` | `A_*.csv`, `K9_iea_rules.csv`, `E_lhs_v10.csv` | `fig4.py` |
| Power-excluded energy account (Fig. 5, ED Table 4) | `macro/v9/k9.py`, `k9_series.py` | `K9_series.csv`, `K9_kstar_grid_deliv.csv` | `fig5.py` |
| Joint sensitivity (Fig. 6) | `macro/v10/lhs10.py`, `lhs10_B.py`, `lhs10_C.py`, `k10_indices.py`, `k10_wide.py` | `E_lhs*_v10.csv`, `K10_index_robustness.csv`, `K10_wide_n.json` | `fig6.py` |
| Placeholder stress test (ED Fig. 2) | `macro/v5/g_placeholder.py`; `macro/v11/m11.py` | `G_placeholder.csv`, `G11_placeholder_pex.json`, `J11_n_tiers_pex.csv` | `figED4.py` |
| Pass-through (ED Fig. 3) | `macro/v10/ext10.py` | `C10_lambda_deliv.csv` | `figED2.py` |
| Break-even map, non-linearity, sectors (ED Fig. 4) | `macro/v10/ext10.py`; `macro/v7/k_extra.py` | `K10_map_deliv.csv`, `K10_nonlinear_deliv.csv`, `K3_sector_*.csv` | `figED3.py` |
| Branching-ratio tiers (ED Table 3) | `macro/v6/j_n_tiers.py`; `macro/v11/m11.py` | `J_n_tiers.csv`, `J11_n_tiers_pex.csv` | – |
| Materiality thresholds, mode-resolved cascades, demand peak | `macro/v10/modes10.py` | `M10_mode_thresholds.csv`, `M10_peak.csv` | `fig3.py` (panel d) |
| Base-year normalisation check, firm-hours mapping (ED Table 6) | `macro/v11/m11.py` | `M11_threshold_source.csv`, `H11_firm_hours.csv` | – |
| Wider energy-supply exclusion | `macro/v10/bnd10.py` | `B10_boundary_sets.csv` | – |
| Expenditure closures | `macro/v9/k9.py` | printed tables | – |

Some figure script names differ from the figure numbers because Extended Data figures were renumbered: `figED2.py` draws ED Fig. 3, `figED3.py` draws ED Fig. 4, and `figED4.py` draws ED Fig. 2. ED Fig. 1 (Hawkes timing) comes from the estimator's Hawkes fit and is unchanged since version 5.

A smoke test of this repository, with the cached inputs in place, reproduced `macro/v10/B10_boundary_sets.csv` exactly and ran every figure script in `figures/scripts_v11/`.

## Licence

Code: MIT. Derived data: CC BY 4.0. Third-party data remain under their own licences.

## Citation

See `CITATION.cff`. Zenodo archive (concept DOI, resolves to the latest release): https://doi.org/10.5281/zenodo.25479372. The paper uses release v1.1.0.
