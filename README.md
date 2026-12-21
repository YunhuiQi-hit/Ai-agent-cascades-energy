# Agent cascades and AI electricity demand: code and derived data

Code and derived data for the article *Weak cross-task cascades among coding agents and their implications for AI electricity demand* (Qiyunhui).

## Contents

| Folder | What it holds |
| --- | --- |
| `micro/estimator/` | Branching-ratio estimators: kernel-free ratio with Horvitz–Thompson weights, same-goal merging, exponential Hawkes fit (`n_agent_pipeline.py`); WildChat version (`n_pipeline_wildchat.py`) |
| `micro/v7`, `micro/v8`, `micro/v9` | Cascade depth, repository fixed effects, Devin and quarter checks, repository heterogeneity and grouped amplification (`het9.py`) |
| `micro/recall/` | Candidate-stage recall: frame construction, label checks and recall-corrected estimate |
| `model/` | Macro model V4.3 (`v43_model.py`), parameter builder and the parameter file with a source for every value (`params_sources.py`), data loaders for EXIOBASE, GDP and task exposure |
| `macro/v5` … `macro/v9` | Scripts and outputs for every run reported in the paper (unconstrained demand, γ sweeps, break-even κ*, Latin hypercube, branching-ratio tiers, agent channels, delivered-energy boundary, expenditure closures, IEA calibration rules) |
| `data/labels/` | Final labels for the 2,145 sampled AIDev pull-request pairs from the three model annotators (`pairs_grok.csv`) and the author's adjudication file |
| `data/recall/` | Recall-sample results and new links by stratum |
| `data/wildchat/` | WildChat pair labels and estimates (hashed user and conversation identifiers only) |
| `data/I_t_test/` | Public token-volume panel used for the usage-intensity checks (`panel_used.csv`, with source URLs) |
| `figures/scripts/` | Figure scripts, including the TikZ source of Fig. 1 |

## Third-party data (not included)

Download these from their sources; the scripts expect them in a local `datasets/` folder.

- AIDev, release v5: Hugging Face `hao-li/AIDev` (pull requests created 24 December 2024 to 31 March 2026).
- WildChat-4.8M: Hugging Face `allenai/WildChat-4.8M` (requires accepting its terms).
- EXIOBASE 3.11.2: Zenodo, https://doi.org/10.5281/zenodo.23039074 (`IOT_2024_ixi.zip`).
- Anthropic Economic Index: Hugging Face `Anthropic/EconomicIndex`, releases 2025-02-10 and 2025-09-15 (O*NET database 20.1 task statements).
- BLS OEWS May 2024 industry-specific estimates (`oesm24in4.zip`); IMF World Economic Outlook, October 2026.

## Reproduction

Some scripts contain absolute paths from the original working environment; set them to your local folders before running. Python 3.11+ with numpy, pandas, scipy, statsmodels and pyarrow. Build the model inputs with `model/run_all.py` after placing the third-party data, then run the scripts in `macro/v5` to `macro/v9` in order; each writes its CSV next to it. The model's unit tests and structural checks run inside `run_all.py`.

## Licence

Code: MIT. Derived data: CC BY 4.0. Third-party data remain under their own licences.

## Citation

See `CITATION.cff`. Zenodo archive: https://doi.org/10.5281/zenodo.25479373
