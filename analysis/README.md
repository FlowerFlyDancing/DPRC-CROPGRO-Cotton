# Recomputing the held-out evaluations

Run from the package root using Python 3.9 or later. This script uses only the standard library and runs offline.

```sh
python analysis/recompute.py --check-only
```

Omit `--check-only` to write the 13 regenerated CSV tables to `outputs/` after all checks pass. Existing output files with the same names will be overwritten. To use other directories, pass `--data PATH` and `--out PATH`. The script checks row identifiers, missing cells, text and unrounded values against the archived results. The absolute tolerance for numbers is 1e-8 in each column's own units.

This is a scoring replay. It starts with frozen predictions and matched observations. Retraining, running the crop simulator and verifying the original field notebooks are outside its scope.

## Required inputs

All paths are relative to the data directory.

| Path | Contents |
| --- | --- |
| `summary/mass.csv`, `summary/harvest.csv` | Paired observations and predictions for the calibrated baseline and the three main corrections. Each run uses 121 leaf/stem pairs and 22 harvests. |
| `external/refit_mass.csv`, `external/refit_harvest.csv` | Predictions for the six external regressors, with matching observations. |
| `held/<year>/*.json.gz` | 220 files indexed by held-out year, model, training yield weight and optional seed. Each treatment maps to a daily series and harvest yield. Each YYYYDDD key maps to leaf, stem and root mass in that order. |
| `root/paired.csv` | Separate 2026 root evaluation and associated observations of other traits, matched by cultivar, treatment, date and model run. |
| `flows/paired_root.csv` | Daily matches used for three post-fit parameter substitutions in Table S8. |
| `summary/<name>.csv` | The 13 archived tables below, used only for comparison and ordering the output. |

## Outputs

| CSV name | Recomputed quantity |
| --- | --- |
| `main22` | Table 3, mean trait errors and Mean3 for ten models across 2023–2026 |
| `annual_all` | Year-specific Mean3 and counts of treatment–year cases improving over CROPGRO |
| `pooled` | RMSE and signed percent bias across pooled samples |
| `table4` | Ablations with zero training yield weight, including five-date root scores |
| `table5` | Management, reference and cross-cultivar comparisons in 2026 |
| `S2` | Alternative weighting, pooling, sample exclusions and date matching |
| `S4` | Network input, yield weighting and pretraining comparisons |
| `S5` | Three-year simulation library comparisons on the 15 cases from 2023–2025 |
| `S8` | Four- and five-date root scores including parameter substitutions |
| `root_pooled` | Treatment-averaged root nRMSE and pooled root RMSE and PBIAS |
| `annual_seed`, `case` | Per-run annual scores and per-treatment summaries |
| `paired` | Left minus right Mean3 for matched seeds, in percentage points |

## Scoring conventions

1. Compute dry mass nRMSE for each treatment–year as 100 times RMSE divided by its observed mean. Compute harvest absolute percentage error from the single observed yield. Mean3 is the arithmetic mean of the leaf, stem and yield percentage errors.
2. Average treatment scores within a year and then weight years equally. Average the resulting scores across seeds and report their sample standard deviation. For individual treatment comparisons, compare the seed means with the baseline using a tolerance of 1e-8 percentage points.
3. The summary CSVs use kg/ha for absolute RMSE. PBIAS is 100 times the sum of predictions minus observations divided by the sum of observations. A negative value indicates underprediction.
4. In S2, `yield50` changes evaluation weights only. `pooled_all_nrmse` stores yield nRMSE in the shared `yield_ape` column. The alternative August date rematches the 2024 final observations to 2 August in place of 20 August. All S2 variants retain the fitted parameters.
5. In Table 5, the six cross-cultivar cases include only four measured yields. Mean3 is left blank wherever the sets of biomass and yield cases differ. Use `root_pooled` for the pooled root PBIAS reported alongside Table 5. The four-date check drops the last sample and recomputes each treatment's normalization denominator from the first four observations.
