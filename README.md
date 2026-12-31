# DPRC for CROPGRO-Cotton

[中文说明](README.zh-CN.md) · [Archived version 1.0.0](https://doi.org/10.5281/zenodo.25824974)

Processed observations, fitted parameters and Python code for a study of dry matter allocation in drip-irrigated cotton at Changji, Xinjiang, China, in 2023–2026. **Refit22** identifies the analysis with 22 treatment–year combinations, including the 2025 T6 treatment.

The dual-position residual correction (DPRC) adjusts the combined leaf and stem share of new vegetative dry matter, then the leaf fraction within that share. The remaining fractions go to stems and roots. The daily correction can use a phenological rule (DPRC-Rule) or an 11-input neural network (DPRC-Net). Both preserve the sum of the three fractions.

## Start here

- For observations, open [the field data](data/field/) and the [data dictionary](data/README.md). The primary set has 121 paired measurements of leaf and stem dry mass and 22 seed cotton yields. The 2026 root evaluation covers 14 cultivar–treatment combinations on five dates. Seven combinations also occur in the primary set.
- For predictions and treatment-level results, start with [the archived scores](data/summary/) and [the scoring conventions](analysis/README.md).
- For implementation details, see [the daily calculation](model/README.md), [calibration](calibration/README.md) and [external regressors](external/README.md).

### Verify results offline

Download the repository and run these commands from its root in Python 3.10 or newer. The checks and scoring replay use the standard library.

```sh
python -B verify.py
python -B analysis/recompute.py
```

The first command checks the data files, field records, archived predictions, daily calculation and process diagnostics. The second writes 13 recalculated CSVs to `outputs/`. Figures and tables are recomputed from saved model runs. No GitHub account or network connection is needed after download.

### Redraw the statistical figures

```sh
python -m pip install -r requirements.txt
python -B calibration/verify.py
python -B plotting/render.py
```

The [plotting guide](plotting/README.md) maps Figures 4–10 and S1–S3 to their inputs. Look in `outputs/figures/` for ten PDFs. Add `--png` for raster previews. The site map and model diagrams are outside this workflow.

### Reference values

| Scheme | Four-year Mean3 (%) | 2026 root nRMSE (%) |
| --- | ---: | ---: |
| Calibrated CROPGRO | 41.17 | 45.00 |
| SPE | 37.87 | 25.19 |
| DPRC-Rule | 37.52 | 30.70 |
| DPRC-Net | 37.18 | 29.10 |

The main comparison uses a yield weight of 0.50 during field fitting. Mean3 gives equal weight to leaf and stem dry-mass nRMSE and absolute percentage yield error, with equal year weights. The root column covers Zhongmian 113, T1–T7, on all five sampling dates. Roots were excluded from the fitting objective. Neural network entries average five seed scores.

## Scope of reproduction

The four folds hold out one year at a time for fitting the corrections. All folds use a common cultivar calibration informed by three treatments from 2023–2025. See [the data notes](data/README.md) for this distinction, sampling dates, missing yields and sensitivity checks.

The package includes the fitted correction, search routines, archived predictions and data used for scoring. It supports checks of the published calculations and optional refits of the external regressors. It does not contain the complete modified crop simulator, original field workbooks, individual plant records, full daily weather and soil inputs, satellite imagery, or the simulation libraries used for pretraining. Training a coupled crop model from scratch requires additional inputs and software. The archived simulations and derived fluxes are model outputs.

When reporting results, identify the repository commit, dataset version (Refit22), evaluation group and training yield weight. The [external regression notes](external/README.md) document differences observed when refitting in other software environments.

## Citation and reuse

For the Refit22 results, cite the [v1.0.0 release](https://github.com/FlowerFlyDancing/DPRC-CROPGRO-Cotton/releases/tag/v1.0.0) by Xianzhuang Zhang (Xinjiang University). The version DOI is [10.5281/zenodo.25824974](https://doi.org/10.5281/zenodo.25824974). GitHub reads [CITATION.cff](CITATION.cff) to generate a citation.

The Python software uses the [MIT License](LICENSE). Data, model parameter files and documentation use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSES.md](LICENSES.md) for the scope of each license.
