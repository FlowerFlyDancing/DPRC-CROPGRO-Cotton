# Reproduce the statistical figures

Run the following commands from the repository root with the accompanying data package in `data/`. The scripts read archived simulation outputs and field observations. They do not train models or run DSSAT. The site map and architecture diagrams (Figs. 1–3) are outside this workflow.

~~~sh
python -m pip install "numpy>=1.26" "matplotlib>=3.10,<3.11"
python -B plotting/render.py
~~~

Python 3.10 or later is required. The reference run used Python 3.14.2, NumPy 2.4.4 and Matplotlib 3.10.8. Keep Python assertions enabled for the numerical checks.

The default output is ten vector PDFs in `outputs/figures/` and nine numerical check tables in `outputs/figures/checks/`. Add `--png` for 600 dpi PNG copies. Output files with matching names are replaced. Use `--data PATH` and `--out PATH` for other locations. Each figure script accepts the same options.

Times New Roman is used if installed. The fallback, STIXGeneral, is supplied with Matplotlib. Select it explicitly with `--font stix`. Font and renderer differences can change text placement and file hashes. Compare the entries in `checks/` to assess numerical agreement.

## Figure sources

Paths in the table are relative to the data directory. Filenames with comma-separated alternatives denote separate files.

| Figures | Script | Input files |
| --- | --- | --- |
| 4, 5 and S1 | `annual.py` | `summary/{mass,harvest,annual_all,main22,pooled}.csv`, `external/{refit_mass,refit_harvest}.csv` |
| 6 and S2 | `seasonal.py`, `seasonal_data.py` | `field/{samples,observations}.csv`, `summary/mass.csv`, `held/<year>/*.json.gz` for the baseline and the three main corrections |
| 7 | `ablation.py` | `summary/{table4,annual_seed,paired}.csv` |
| 8 and S3 | `root.py` | `root/{paired,daily,case_seed}.csv`, `summary/{table5,root_pooled}.csv` |
| 9 and 10 | `partitioning.py` | `diagnostics/{flux_daily_cases,profile}.csv` |

## Numerical checks and conventions

- Annual comparisons use 22 treatment–year cases and 121 pairs of leaf and stem dry-mass observations. Within each run, the scripts calculate the error for each case before taking equal-weight means within and across years. Neural-network scores are averaged over five seeds. Scatter points and residuals use seed-averaged predictions, while the RMSE and PBIAS labels summarize the per-seed metrics.
- Seasonal curves use daily held-out predictions. The script checks values on every sampling date against the paired records. The main analysis pairs the last 2024 sampling event with 20 August and uses treatment-specific dates in 2025.
- The 2026 root evaluation covers 14 cultivar–treatment cases on five dates. Checks compare per-case root errors, cohort metrics and pooled biases with the archived summaries. The check tables report dry mass and yield in t ha⁻¹, errors in percent and differences in percentage points where applicable.
- Figure 9 uses daily simulated fluxes for the seven management treatments. Its root-mass differences are relative to DPRC-Rule. Figure 10 uses the archived one-parameter scans with other parameters held fixed. In panel (d), both weighted objectives are centered at +7 percentage points.
- The check tables contain study observations or values derived from them. Apply the same sharing conditions to these exports as to the source data.
