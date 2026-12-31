# Data dictionary and processing notes

The data describe drip-irrigated upland cotton at Huaxing Farm, Changji, Xinjiang, China. CSV files use UTF-8, comma separators, decimal points and ISO calendar dates. A blank value indicates an unavailable or inapplicable quantity. Keep case identifiers as strings. Field values are treatment means. The number of rows in a predictions file includes repeated matches across models and seeds.

## Field records

| File in [field/](field/) | Row identity | Contents |
| --- | --- | --- |
| [management.csv](field/management.csv) | case | Cultivar, treatment, simulated sowing and harvest dates, plant density in plants m⁻², event counts and seasonal totals |
| [applications.csv](field/applications.csv) | case, date | Daily irrigation in mm and nitrogen application in kg N ha⁻¹ from the model inputs. Events on the same date are combined |
| [observations.csv](field/observations.csv) | case, date | 121 leaf and stem dry-mass pairs and 22 seed cotton yields in kg ha⁻¹ with predictors. Each row is either a destructive sample or a harvest |
| [samples.csv](field/samples.csv) | case | Sampling count, space-separated dates, harvest information |
| [evaluation_2026.csv](field/evaluation_2026.csv) | case, date | 70 matched leaf, stem and root means in kg ha⁻¹. A single seasonal yield is repeated for convenience. Count it once per case |
| [S1.csv](field/S1.csv) | cultivar, parameter | Ten fitted parameters of the shared cultivar baseline. Each row gives its own unit |

The field procedures used destructive sampling. Different dates can represent different plants. The crop dry mass per unit area equals mean dry mass per plant in grams times plants per square metre times 10. The density values are 24.39, 22.60, 21.00 and 23.70 plants m⁻² for 2023 through 2026, respectively. The 2026 conversion uses the same field density across treatments.

### Cohorts and dates

| Held-out year | Primary cases | Dated leaf/stem pairs | Pairs in the other three years |
| --- | ---: | ---: | ---: |
| 2023 | 4 | 32 | 89 |
| 2024 | 4 | 20 | 101 |
| 2025 | 7 | 34 | 87 |
| 2026 | 7 | 35 | 86 |

The primary cases all use Zhongmian 113. IDs have the form `2024_M1` or `26_113_T1`. The shared cultivar parameters (IB0007) were calibrated previously using 2023 CK, 2024 M1 and 2025 CK. The exclusion scenario in Table S2 removes these cases at scoring time. It retains the shared calibration.

The 2026 evaluation comprises Zhongmian 113 T1–T7, Zhongmian 113 CK, and CK and T5 for Lumian 51, Lumian 63 and Zhongmian 118. The latter three cultivar codes are `51`, `63` and `118` in the case ID. The names Lumian 51 and Lumian 63 follow the trial labels 陆棉51 and 陆棉63. Zhongmian 118 lacks measured yield. Five sample dates fall on June 6, June 24, July 17, August 1 and August 27. The seven Zhongmian 113 T1–T7 cases overlap the primary sample, so avoid appending both files as independent observations.

### Decisions affecting the measurements

- In 2024, 75 g was deducted for the collection bag before converting the sample yield from a 3.075 m² area to kg ha⁻¹. The last biomass record has conflicting dates. The field database shows 8.20 and the annual summary indicates August 2 for the same plant masses. The main analysis matches August 20 in line with the database format, a historical model observation file and nearby survey dates. This is a pairing decision. Table S2 includes the August 2 match and exclusion of the last sample.
- The 2025 CK series uses July 3 and 17 from the dry-mass survey. For T1–T6, petioles weighed separately were excluded from both leaf and stem dry mass. T6 is included in the main analysis.
- In 2026, fruiting branches contribute to stem mass. Yield estimates use the open-boll count per area, mean seed cotton weight per boll from a 100-boll sample and a conversion factor of 0.85. Earlier years use quadrat harvests.
- At the final root sampling, 24 of 70 individual plant records matched 5.5% of aboveground dry mass to two decimal places. This pattern alone does not establish how the values were obtained. The main analysis retains the recorded values. Table S8 also evaluates only the first four dates, recomputing each case's observed mean over those four dates. The **70 individual records at the last date** and the **70 treatment means across all dates** are different units of observation.

## Predictors and model outputs

`day` uses YYYYDDD (year and day of year). `DAS` is days after sowing. `GDD12` is accumulated thermal time above 12 °C from sowing for the external regressors. `GDD12_sq` is its square, `SRAD_sum` is cumulative solar radiation (MJ m⁻²), and `water_to_date` and `N_to_date` are cumulative irrigation and nitrogen. The model weather series used NASA POWER daily data at 44.245° N, 87.300° E. The neural correction has its own [state definition](../model/README.md), including thermal time from emergence.

`B0_` identifies the fixed CROPGRO simulation. LWAD, SWAD, RWAD and HWAM denote leaf, stem, root dry mass and harvest yield in kg ha⁻¹. LAI is leaf area index. SWFAC and NSTRES are dimensionless stress factors. The suffixes `_obs` and `_pred` identify observations and model outputs. Dry masses and yields are in kg ha⁻¹ unless otherwise specified. The figures convert these to t ha⁻¹.

| Directory | Contents |
| --- | --- |
| [held/](held/) | 220 frozen prediction files grouped by test year. Each compressed JSON maps a case to a two-item list containing a YYYYDDD dictionary of [leaf, stem, root] and the season's seed cotton yield. Filenames identify model, weight and seed if applicable |
| [external/](external/) | Feature matrices and predictions for direct and residual Ridge, random forest and multilayer perceptron models |
| [summary/](summary/) | Scores, paired observations and predictions. See [scoring conventions](../analysis/README.md) for aggregation and sensitivities |
| [root/](root/) | Daily simulations, matched evaluation rows, single-seed and aggregated scores. `dates` distinguishes four- and five-date evaluations |
| [flows/](flows/) | Simulated mass budgets by case, period and model, a common 2026 window and paired evaluations for parameter swaps |
| [diagnostics/](diagnostics/) | Daily simulated allocation, one-parameter scans, candidate summaries and sensitivity comparisons. These quantities describe model behavior |

`held` is the test year. `beta` is the training yield weight. `seed` identifies a replicate (0 indicates a deterministic run where used). Errors are in percent, differences and fields with suffix `_pp` in percentage points, and fields ending in `_pct` in percent. `d1` changes the leaf plus stem share and `d2` changes the leaf fraction within it. SPE uses offsets on groups of five, three and one native coefficient entries, including the flower-stage terminal value. The three DPRC-Rule stages end at first flower (R1), beginning seed development (R5) and physiological maturity (R7). In the 2026 daily analysis R1 is June 28 and R5 is July 17. The observation window ends on August 27.

### Tables and diagnostics

| Manuscript item | Source relative to this directory |
| --- | --- |
| Table 1 | `field/management.csv`, `field/applications.csv` and sampling records |
| Tables 3–5 | `summary/main22.csv`, `summary/table4.csv`, `summary/table5.csv` |
| S1–S5 | `field/S1.csv` and `summary/S2.csv` through `S5.csv`. S3 coefficients are in percentage points. S5 uses the 15 cases from 2023–2025 only |
| S6 | `flows/S6.csv`, four-year means in t ha⁻¹, PG in t CH₂O ha⁻¹ and uptake in kg N ha⁻¹. Underlying case budgets use kg ha⁻¹ |
| S7 | `diagnostics/S7_stages.csv` and `S7_balances.csv`, masses in t ha⁻¹. In `flux_daily_cases.csv`, root stock is kg ha⁻¹ and the daily growth, loss, remobilization and addition fields are in kg ha⁻¹ per day |
| S8 | `summary/S8.csv`, four- and five-date scores and changes relative to each named reference |
| S9 | `diagnostics/diag26.csv` and `S9_paired.csv`. Sixteen settings are paired into eight rows because the tare choice gives the same selected parameters, objective and root scores under zero training yield weight |

In `diag26.csv` a value of 1 selects the 75 g tare deduction, August 20, July 3 and 17, or T6 inclusion, in the order `net_bag`, `aug20`, `CK_dates`, `T6`. The alternatives are no deduction, August 2, July 4 and 18, and exclusion of T6. The `gap` column is the training yield error difference relative to baseline. Parameter scans hold other coefficients fixed. A low training objective need not imply a low held-out root error.
