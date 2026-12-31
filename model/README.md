# Daily DPRC calculation

The reference uses Python 3.10 or newer and the standard library. Run these commands from the repository root.

```sh
python -B model/check.py
python -B model/dprc.py
python -B model/dprc.py --held 2026 --beta 0.5 --seed 31 --state 930 1 0 1 0.7 0.96 0.66 0.45 0.5 1400 1400
python -B model/dprc.py --held 2026 --beta 0.5 --stage 2 --state 930 1 0 1 0.7 0.96 0.66 0.45 0.5 1400 1400
```

The first command checks the export and calculation. The second uses a simulated emergence state for the 2026 test year. The last two apply different fitted methods to the same synthetic state. The stage 2 rule gives leaf, stem and root fractions of 0.3822, 0.3978 and 0.2200. Omitting `--state` always selects the same example, even if you change the fit.

## Interface

Supply 11 unstandardized features from the host model after stress adjustment and before calculating tissue construction costs. The calculation applies from emergence through simulated maturity (R7) for a post-stress leaf plus stem share above 0.000001. The host model must handle days outside this range.

| Position | Feature | Definition |
| --- | --- | --- |
| 1 | GDD | Sum from emergence through today of max(0, (Tmax + Tmin)/2 − 12), in °C days |
| 2, 3 | R1, R5 | Two indicators, each 1 from the event day onward |
| 4, 5, 6 | SWFAC, TURFAC, NSTRES | Native stress factors |
| 7 | u0 | Leaf plus stem share of vegetative growth |
| 8 | q0 | Leaf share of leaf plus stem growth |
| 9 | Leaf mass fraction | WTLF / (WTLF + STMWT + 0.000001) with masses in g m⁻² |
| 10, 11 | Leaf and stem mass | Model stocks at the correction step, 10 × WTLF and 10 × STMWT in kg ha⁻¹ |

`--stage` selects DPRC-Rule and uses only positions 7 and 8. Use stage 1 through R1, stage 2 from the day after R1 through R5 and stage 3 from the day after R5 through R7. The network flags switch on the event days, while the rule advances the next day.

The two deltas are raw fractions before clipping. Multiply by 100 to obtain percentage points. The final three outputs partition daily vegetative growth. They sum to one. Zero residuals at both positions bypass clipping, as in the implementation used for this study.

## Parameters and provenance

`fits.json` indexes the four leave-one-year-out fits by test year. Each fold contains one validated common vector pair for normalization (`mean`, `std`), 15 network parameter sets (three weights β times five seeds) and two rule parameter sets (β = 0 and 0.5). β = 0.5 is the main comparison. Seed numbers are 31, 73, 127, 211 and 307. Each network uses 114 fitted parameters with output-by-input matrices of sizes 8 × 11 and 2 × 8, followed by their respective biases. Hidden and output activations use tanh. The output multipliers are 0.12 and 0.15. The two rule arrays each store three stage-specific fractions.

The Python implementation follows the partitioning step in the study's modified VEGGR routine. Parameters were extracted from the final Refit22 fits after verifying the 68 original fit files against the frozen manifest. During preparation, `python -B model/dprc.py --config net` reproduced the stored network configuration text exactly for every combination of year, β and seed. Use the same options as above to select a fit. The exported configuration restores two zero-weight input columns required by the original 13-slot research interface. Use `--config rule` for the six rule coefficients. Both outputs target the study's modified interface. A stock DSSAT installation cannot read these files directly.

`examples.json` contains simulated interface records from the 2026 T1 replay. The ten neural examples use the only day with all 11 archived input features, emergence. The twelve rule examples cover six days under each of the two weights. Reference outputs are ordered as delta1, delta2, leaf, stem and root. The absolute tolerance of 2 × 10⁻⁷ accommodates mixed precision in the original model. The check also tests mass conservation for every fold using synthetic states.

This component evaluates a single day given the model state. It does not run full seasons, refit weights or predict harvested yield independently. Each seed requires its own evolving state during a coupled simulation.

## Process diagnostics

From the repository root, run `python -B model/process_checks.py`. This read-only check requires the `data/` files in the full package. It verifies 462 numerical entries across five CSVs at an absolute tolerance of 10⁻⁸.

- S6 uses equal treatment weights per year and equal year weights across the four seasons.
- S7 uses 154 simulated histories, each 112 days long. Stage boundaries follow the archived phenology. Growth-weighted fractions are calculated before pooling across treatment and seed. For the three swap runs, the check uses the supplied 60-day aggregate budgets. It also cross-checks the four overlapping aggregate budgets against the daily series.
- S8 uses treatment-specific nRMSE with the observed mean recomputed after truncating to four dates. Seed variability uses the sample standard deviation.
- S9 verifies that the two bag-weight settings yielded the same parameter choices, objective and root errors before collapsing 16 data settings to eight pairs. This check compares the diagnostic outputs without rerunning the parameter search.
