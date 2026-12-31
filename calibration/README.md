# Allocation calibration

Run from the repository root with Python 3.10+ and NumPy. The scripts use relative paths and do not write outputs.

```sh
python calibration/verify.py
python calibration/example.py
```

The first command checks the 216 archived final training objectives and yield limits, loads 140 initial encoders and verifies 68 field parameter vectors from `model/fits.json`. It also replays all 855 candidates, including duplicates, and checks each selected step for DPRC-Rule with 2026 held out and β = 0. This replay uses archived scores. The second command runs both optimizers on a **synthetic quadratic loss** to illustrate the callbacks. Its values have no field interpretation.

Full field refitting requires an independently supplied, instrumented crop simulator, its inputs and an adapter for the callbacks below. This directory contains no crop engine, third-party species tables or pretraining simulator. Archived scores allow checking the objective and search logic without rerunning crop growth. They do not independently verify the underlying simulated observations. CMA-ES trajectories may vary with floating-point libraries.

## Training protocol

Use only the training cases in each leave-one-year-out fold. The four folds hold out 2023, 2024, 2025 or 2026. The scale and target comparisons (A360, A3000, A10000, B10000) use 2023–2025 only. The simulator should run the entire season for each candidate and training treatment. Exclude root observations from fitting.

Pass paired leaf and stem dry masses on sampling dates, observed and predicted yield, and logged daily corrections in fraction units to `scores.case_metrics`. Pair in the same mass units and date order. Return **one row per candidate in input order** using `scores.aggregate` to average treatments within year, then give each training year equal weight. The seven columns are

| Field | Per-treatment definition |
| --- | --- |
| leaf, stem | 100 × RMSE divided by the corresponding observation mean |
| E | Mean of leaf and stem errors |
| q | Mean absolute error in leaf share of leaf plus stem mass, in percentage points, diagnostic only |
| Y | Absolute yield percentage error, giving MAPE after aggregation |
| A | Mean squared daily correction over both positions and days |
| S | Mean squared first daily difference over both positions |

The objective starts at `E + βY`. Networks add `2 × (100A + 500S)`. Both searches penalize a yield error above the unmodified training baseline by more than one percentage point. With `x = max(0, Y − baseline_Y − 1)`, add `10x²` plus `10000 + x` if `x > 1e-9`. The final solution must pass the yield limit.

## Solver interfaces

- `rulefit.search(model, beta, evaluate)` calls `evaluate(arm, vectors)`. For `Rule`, each vector holds three stage values of δ₁ followed by three of δ₂. `rulefit.cfg` serializes the six values. For `SPE`, call `adjust_spe` on the eight leaf-age nodes plus the terminal value in the supplied leaf and stem tables. The two sets of three offsets act on groups of five, three and one entries. Use zero daily corrections with the altered tables. Both arms use the unmodified baseline for the yield limit. `JOBS` lists the nine fits per fold. Except for the one-dimensional exhaustive grid, the solver starts with the Cartesian grid of the lower bound, zero and upper bound, then searches each free coordinate at steps of 0.04, 0.02 and 0.01. Ties go to the first candidate.
- `netfit.run(variant, held, seed, beta, evaluate)` calls `evaluate(configs)` with configuration strings. Line one contains the six rule offsets, all zero for networks. Line two contains mode and detail flags. Mode 0 selects the baseline. Mode 1 adds a third line containing means, standard deviations, row-major encoder weights, eight biases, two rows of eight head weights and two head biases. The 11-input interface pads each feature axis to 13 with neutral values. Nine-input models use nine slots by default. The callback must reproduce the baseline with zero head parameters. CMA-ES uses 24 candidates per generation, 80 generations fitting the heads and 120 fitting the entire network.

## Data

- `initial.npz` contains only finite numeric arrays, keyed by `variant_held_seed`. Each stores unpadded feature means, positive standard deviations, encoder weights and biases. Net, Rand and W1 use 11 inputs, with standard pretrained, random and extended-weather initializations respectively. PT and the scale comparisons use nine inputs. Each fold has seeds 31, 73, 127, 211 and 307. These arrays are the starting state for field fitting.
- `training_scores.csv` holds the final training metrics, objective and SHA-256 of each free parameter vector as contiguous little-endian float64 bytes. Rules use expanded six-element vectors. The seed field is empty for deterministic methods. `rule_candidates_2026.csv` records the six offsets, metrics, objective and per-step winner flag in evaluation order for the single search replay.
