# Optional external model refits

The two feature tables in `data/external/` contain the 121 dated biomass records (`biomass_22.csv`) and 22 harvests (`yield_22.csv`) used for the final analysis. The features include archived baseline simulations. The script starts from these tables and keeps their row order. It reads `refit_mass.csv` and `refit_harvest.csv` only after fitting to check the outputs.

## Running the refits

Use a separate environment for each requirements file. The versions below are from the original fit logs. Activate the relevant environment before each command and run from the package root.

| Target and methods | Python | Requirements file under `external/` |
| --- | --- | --- |
| Biomass Ridge and RF | 3.14.2 | `requirements-biomass-classic.txt` |
| Yield Ridge and RF | 3.11.16 | `requirements-yield-classic.txt` |
| Biomass and yield MLP | 3.9.25 | `requirements-mlp.txt` |

For example, in the biomass regression environment run `python -m pip install -r external/requirements-biomass-classic.txt`. For the original neural network environment, the logged wheel was PyTorch 2.1.0+cu121. The requirements file pins the public version. The wheel build can vary with the package index. All training runs use the CPU.

```sh
python external/fit.py biomass classic --check-only
python external/fit.py yield classic --check-only
python external/fit.py biomass mlp --check-only
python external/fit.py yield mlp --check-only
```

Omit `--check-only` to write the new predictions to `outputs/external/<target>_<family>.csv`. Use `--out PATH` for another destination. With `--strict`, any maximum absolute difference above 1e-7 kg/ha also produces a nonzero exit code. Without it, numerical differences produce a DIFF report. A missing case or an observation mismatch stops the run.

## Procedure

Each fold holds out one year from 2023 through 2026. The other three years have equal total weight. Within each year the treatments have equal weight and each treatment's biomass samples share its weight equally. Training data alone determine the weighted mean and scale used for both features and targets.

- Pure models predict absolute observations from seven weather, timing and management features. Residual models add simulated state variables to the input and learn observed minus simulated values. The baseline prediction is added back before clipping negative predictions to zero.
- Ridge uses a penalty of 1 and repeats its deterministic prediction in each seed row. RF uses 300 trees, maximum depth 4 and a minimum of three samples per leaf.
- MLP uses eight tanh hidden units in double precision and 600 full-batch Adam updates. The learning rate is 0.01 and weight decay is 0.001. RF and MLP use seeds 31, 73, 127, 211 and 307.

## Numerical checks

Maximum absolute differences from the archived predictions in kg/ha, across all folds and seeds in the packaging tests, are shown below. Each biomass model had 605 leaf and 605 stem checks. Each yield model had 110 checks.

| Runtime | Target | Pure-Ridge | Res-Ridge | Pure-RF | Res-RF |
| --- | --- | ---: | ---: | ---: | ---: |
| Original biomass environment | Biomass | 0 | 0 | 0 | 0 |
| Original yield environment | Yield | 0 | 0 | 0 | 0 |
| Biomass environment used for yield | Yield | 0 | 0 | 308.3613 | 296.7830 |

| Runtime | Trait | Pure-MLP | Res-MLP |
| --- | --- | ---: | ---: |
| Python 3.14.2, NumPy 2.4.4, PyTorch 2.12.1+cpu | Leaf | 0.014188 | 6.622813 |
| Same | Stem | 0.007676 | 9.852899 |
| Same | Yield | 3.831425 | 6.197071 |

The first two classic rows use scikit-learn 1.9.1 and 1.2.2, respectively. The third row changes the full environment, including NumPy and SciPy. These comparisons do not isolate the contribution of any single library. The original PyTorch 2.1.0 environment was unavailable for a fresh packaging test. Version-dependent differences are visible even when deterministic operations are requested.

To verify the paper's reported scores directly from the archived predictions, run `python analysis/recompute.py --check-only`. This separate step needs only Python's standard library.
