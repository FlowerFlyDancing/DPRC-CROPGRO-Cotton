"""Refit six external regressors, score the held-out predictions against the archive."""

import argparse
import csv
import os
import platform
from collections import Counter, defaultdict
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


BASE = Path(__file__).resolve().parent.parent
SEEDS = (31, 73, 127, 211, 307)
FEATURES = ["DAS", "GDD12", "GDD12_sq", "SRAD_sum", "water_to_date", "N_to_date", "density"]
STATES = ["B0_LWAD", "B0_SWAD", "B0_LAI", "B0_SWFAC", "B0_NSTRES"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def matrix(rows, columns):
    return np.array([[float(row[k]) for k in columns] for row in rows], dtype=float)


def scaling(array, weights):
    center = np.average(array, axis=0, weights=weights)
    sd = np.sqrt(np.average((array - center) ** 2, axis=0, weights=weights))
    return center, np.where(np.ptp(array, axis=0) < 1e-12, 1.0, sd)


def fit_predict(method, x, y, weights, seed, test):
    if method == "MLP":
        import torch

        torch.manual_seed(seed)
        network = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], 8), torch.nn.Tanh(), torch.nn.Linear(8, y.shape[1])
        ).double()
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01, weight_decay=0.001)
        u, v, w = map(torch.from_numpy, (x, y, weights))
        for _ in range(600):
            optimizer.zero_grad()
            loss = ((network(u) - v).square().mean(1) * w).sum() / w.sum()
            loss.backward()
            optimizer.step()
        w1, b1, w2, b2 = (p.detach().numpy() for p in network.parameters())
        return np.tanh(test @ w1.T + b1) @ w2.T + b2

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    if method == "Ridge":
        regressor = Ridge(alpha=1)
    else:
        regressor = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=3,
                                          random_state=seed, n_jobs=1)
    regressor.fit(x, y.ravel() if y.shape[1] == 1 else y, sample_weight=weights)
    return regressor.predict(test).reshape(len(test), -1)


def fit_fold(rows, held, bio, methods):
    train = [r for r in rows if r["year"] != held]
    test = [r for r in rows if r["year"] == held]
    n = len(train)
    dates = Counter(r["case"] for r in train)
    cases = defaultdict(set)
    for row in train:
        cases[row["year"]].add(row["case"])
    if len(cases) != 3 or not test or not set(dates).isdisjoint(r["case"] for r in test):
        raise ValueError(f"Invalid split for {held}")
    # Scale weights to sum to the number of training rows, preserving Ridge regularization.
    weights = np.array([
        n / (3 * len(cases[r["year"]]) * dates[r["case"]]) if bio
        else n / 3 / len(cases[r["year"]]) for r in train
    ])
    targets = ["leaf_obs", "stem_obs"] if bio else ["obs_yield"]
    offsets = ["B0_LWAD", "B0_SWAD"] if bio else ["B0_HWAM"]
    traits = ["leaf", "stem"] if bio else ["yield"]
    for residual in (False, True):
        columns = FEATURES.copy()
        if residual:
            columns += STATES + ([] if bio else ["B0_HWAM"])
        x = matrix(train, columns)
        y = matrix(train, targets) - (matrix(train, offsets) if residual else 0.0)
        mx, sx = scaling(x, weights)
        my, sy = scaling(y, weights)
        u = (x - mx) / sx
        u_test = (matrix(test, columns) - mx) / sx
        v = (y - my) / sy
        if not bio:
            constant = np.ptp(x, axis=0) < 1e-12
            u[:, constant] = u_test[:, constant] = 0
        for method in methods:
            model = ("Res-" if residual else "Pure-") + method
            for seed in SEEDS:
                # A deterministic fit is repeated as a paired comparator across seeds.
                if method != "Ridge" or seed == SEEDS[0]:
                    scaled = fit_predict(method, u, v, weights, seed, u_test)
                    estimates = scaled * sy + my + (matrix(test, offsets) if residual else 0.0)
                    estimates = np.maximum(0, estimates)
                    if not np.isfinite(estimates).all():
                        raise ArithmeticError(f"Non-finite prediction for {model} {held} {seed}")
                for r, values in zip(test, estimates):
                    result = dict(model=model, seed=seed, held=held, case=r["case"])
                    if bio:
                        result["date"] = r["date"]
                    for column, trait, value in zip(targets, traits, values):
                        result[trait + "_obs"] = float(r[column])
                        result[trait + "_pred"] = float(value)
                    yield result


def key(row):
    return row["model"], int(row["seed"]), row["held"], row["case"], row.get("date", "")


def compare(rows, reference, methods, tolerance):
    selected = [r for r in reference if r["model"].split("-")[-1] in methods]
    expected = {key(r): r for r in selected}
    if len(expected) != len(rows) or len(selected) != len(rows) or set(expected) != set(map(key, rows)):
        raise ValueError("Prediction keys differ from the reference")
    errors = defaultdict(list)
    for row in rows:
        archived = expected[key(row)]
        for field, value in row.items():
            if field.endswith("_obs") and abs(value - float(archived[field])) > 1e-8:
                raise ValueError(f"Observation mismatch at {key(row)} for {field}")
            if field.endswith("_pred"):
                errors[row["model"], field].append(abs(value - float(archived[field])))
    peak = 0.0
    for (model, trait), diff in sorted(errors.items()):
        largest = max(diff)
        peak = max(largest, peak)
        status = "PASS" if largest <= tolerance else "DIFF"
        print(f"{status} {model:10} {trait:10} n={len(diff):3} max_abs={largest:.9g} kg/ha")
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["biomass", "yield"])
    parser.add_argument("family", choices=["classic", "mlp"])
    parser.add_argument("--data", type=Path, default=BASE / "data" / "external")
    parser.add_argument("--out", type=Path, default=BASE / "outputs" / "external")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Return nonzero on any numerical difference above 1e-7 kg/ha")
    args = parser.parse_args()
    print(f"Python {platform.python_version()} NumPy {np.__version__}", end=" ")
    if args.family == "mlp":
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        methods = ["MLP"]
        print(f"PyTorch {torch.__version__}")
    else:
        import scipy
        import sklearn

        methods = ["RF", "Ridge"]
        print(f"scikit-learn {sklearn.__version__} SciPy {scipy.__version__}")
    bio = args.target == "biomass"
    rows = read(args.data / f"{args.target}_22.csv")
    if len(rows) != (121 if bio else 22) or len({r["case"] for r in rows}) != 22:
        raise ValueError("Expected 22 treatment-year cases in the feature table")
    predictions = []
    for year in ("2023", "2024", "2025", "2026"):
        predictions.extend(fit_fold(rows, year, bio, methods))
    archived = read(args.data / ("refit_mass.csv" if bio else "refit_harvest.csv"))
    peak = compare(predictions, archived, methods, 1e-7)
    if not args.check_only:
        args.out.mkdir(exist_ok=True, parents=True)
        path = args.out / f"{args.target}_{args.family}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(predictions[0]))
            writer.writeheader()
            writer.writerows(sorted(predictions, key=key))
    if args.strict and peak > 1e-7:
        raise SystemExit("Differences exceed tolerance. Check runtime versions in README.md.")


if __name__ == "__main__":
    main()
