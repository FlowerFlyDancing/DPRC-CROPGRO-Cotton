"""Check archived training scores, field model vectors and one full grid search."""

import csv
import hashlib
import json
from pathlib import Path

import netfit
import numpy as np
import rulefit
import scores

HERE = Path(__file__).resolve().parent


def digest(theta):
    return hashlib.sha256(np.asarray(theta, dtype="<f8").tobytes()).hexdigest()


def verify_objectives():
    fits = json.loads((HERE.parent / "model" / "fits.json").read_text(encoding="utf8"))
    vectors = 0
    keys = set()
    with (HERE / "training_scores.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    for r in records:
        name, held, seed, beta, y0 = (
            r["model"],
            int(r["held"]),
            r["seed"],
            float(r["beta"]),
            float(r["baseline_Y"]),
        )
        v = np.array([[float(r[k]) for k in "leaf stem E q Y A S".split()]])
        np.testing.assert_allclose(v[0, 2], v[0, :2].mean(), rtol=0, atol=1e-10)
        assert v[0, 4] <= y0 + 1 + 1.0e-7
        if seed:
            base = np.zeros(7)
            base[4] = y0
            loss = netfit.objective(v, base, beta)[0]
            norm, _, info = netfit.load_initial(name, held, int(seed))
            keys.add((name, held, seed))
            assert held not in info["train"]
        else:
            loss = rulefit.objective(v, y0, beta)[0]
        np.testing.assert_allclose(loss, float(r["objective"]), rtol=0, atol=1e-10)
        fold = fits[str(held)]
        if name == "Net":
            net = fold["network"][f"{beta:g}"][seed]
            theta = np.concatenate(
                [np.ravel(net[k]) for k in ("encoder", "encoder_bias", "heads", "head_bias")]
            )
            np.testing.assert_allclose(norm, np.r_[fold["mean"], fold["std"]], atol=0, rtol=0)
        elif name == "DPRC-Rule":
            rule = fold["rules"][f"{beta:g}"]
            theta = rule["delta1"] + rule["delta2"]
        else:
            continue
        assert digest(theta) == r["theta_sha256"], (name, held, seed, beta)
        vectors += 1
    assert len(records) == 216 and vectors == 68 and len(keys) == 140
    print(
        "Verified 216 objectives and yield constraints, 140 initializations and 68 fitted parameter vectors."
    )


def verify_trace():
    raw = np.loadtxt(HERE / "rule_candidates_2026.csv", delimiter=",", skiprows=1)
    table = {tuple(v[:6]): v[6:13] for v in raw}
    trace = []
    winner = rulefit.search("DPRC-Rule", 0, lambda arm, ps: [table[p] for p in ps], trace=trace)
    assert len(trace) == len(raw) == 855
    np.testing.assert_array_equal([r["vector"] for r in trace], raw[:, :6])
    np.testing.assert_array_equal([r["pick"] for r in trace], raw[:, -1])
    np.testing.assert_allclose([r["objective"] for r in trace], raw[:, -2], rtol=0, atol=1e-10)
    with (HERE / "training_scores.csv").open(encoding="utf8") as f:
        r = next(
            r
            for r in csv.DictReader(f)
            if r["model"] == "DPRC-Rule" and r["held"] == "2026" and float(r["beta"]) == 0
        )
    assert digest(winner["parameters"]) == r["theta_sha256"]
    print("Replayed the entire 855-candidate rule search with 2026 held out and beta = 0.")


def verify_helpers():
    a = [[1.0, 2.0], [2.0, 3.0]]
    row = scores.case_metrics(a, a, 100, 110, [[0, 0], [0.1, 0.1]])
    np.testing.assert_allclose(row, [0, 0, 0, 0, 10, 0.005, 0.01])
    np.testing.assert_allclose(
        scores.aggregate([[row, row, 3 * row]], [2023, 2023, 2024], 2026), [2 * row]
    )
    leaf, stem = rulefit.adjust_spe([0.4] * 9, [0.4] * 9, [0.1] * 3 + [0] * 3)
    np.testing.assert_allclose([leaf, stem], 0.45)


if __name__ == "__main__":
    verify_helpers()
    verify_objectives()
    verify_trace()
