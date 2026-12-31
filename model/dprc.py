"""DPRC one-day partitioning for a supplied, post-stress CROPGRO state."""

import argparse
import json
from math import fsum, isfinite, tanh
from pathlib import Path

HERE = Path(__file__).resolve().parent
FITS = json.loads((HERE / "fits.json").read_text(encoding="utf-8"))
SEEDS = (31, 73, 127, 211, 307)
YEARS = (2023, 2024, 2025, 2026)


def allocate(u0, q0, delta1, delta2):
    """Return raw residuals and corrected leaf, stem and root fractions."""
    if not all(map(isfinite, (u0, q0, delta1, delta2))):
        raise ValueError("Allocation inputs must be finite")
    if not (1e-6 < u0 <= 1 and 0 <= q0 <= 1):
        raise ValueError("Require 1e-6 < u0 <= 1 and 0 <= q0 <= 1")
    if delta1 == 0 and delta2 == 0:
        u, q = u0, q0
    else:
        u = min(0.95, max(0.05, u0 + delta1))
        q = min(0.90, max(0.05, q0 + delta2))
    return delta1, delta2, u * q, u * (1 - q), 1 - u


def _fit(held, beta, seed=None):
    try:
        fold = FITS[str(held)]
        key = format(beta, "g")
        if seed is None:
            return fold, fold["rules"][key]
        return fold, fold["network"][key][str(seed)]
    except KeyError as e:
        raise ValueError("No matching fit for this year, beta and seed") from e


def rule(u0, q0, stage, held=2026, beta=0.5):
    """Use the fitted phenological rule. Stage boundaries are in README.md."""
    if stage not in (1, 2, 3):
        raise ValueError("stage must be 1, 2 or 3")
    _, fit = _fit(held, beta)
    return allocate(u0, q0, fit["delta1"][stage - 1], fit["delta2"][stage - 1])


def _layer(x, weights, biases):
    return [
        tanh(fsum(a * b for a, b in zip(row, x)) + bias)
        for row, bias in zip(weights, biases)
    ]


def net(state, held=2026, beta=0.5, seed=31):
    """Evaluate one network from its 11 unstandardized inputs."""
    if len(state) != 11 or not all(map(isfinite, state)):
        raise ValueError("Supply exactly 11 finite features in the order in README.md")
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    fold, fit = _fit(held, beta, seed)
    x = [(a - b) / c for a, b, c in zip(state, fold["mean"], fold["std"])]
    h = _layer(x, fit["encoder"], fit["encoder_bias"])
    d1, d2 = _layer(h, fit["heads"], fit["head_bias"])
    return allocate(state[6], state[7], 0.12 * d1, 0.15 * d2)


def config(held, beta, seed=None):
    """Restore the research interface's partition.cfg string for one fold."""
    fold, fit = _fit(held, beta, seed)
    if seed is None:
        return " ".join(map(str, fit["delta1"] + fit["delta2"])) + "\n0 0\n"
    values = fold["mean"] + [0, 0] + fold["std"] + [1, 1]
    for row in fit["encoder"]:
        values.extend(row + [0, 0])
    values.extend(fit["encoder_bias"])
    for row in fit["heads"]:
        values.extend(row)
    values.extend(fit["head_bias"])
    return "0 0 0 0 0 0\n1 0\n" + " ".join(format(x, ".17g") for x in values) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held", type=int, choices=YEARS, default=2026)
    parser.add_argument("--beta", type=float, choices=(0, 0.25, 0.5), default=0.5)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=31)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), help="Use DPRC-Rule")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--state", type=float, nargs=11, metavar="X")
    inputs.add_argument("--config", choices=("net", "rule"), help="Print partition.cfg")
    args = parser.parse_args()
    if (args.stage or args.config == "rule") and args.beta == 0.25:
        parser.error("Only DPRC-Net has a beta=0.25 fit")
    if args.config:
        if args.stage:
            parser.error("The rule configuration already includes all three stages")
        print(config(args.held, args.beta, args.seed if args.config == "net" else None), end="")
        return
    state = args.state
    if state is None:
        state = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))["network"][0]["state"]
    if args.stage:
        result = rule(state[6], state[7], args.stage, args.held, args.beta)
    else:
        result = net(state, args.held, args.beta, args.seed)
    print(json.dumps(dict(zip(("delta1", "delta2", "leaf", "stem", "root"), result)), indent=2))


if __name__ == "__main__":
    main()
