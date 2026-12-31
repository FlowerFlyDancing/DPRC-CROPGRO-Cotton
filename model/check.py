"""Run from any location using python -B /path/to/model/check.py."""
from hashlib import sha256
import json
import math

from dprc import HERE, SEEDS, YEARS, allocate, config, net, rule


def check():
    fits_path = HERE / "fits.json"
    # Compare the numerical export with the copy verified against all 68 fits.
    if sha256(fits_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != "6e7cdacda97bb98af59be32fc9bdd179f189d8785f52440371ed951f4d570ba0":
        raise ValueError("Weights differ from the tested archive")
    cases = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    differences = []
    for e in cases["network"]:
        got = net(e["state"], 2026, e["beta"], e["seed"])
        differences.extend(abs(x - y) for x, y in zip(got, e["out"]))
    for e in cases["rules"]:
        got = rule(*e["shares"], e["stage"], 2026, e["beta"])
        differences.extend(abs(x - y) for x, y in zip(got, e["out"]))
    if len(differences) != 110 or max(differences) > 2e-7:
        raise ValueError("Disagreement with the 22 archived interface examples")
    print(f"22 replay examples passed, maximum absolute difference {max(differences):.3g}")

    # Synthetic states spanning low, middle and high allocation fractions.
    results = []
    for held in YEARS:
        for beta in (0, 0.25, 0.5):
            for seed in SEEDS:
                payload = config(held, beta, seed).splitlines()[2].split()
                if len(payload) != 156:
                    raise ValueError("Invalid padded record")
                for u0, q0 in ((0.01, 0.02), (0.66, 0.45), (0.98, 0.9)):
                    x = [930, 1, 0, 1, 0.7, 0.96, u0, q0, 0.5, 1400, 1400]
                    results.append(net(x, held, beta, seed))
            if beta != 0.25:
                for stage in (1, 2, 3):
                    results.append(rule(0.60, 0.5, stage, held, beta))
    for d1, d2, leaf, stem, root in results:
        if not (abs(d1) <= 0.12 and abs(d2) <= 0.15 and
                all(0 <= v <= 1 for v in (leaf, stem, root)) and
                math.isclose(leaf + stem + root, 1, rel_tol=0, abs_tol=1e-14)):
            raise ValueError("Invalid output or failure of mass conservation")
    if allocate(0.98, 0.5, 0, 0)[-1] != 1 - 0.98:
        raise ValueError("The zero-residual case must bypass clipping")
    if not math.isclose(allocate(0.98, 0.9, 0.11, 0.1)[2], 0.95 * 0.9):
        raise ValueError("Upper clipping failed")
    if not math.isclose(allocate(0.01, 0.03, -0.11, -0.1)[2], 0.05 * 0.05):
        raise ValueError("Lower clipping failed")
    print(f"60 neural and 8 rule fits passed {len(results)} synthetic checks")


if __name__ == "__main__":
    check()
