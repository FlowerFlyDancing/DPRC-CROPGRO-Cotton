"""Synthetic examples only. No field observations or crop simulations are used."""

import netfit
import numpy as np
import rulefit


def score(v):
    # Analytic quadratic loss with a fixed synthetic yield error.
    e = 5 + np.square(np.asarray(v) - 0.04).sum()
    return [e, e, e, 0.0, 10.0, 0.0, 0.0]


def grid_scores(arm, vectors):
    return [score(p) for p in vectors]


def net_scores(configs):
    out = []
    for cfg in configs:
        lines = cfg.splitlines()
        heads = np.fromstring(lines[2], sep=" ")[-18:] if lines[1] == "1 0" else np.zeros(18)
        out.append(score(heads))
    return out


if __name__ == "__main__":
    grid = rulefit.search("DPRC-Rule", 0.5, grid_scores)
    np.testing.assert_allclose(grid["parameters"], 0.04)
    net = netfit.run("Net", 2026, 31, 0.5, net_scores)
    assert net["loss"] < score(np.zeros(18))[2] + 5
    print(
        "Synthetic test only. Grid objective %.6f, CMA-ES objective %.6f."
        % (grid["objective"], net["loss"])
    )
