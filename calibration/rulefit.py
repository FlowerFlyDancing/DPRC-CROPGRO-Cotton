"""Bounded grid and coordinate search for allocation rules and SPE."""

import itertools
import math

import numpy as np

ZERO = (0.0,) * 6
JOBS = (
    ("SPE", 0.5),
    ("DPRC-Rule", 0.5),
    ("SPE", 0.0),
    ("DPRC-Rule", 0.0),
    ("Const-Rule", 0.0),
    ("Pos1-Rule", 0.0),
    ("Pos2-Rule", 0.0),
    ("DPRC-Const", 0.0),
    ("DPRC-Rule-Sym", 0.0),
)


def cfg(params=ZERO, detail=0):
    """Text for partition.cfg (VEGGR mode zero). SPE or baseline must use cfg()."""
    if len(params) != 6 or not all(map(math.isfinite, params)):
        raise ValueError("Expected six finite corrections")
    return " ".join(map(str, params)) + f"\n0 {int(detail)}\n"


def adjust_spe(leaf, stem, params):
    """Return revised leaf and stem shares for eight leaf-age nodes and one final value."""
    if (
        len(leaf) != 9
        or len(stem) != 9
        or len(params) != 6
        or not np.all(np.isfinite([*leaf, *stem, *params]))
    ):
        raise ValueError("Expected two arrays of nine shares and six corrections")
    if any(lf < 0 or st < 0 or lf + st <= 0 for lf, st in zip(leaf, stem)):
        raise ValueError("Expected nonnegative shares and a positive leaf + stem share")
    if tuple(params) == ZERO:
        return list(leaf), list(stem)
    ll, ss = [], []
    for lf, st, i in zip(leaf, stem, [0] * 5 + [1] * 3 + [2]):
        total = lf + st
        ts = round(10000 * max(0.05, min(0.95, total + params[i])))
        q = max(0.05, min(0.90, lf / total + params[i + 3]))
        leaf_count = max(
            math.ceil(0.05 * ts - 1.0e-8), min(math.floor(0.90 * ts + 1.0e-8), round(ts * q))
        )
        assert 500 <= ts <= 9500 and 0.05 <= leaf_count / ts <= 0.90
        ll.append(leaf_count / 10000)
        ss.append((ts - leaf_count) / 10000)
    return ll, ss


def bounds(model):
    ids = {
        "Pos1-Rule": (0, 1, 2),
        "Pos2-Rule": (3, 4, 5),
        "DPRC-Const": (0, 3),
        "DPRC-Rule-Sym": range(6),
        "DPRC-Rule": range(6),
        "SPE": range(6),
        "Const-Rule": (0,),
    }[model]
    hi = np.array([0.12 if i < 3 else 0.15 for i in ids])
    lo = -hi if model in ("DPRC-Rule-Sym", "Const-Rule") else np.full(len(ids), -0.10)
    return list(ids), lo, hi


def expand(model, x):
    if model == "Const-Rule":
        return (float(x[0]),) * 3 + ZERO[3:]
    if model == "DPRC-Const":
        return (float(x[0]),) * 3 + (float(x[1]),) * 3
    if model == "Pos1-Rule":
        return tuple(map(float, x)) + ZERO[3:]
    if model == "Pos2-Rule":
        return ZERO[:3] + tuple(map(float, x))
    return tuple(map(float, x))


def grid(model):
    """All first-stage candidates, expanded into six-vectors."""
    if model == "Const-Rule":
        return [expand(model, (i / 100,)) for i in range(-12, 13)]
    _, lo, hi = bounds(model)
    return [expand(model, x) for x in itertools.product(*[(a, 0, b) for a, b in zip(lo, hi)])]


def _metrics(rows, n):
    z = np.asarray(rows, dtype=float)
    if z.ndim != 2 or len(z) != n or (z.shape[1] != 3 and z.shape[1] < 5):
        raise ValueError("Expected one 3- or 5+-column score for every candidate")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite candidate metrics")
    return z


def objective(rows, y0, beta):
    rows = np.asarray(rows)
    ls = (rows[:, 0] + rows[:, 1]) / 2 if rows.shape[1] == 3 else rows[:, 2]
    ys = rows[:, 2] if rows.shape[1] == 3 else rows[:, 4]
    ex = np.maximum(0, ys - y0 - 1)
    return ls + 10 * ex**2 + np.where(ex > 1.0e-9, 10000 + ex, 0) + beta * ys


def search(model, beta, evaluate, *, y0=None, trace=None):
    """Exact original budget, candidate order and tie rule. Optional trace is a list.

    evaluate can cache overlapping runs across folds or beta values externally.
    For every search, each raw candidate is counted even if repeated at a boundary.
    """
    ids, lo, hi = bounds(model)
    arm = "SPE" if model == "SPE" else "Rule"
    if y0 is None:
        base = _metrics(evaluate("Rule", [ZERO]), 1)[0]
        y0 = float(base[2 if len(base) == 3 else 4])
    if not math.isfinite(y0) or not math.isfinite(beta):
        raise ValueError("Invalid baseline error or penalty weight")
    budget = 0
    n_violations = 0
    n_violations_distinct = 0
    cache = {}

    def pick(ps, label):
        nonlocal budget, n_violations, n_violations_distinct
        todo = list(dict.fromkeys(p for p in ps if p not in cache))
        if todo:
            raw = _metrics(evaluate(arm, todo), len(todo))
            cache.update(zip(todo, raw))
            idx = 2 if raw.shape[1] == 3 else 4
            n_violations_distinct += int(np.count_nonzero(raw[:, idx] - y0 - 1 > 1.0e-9))
        z = np.array([cache[p] for p in ps])
        bad = z[:, 2 if z.shape[1] == 3 else 4] - y0 - 1 > 1.0e-9
        n_violations += int(np.count_nonzero(bad))
        cost = objective(z, y0, beta)
        win = int(np.argmin(cost))
        budget += len(ps)
        if trace is not None:
            for i, p in enumerate(ps):
                trace.append(
                    dict(
                        step=label,
                        index=i,
                        pick=int(i == win),
                        vector=p,
                        violation=int(bad[i]),
                        metrics=z[i].tolist(),
                        objective=float(cost[i]),
                    )
                )
        return ps[win]

    winner = pick(grid(model), "grid")
    if model != "Const-Rule":
        for step in (0.04, 0.02, 0.01):
            for j in range(len(ids)):
                vs = np.tile(np.array(winner)[ids], (7, 1))
                vs[:, j] = np.clip(vs[0, j] + np.arange(-3, 4) * step, lo[j], hi[j])
                winner = pick([expand(model, x) for x in vs], f"{step}_{j}")
    train = cache[winner]
    yerr = float(train[2 if len(train) == 3 else 4])
    if yerr > y0 + 1.0000001:
        raise ValueError("Final parameter vector violates the yield constraint")
    assert budget == (25 if model == "Const-Rule" else 3 ** len(ids) + 21 * len(ids))
    return dict(
        model=model,
        arm=arm,
        beta=float(beta),
        parameters=winner,
        train_metrics=train.tolist(),
        budget=budget,
        distinct=len(cache),
        n_violations=n_violations,
        n_violations_distinct=n_violations_distinct,
        objective=float(objective(train[None, :], y0, beta)[0]),
        baseline_yield_error=float(y0),
        yield_error_change=yerr - y0,
    )
