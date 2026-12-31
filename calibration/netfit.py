"""Two-phase CMA-ES for fitting the allocation network with a simulator callback."""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (31, 73, 127, 211, 307)
ARMS = ("Net", "Rand", "W1", "PT", "A360", "A3000", "A10000", "B10000")


def cma(init, seed, objective, gens):
    # Full-covariance (mu/mu_w, lambda) CMA-ES with cumulative step-size adaptation.
    n = len(init)
    rng = np.random.default_rng(seed)
    m = init.copy()
    lam = 24
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    eff = 1 / (w @ w)
    cc = (4 + eff / n) / (n + 4 + 2 * eff / n)
    cs = (eff + 2) / (n + eff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + eff)
    cmu = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((n + 2) ** 2 + eff))
    damp = 1 + 2 * max(0, np.sqrt((eff - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    C = np.eye(n)
    pc = np.zeros(n)
    ps = pc.copy()
    sigma = 0.25
    best = init.copy()
    bv = objective([best])[0]
    start = 0
    for g in range(start, gens):
        vals, U = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(vals, 1e-14))
        Z = rng.normal(size=(lam, n))
        Y = (Z * D) @ U.T
        X = m + sigma * Y
        loss = np.asarray(objective(X))
        ids = np.argsort(loss)[:mu]
        if loss[ids[0]] < bv:
            best = X[ids[0]].copy()
            bv = loss[ids[0]]
        ym = w @ Y[ids]
        m += sigma * ym
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * eff) * (U @ ((U.T @ ym) / D))
        length = np.linalg.norm(ps)
        h = float(length / (np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) * chi) < 1.4 + 2 / (n + 1))
        pc = (1 - cc) * pc + h * np.sqrt(cc * (2 - cc) * eff) * ym
        C = (
            (1 - c1 - cmu + c1 * (1 - h) * cc * (2 - cc)) * C
            + c1 * np.outer(pc, pc)
            + cmu * (Y[ids].T * w) @ Y[ids]
        )
        C = (C + C.T) * 0.5
        sigma *= np.exp(cs / damp * (length / chi - 1))

    return best


def load_initial(variant, held, seed):
    """Return concatenated means and SDs, initial encoder and training years."""
    years = (2023, 2024, 2025) if variant.startswith(("A", "B")) else (2023, 2024, 2025, 2026)
    key = f"{variant}_{held}_{seed}"
    if variant not in ARMS or held not in years or seed not in SEEDS:
        raise ValueError(f"Unknown initialization {key}")
    d = 11 if variant in ("Net", "Rand", "W1") else 9
    with np.load(HERE / "initial.npz", allow_pickle=False) as z:
        v = z[key]
    if (
        v.dtype != np.dtype("<f8")
        or v.shape != (2 * d + 8 * (d + 1),)
        or not np.isfinite(v).all()
        or not np.all(v[d : 2 * d] > 0)
    ):
        raise ValueError(f"Invalid normalization or encoder {key}")
    return v[: 2 * d], v[2 * d :], {"width": d, "train": [y for y in years if y != held]}


def cfg(norm, theta, pad9=False):
    d = len(norm) // 2
    assert d in (9, 11) and len(theta) == 8 * (d + 1) + 18
    if d == 11 or pad9:
        mu, sd, weights = np.zeros(13), np.ones(13), np.zeros((8, 13))
        mu[:d], sd[:d] = norm[:d], norm[d:]
        weights[:, :d] = theta[: 8 * d].reshape(8, d)
        payload = np.concatenate((mu, sd, weights.ravel(), theta[8 * d :]))
    else:
        payload = np.concatenate((norm, theta))
    return "0 0 0 0 0 0\n1 0\n" + " ".join("%.17g" % x for x in payload) + "\n"


def objective(a, base, beta):
    ex = np.maximum(0, a[:, 4] - base[4] - 1)
    score = (
        a[:, 2]
        + 10 * ex**2
        + 2 * (100 * a[:, -2] + 500 * a[:, -1])
        + np.where(ex > 1e-9, 10000 + ex, 0)
    )
    return score + beta * a[:, 4]


def run(variant, held, seed, beta, evaluate, *, pad9=False):
    held, seed, beta = int(held), int(seed), float(beta)
    assert beta in (
        (0, 0.25, 0.50) if variant == "Net" else ((0.50,) if variant in ("Rand", "W1") else (0.0,))
    )
    norm, w, info = load_initial(variant, held, seed)

    def avg(configs):
        y = np.asarray(evaluate(configs), dtype=float)
        if y.ndim != 2 or y.shape[0] != len(configs) or y.shape[1] != 7 or not np.isfinite(y).all():
            raise ValueError(f"Expected {len(configs)} finite 7-column rows, got {y.shape}")
        return y

    base = avg(["0 0 0 0 0 0\n0 0\n"])[0]
    assert abs((base[0] + base[1]) / 2 - base[2]) < 1.0e-7

    def config(t):
        return cfg(norm, t, pad9)

    np.testing.assert_allclose(avg([config(np.r_[w, np.zeros(18)])])[0], base, atol=1e-7, rtol=0)

    def fit(n, transform, gens):
        def score(pop):
            a = avg([config(transform(x)) for x in pop])
            return objective(a, base, beta)

        return cma(np.zeros(n), seed, score, gens)

    h = fit(18, lambda x: np.r_[w, x], 80)
    origin = np.r_[w, h]
    scale = (0.08 / 0.25) * np.r_[np.full(len(w), 0.2), np.ones(18)]
    z = fit(len(origin), lambda x: origin + scale * x, 120)
    final = origin + scale * z
    conf = config(final)
    vv = avg([conf])[0]
    assert vv[4] <= base[4] + 1 + 1.0e-7 and np.isfinite(vv).all()
    return dict(
        name=variant,
        held=held,
        seed=seed,
        lambda_y=beta,
        alpha=2,
        cfg=conf,
        train_years=info["train"],
        base=base.tolist(),
        training_year_weighted=vv.tolist(),
        free_parameters=final.tolist(),
        trainable=len(final),
        population=24,
        steps=[80, 120],
        idx=list(range(info["width"])),
        yield_constraint_margin_pp=float(base[4] + 1 - vv[4]),
        loss=float(objective(vv[None, :], base, beta)[0]),
    )
