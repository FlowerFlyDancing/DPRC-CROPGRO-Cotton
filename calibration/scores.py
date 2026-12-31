"""Training metrics and aggregation for a simulator callback."""

import numpy as np


def case_metrics(observed, simulated, yield_obs, yield_sim, delta):
    """Return seven scores for a single treatment and year. Match dates before calling."""
    a, b, d = (np.asarray(data, float) for data in (observed, simulated, delta))
    if a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape or len(a) == 0:
        raise ValueError("Expected matched N x 2 leaf and stem observations and predictions")
    if d.ndim != 2 or d.shape[1] != 2 or len(d) < 2:
        raise ValueError("Expected at least two logged daily pairs of residuals")
    if yield_obs <= 0 or np.any(a.mean(0) <= 0) or np.any(a.sum(1) <= 0) or np.any(b.sum(1) <= 0):
        raise ValueError("The yield, mean and share denominators must be positive")
    err = 100 * np.sqrt(((b - a) ** 2).mean(0)) / a.mean(0)
    row = np.array(
        [
            *err,
            err.mean(),
            100 * abs(b[:, 0] / b.sum(1) - a[:, 0] / a.sum(1)).mean(),
            abs(100 * (yield_sim / yield_obs - 1)),
            np.mean(d * d),
            np.mean(np.diff(d, axis=0) ** 2),
        ]
    )
    if not np.isfinite(row).all():
        raise ValueError("Invalid training score")
    return row


def aggregate(candidates, years, held):
    """Reduce [candidate,case,metric] to [candidate,metric] with equal year weights."""
    years = np.asarray(years)
    a = np.asarray(candidates, dtype=float)
    if years.ndim != 1 or years.size == 0 or held in years:
        raise ValueError("Expected a nonempty list of training years only")
    if a.ndim != 3 or a.shape[1:] != (len(years), 7):
        raise ValueError("Expected a batch of seven scores per treatment and year")
    weights = np.array([1 / (len(np.unique(years)) * np.sum(years == y)) for y in years])
    return np.einsum("k,ckm->cm", weights, a)
