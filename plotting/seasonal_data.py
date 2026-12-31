"""Reproduce Section 3.2 from the 22-case frozen trials. Units t ha^-1 throughout."""

import csv
import gzip
import json
from collections import defaultdict
from datetime import date, datetime

import numpy as np
from plot_settings import CHECKS as H
from plot_settings import DATA

models = ["Observed", "CROPGRO", "SPE", "DPRC-Rule", "DPRC-Net"]
cases = {
    2023: ["2023_" + s for s in ["CK", "W90", "W85", "W80"]],
    2024: ["2024_M" + str(i) for i in [1, 3, 4, 5]],
    2025: ["2025_CK"] + ["2025_T" + str(i) for i in range(1, 7)],
    2026: ["26_113_T" + str(i) for i in range(1, 8)],
}
seeds = [31, 73, 127, 211, 307]
tags = [("CROPGRO", 0, "CROPGRO_0"), ("SPE", 0, "SPE_0.5"), ("DPRC-Rule", 0, "DPRC-Rule_0.5")] + [
    ("DPRC-Net", s, "Net_0.5_" + str(s)) for s in seeds
]


def rows(path):
    with (DATA / path).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def held(y, tag):
    with gzip.open(DATA / "held" / str(y) / (tag + ".json.gz"), "rt", encoding="utf-8") as fp:
        return json.load(fp)


samples = {r["case"]: r for r in rows("field/samples.csv")}
assert set(samples) == set(sum(cases.values(), []))
obs = {
    (r["case"], r["date"]): [float(r[t + "_kg_ha"]) for t in ("leaf", "stem")]
    for r in rows("field/observations.csv")
    if r["leaf_kg_ha"]
}
mass = {(r["case"], r["date"], r["model"], int(r["seed"])): r for r in rows("summary/mass.csv")}
assert len(obs) == 121 and len(mass) == 121 * 8
daily, points, bydate = {}, {}, defaultdict(dict)
for y, names in cases.items():
    runs = [held(y, tag) for _, _, tag in tags]
    for c in names:
        keys = sorted(runs[0][c][0])
        days = [datetime.strptime(k, "%Y%j").date() for k in keys]
        assert (days[-1] - days[0]).days + 1 == len(days)
        assert all(sorted(r[c][0]) == keys for r in runs)
        pred = np.array([[r[c][0][k][:2] for k in keys] for r in runs], float)
        pred = np.concatenate((pred[:3], pred[3:].mean(axis=0, keepdims=True)), axis=0)
        daily[c] = (days, pred / 1000)
        dates = samples[c]["dates"].split()
        assert len(dates) == int(samples[c]["n"])
        for d in dates:
            k = date.fromisoformat(d).strftime("%Y%j")
            for (model, s, tag), run in zip(tags, runs):
                ref = mass[c, d, model, s]
                np.testing.assert_allclose(
                    [float(ref[t + "_pred"]) for t in ["leaf", "stem"]],
                    run[c][0][k][:2],
                    rtol=0,
                    atol=1e-8,
                )
                np.testing.assert_allclose(
                    [float(ref[t + "_obs"]) for t in ["leaf", "stem"]], obs[c, d], rtol=0, atol=1e-8
                )
            bydate[d][c] = np.vstack([obs[c, d], pred[:, keys.index(k)]]) / 1000
        points[c] = (
            [date.fromisoformat(d) for d in dates],
            np.array([obs[c, d] for d in dates]) / 1000,
        )
assert len(bydate["2024-08-20"]) == 4 and "2024-08-02" not in bydate
assert set(bydate["2025-07-18"]) == set(cases[2025][1:])
assert set(bydate["2025-07-17"]) == set(bydate["2025-07-03"]) == {"2025_CK"}


def arr(d):
    return np.array(list(bydate[d].values()))


def avg(d):
    return arr(d).sum(axis=2).mean(axis=0)


def spread(d):
    return np.ptp(arr(d).sum(axis=2), axis=0)


def gaps(d):
    return avg(d)[0] - avg(d)


def write():
    fields = [
        "date",
        "n_cases",
        "model",
        "leaf_mean",
        "stem_mean",
        "total_mean",
        "total_range",
        "total_min",
        "total_max",
        "total_shortfall",
    ]
    with (H / "sampling_dates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for d in sorted(bydate):
            x = arr(d)
            for i, m in enumerate(models):
                total = x[:, i].sum(axis=1)
                w.writerow(
                    [
                        d,
                        len(x),
                        m,
                        *x[:, i].mean(axis=0),
                        total.mean(),
                        np.ptp(total),
                        total.min(),
                        total.max(),
                        gaps(d)[i],
                    ]
                )
    with (H / "sampling_cases.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "case", "model", "leaf", "stem", "total"])
        for d in sorted(bydate):
            for c, x in bydate[d].items():
                for i, m in enumerate(models):
                    w.writerow([d, c, m, *x[i], sum(x[i])])


if __name__ == "__main__":
    write()
