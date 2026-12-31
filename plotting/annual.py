"""Reproduce Figs. 4, 5 and S1 for the frozen 22-case, four-fold comparison.
Compare the pooled errors and per-case scores with the archived tables.
"""

import csv
from collections import defaultdict

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_settings import CHECKS as HERE
from plot_settings import DATA as FOLDER
from plot_settings import FONT as TYPE
from plot_settings import OUTPUT as OUT
from plot_settings import PNG

mpl.rcParams.update(
    {
        "font.family": TYPE,
        "font.size": 8.6,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.58,
        "text.color": "black",
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "axes.grid": False,
        "axes.titleweight": "normal",
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 2.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 9.0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.unicode_minus": True,
        "savefig.bbox": None,
    }
)

NAMES = ["CROPGRO", "SPE", "DPRC-Rule", "DPRC-Net"]
KEYS = NAMES.copy()
OTHERS = [a + "-" + b for a in ("Pure", "Res") for b in ("Ridge", "RF", "MLP")]
TRAITS = ["Leaf dry mass", "Stem dry mass", "Seed cotton yield"]
YEARS = np.arange(2023, 2027)
SEEDS = [31, 73, 127, 211, 307]
WIDTH = 180 / 25.4
UNIT = r"(t ha$^{-1}$)"
INK, BLUE = "#252525", "#136486"
GRAY = "#707070"
FIELDS = ("leaf", "stem", "yield")
DASH = (0, (4.2, 2.7))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def collect(directory):
    """Each prediction shares a measured value across models and seed runs."""
    pred = defaultdict(dict)
    obs = {}
    for name, organs in [("mass", FIELDS[:2]), ("harvest", FIELDS[2:])]:
        for archive in [
            directory / (name + ".csv"),
            FOLDER / "external" / ("refit_" + name + ".csv"),
        ]:
            for row in rows(archive):
                mod, seed = row["model"], int(row["seed"])
                if mod not in KEYS + OTHERS:
                    continue
                year, case = int(row["held"]), row["case"]
                for organ in organs:
                    k = (organ, year, case, row.get("date", ""))
                    o, p = float(row[organ + "_obs"]) / 1000, float(row[organ + "_pred"]) / 1000
                    assert np.isfinite(p) and o > 0
                    assert k not in obs or abs(obs[k] - o) < 1e-9
                    assert k not in pred[mod, seed]
                    obs[k] = o
                    pred[mod, seed][k] = p
    labels = {k: sorted(i for i in obs if i[0] == k) for k in FIELDS}
    assert [len(x) for x in labels.values()] == [121, 121, 22]
    for data in pred.values():
        assert data.keys() == obs.keys()
    cases = [(y, c) for _, y, c, _ in labels["yield"]]
    cy = np.array([y for y, c in cases])
    assert [(cy == y).sum() for y in YEARS] == [4, 4, 7, 7]
    assert [sum(i[1] == y for i in labels["leaf"]) for y in YEARS] == [32, 20, 34, 35]
    assert {i[3] for i in labels["leaf"] if i[2] == "2025_T6"}
    assert max(i[3] for i in labels["leaf"] if i[1] == 2024) == "2024-08-20"
    pooled, scores, stats = {}, {}, {}
    table = {r["model"]: r for r in rows(directory / "main22.csv")}
    summary = {r["model"]: r for r in rows(directory / "annual_all.csv")}
    pooled_check = {r["model"]: r for r in rows(directory / "pooled.csv")}
    for mod in KEYS + OTHERS:
        seeds = sorted(s for m, s in pred if m == mod)
        assert seeds == (SEEDS if mod == "DPRC-Net" or mod in OTHERS else [0])
        if mod.endswith("-Ridge"):
            for s in seeds[1:]:
                assert all(abs(pred[mod, s][k] - pred[mod, seeds[0]][k]) < 1e-8 for k in obs)
        by_seed = []
        for seed in seeds:
            # nRMSE uses the observed mean of the corresponding treatment.
            # The harvest target contributes one absolute percentage error per case.
            values = []
            for y, c in cases:
                err = []
                for k in FIELDS:
                    idx = [i for i in labels[k] if i[1:3] == (y, c)]
                    a = np.array([obs[i] for i in idx])
                    b = np.array([pred[mod, seed][i] for i in idx])
                    err.append(100 * np.sqrt(np.mean((b - a) ** 2)) / a.mean())
                values.append(err)
            by_seed.append(values)
        # Shape: seeds x cases x traits. Score first, then average across seeds.
        scores[mod] = np.mean(by_seed, axis=0)
        by_year = np.stack([np.array(by_seed)[:, cy == y, :].mean(axis=1) for y in YEARS], axis=1)
        four = np.mean(by_year, axis=1)
        four = np.column_stack([four, four.mean(axis=1)])
        for j, v in enumerate(("leaf", "stem", "yield_ape", "Mean3")):
            np.testing.assert_allclose(four[:, j].mean(), float(table[mod][v]), atol=1e-8, rtol=0)
            if len(four) > 1:
                np.testing.assert_allclose(
                    four[:, j].std(ddof=1), float(table[mod][v + "_sd"]), atol=1e-8, rtol=0
                )
        if mod not in KEYS:
            continue
        for k in FIELDS:
            idx = labels[k]
            dates = np.array([i[1] for i in idx])
            measured = np.array([obs[i] for i in idx])
            runs = np.array([[pred[mod, s][i] for i in idx] for s in seeds])
            # Section 2.6: summarize pooled errors by run before averaging the metrics.
            rmse = np.sqrt(np.mean((runs - measured) ** 2, axis=1))
            bias = np.array([pbias(measured, v) for v in runs])
            stats[mod, k] = (rmse.mean(), bias.mean())
            pooled[mod, k] = dates, measured, runs.mean(axis=0)
            target = [
                float(pooled_check[mod][k + "_rmse"]) / 1000,
                float(pooled_check[mod][k + "_pbias"]),
            ]
            np.testing.assert_allclose(stats[mod, k], target, atol=1e-8, rtol=0)
    annual = np.array([[scores[mod][cy == y].mean() for y in YEARS] for mod in KEYS + OTHERS])
    for j, mod in enumerate(KEYS + OTHERS):
        np.testing.assert_allclose(
            annual[j], [float(summary[mod][str(y)]) for y in YEARS], atol=1e-8, rtol=0
        )
        d = (scores[mod] - scores["CROPGRO"]).mean(axis=1)
        assert set(summary[mod]["worse_cases"].split()) == {
            c for (_, c), v in zip(cases, d) if v > 0
        }
        assert int(summary[mod]["improved_cases"]) == int((d < 0).sum())
    delta = np.array([(scores[m] - scores["CROPGRO"]).mean(axis=1) for m in KEYS[1:]])
    print("Model                 Mean3       2023       2024       2025       2026")
    for name, v in zip(NAMES + OTHERS, annual):
        print(f"{name:<17}" + "".join(f"{q:11.4f}" for q in [v.mean(), *v]))
    for mod in KEYS:
        print(mod, "PBIAS, %:", [float(round(pbias(*pooled[mod, k][1:]), 4)) for k in FIELDS])
    return pooled, cases, delta, annual, scores, stats


def pbias(a, b):
    return 100 * (b - a).sum() / a.sum()


def export(fig, out, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for it in fig.findobj(mpl.text.Text):
        if it.get_visible() and it.get_text():
            box = it.get_window_extent(r)
            if (
                box.width
                and box.height
                and (
                    box.x0 < -1
                    or box.y0 < -1
                    or box.x1 > fig.bbox.width + 1
                    or box.y1 > fig.bbox.height + 1
                )
            ):
                raise RuntimeError((it.get_text(), box.bounds))
    fig.savefig(
        out / (name + ".pdf"),
        metadata={"Creator": "Python / Matplotlib", "Title": name, "CreationDate": None},
    )
    if PNG:
        fig.savefig(out / (name + ".png"), dpi=600)
    plt.close(fig)


def parity(pooled, stats, out):
    # Same scale on both axes of every panel. Points are neither jittered nor fitted.
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.88), dpi=144)
    fig.subplots_adjust(
        left=0.094, right=0.983, bottom=0.093, top=0.889, wspace=0.118, hspace=0.211
    )
    symbol = [
        ("o", "white", INK, 9.3, 0.59),
        ("s", BLUE, BLUE, 7, 0.39),
        ("^", "white", BLUE, 10.8, 0.63),
        ("v", INK, INK, 9.4, 0.36),
    ]
    scales = [
        ((-0.27, 12.05), [0, 3, 6, 9, 12]),
        ((-0.21, 8.72), [0, 2, 4, 6, 8]),
        ((3, 10.4), [3, 5, 7, 9]),
    ]
    for i, k in enumerate(FIELDS):
        (lo, hi), ticks = scales[i]
        for j, m in enumerate(KEYS):
            a = axes[i, j]
            yr, obs, sim = pooled[m, k]
            assert min(obs.min(), sim.min()) > lo and max(obs.max(), sim.max()) < hi
            a.set(xlim=(lo, hi), ylim=(lo, hi), xticks=ticks, yticks=ticks)
            a.set_aspect("equal", adjustable="box")
            a.plot([lo, hi], [lo, hi], c=GRAY, lw=0.7, linestyle=DASH, zorder=1)
            for y, (mark, fc, ec, size, stroke) in zip(YEARS, symbol):
                use = yr == y
                a.scatter(
                    obs[use],
                    sim[use],
                    s=size,
                    marker=mark,
                    facecolor=fc,
                    edgecolor=ec,
                    lw=stroke,
                    clip_on=False,
                    zorder=3,
                )
            letter = chr(97 + 4 * i + j)
            a.text(
                0.046,
                0.953,
                "(" + letter + ")",
                fontsize=9.2,
                va="top",
                ha="left",
                transform=a.transAxes,
                fontweight="bold",
            )
            rmse, b = stats[m, k]
            a.text(
                0.046,
                0.836,
                rf"RMSE = {rmse:.2f} t ha$^{{-1}}$",
                va="top",
                ha="left",
                fontsize=7.7,
                transform=a.transAxes,
            )
            a.text(
                0.046,
                0.731,
                ("PBIAS = %.2f%%" % b).replace("-", "−"),
                va="top",
                ha="left",
                fontsize=7.7,
                transform=a.transAxes,
            )
            if not i:
                a.set_title(NAMES[j], pad=5.5, fontsize=10.1, fontweight="bold")
            if not j:
                a.set_ylabel(
                    "Predicted " + TRAITS[i].lower() + "\n" + UNIT, fontsize=8.95, labelpad=4
                )
            else:
                a.tick_params(labelleft=False)
    fig.supxlabel("Observed " + UNIT, x=0.54, y=0.017, fontsize=9.8)
    items = [
        Line2D([0], [0], marker=mk, mfc=f, mec=e, mew=w, ms=4.5, ls="none", label=str(y))
        for y, (mk, f, e, s, w) in zip(YEARS, symbol)
    ]
    items += [Line2D([0], [0], color=GRAY, lw=0.75, ls=DASH, label="1:1 line")]
    fig.legend(
        handles=items,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.0),
        ncol=5,
        handlelength=1.7,
        handletextpad=0.35,
        columnspacing=1.7,
    )
    export(fig, out, "Fig5_scatter")


def dot_positions(values, avg, ax):
    """Place close observations side by side within 0.10 year. No vertical jitter."""
    # Coordinates in points so that the spacing reflects printed marker sizes.
    scale = (
        np.abs(ax.transData.transform((1, 1)) - ax.transData.transform((0, 0))) * 72 / ax.figure.dpi
    )
    order = np.argsort(abs(values - avg), kind="stable")
    candidates = np.linspace(-0.10, 0.10, 81)
    coords = np.zeros(len(values))
    seen = []
    for ix in order:
        dx, dy = candidates * scale[0], (values[ix] - avg) * scale[1]
        # The square sits slightly right of the treatment swarm to avoid hiding cases.
        room = (
            np.hypot(np.maximum(np.abs(dx - 0.135 * scale[0]) - 1.92, 0), max(abs(dy) - 1.92, 0))
            - 1.50
        )
        for prev in seen:
            gap = np.hypot(dx - coords[prev] * scale[0], (values[ix] - values[prev]) * scale[1])
            room = np.minimum(room, gap - 3.0)
        idx = np.argmax(np.minimum(room, 0.3) - 0.22 * np.abs(candidates + 0.02))
        coords[ix] = candidates[idx]
        seen.append(ix)
    assert np.max(abs(coords)) <= 0.10
    return coords


def by_year(cases, delta, annual, out):
    fig = plt.figure(figsize=(WIDTH, 4.91), dpi=144)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.092,
        right=0.985,
        top=0.913,
        bottom=0.100,
        hspace=0.39,
        wspace=0.113,
        height_ratios=(1.03, 1.0),
    )
    top = fig.add_subplot(gs[0, :])
    select = KEYS + ["Res-Ridge", "Res-RF"]
    fills = ["white", "#CBCBCB", "#858585", "#323232", "#B1D3E0", BLUE]
    width = 0.116
    for col, (mod, color) in enumerate(zip(select, fills)):
        index = (KEYS + OTHERS).index(mod)
        top.bar(
            YEARS + (col - 2.5) * width,
            annual[index],
            width=width * 0.94,
            facecolor=color,
            edgecolor=INK,
            linewidth=0.49,
            label=(NAMES + OTHERS)[index],
        )
    top.set(
        xticks=YEARS,
        yticks=np.arange(0, 141, 20),
        xlim=(2022.50, 2026.50),
        ylim=(0, 145),
        ylabel="Mean3 (%)",
    )
    top.set_xticklabels(YEARS.astype(str))
    top.set_title("(a)", loc="left", pad=6, fontsize=10, fontweight="bold")
    top.legend(
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.522, 1.01),
        borderaxespad=0.0,
        fontsize=8.6,
        handlelength=1.32,
        handletextpad=0.46,
        columnspacing=1.44,
    )
    yr = np.array([y for y, c in cases])
    axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for r, (a, v) in enumerate(zip(axes, delta)):
        a.axhline(0, color=GRAY, lw=0.68, ls=DASH, zorder=1)
        a.set(xlim=(2022.76, 2026.35), ylim=(-10.25, 5.35), xticks=YEARS, yticks=range(-10, 6, 2))
        a.set_xticklabels(YEARS.astype(str))
        a.set_title(
            f"({chr(98 + r)})  {NAMES[r + 1]}", fontsize=9.5, pad=5.2, loc="left", fontweight="bold"
        )
        if r:
            a.tick_params(labelleft=False)
        means = annual[r + 1] - annual[0]
        for y, mu in zip(YEARS, means):
            sv = v[yr == y]
            np.testing.assert_allclose(sv.mean(), mu, atol=1e-10)
            pos = y + dot_positions(sv, mu, a)
            a.scatter(
                pos, sv, marker="o", s=5.95, facecolors="white", edgecolors=INK, lw=0.5, zorder=4
            )
        a.plot(
            YEARS + 0.135,
            means,
            color=BLUE,
            lw=0.94,
            marker="s",
            mec=BLUE,
            mew=0.35,
            ms=3.55,
            zorder=3,
        )
    axes[0].set_ylabel(r"$\Delta$Mean3 (percentage points)", labelpad=4.0, fontsize=8.9)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                mfc="white",
                mec=INK,
                mew=0.6,
                ms=3.55,
                label="Individual treatment",
            ),
            Line2D([], [], color=BLUE, lw=1.05, marker="s", ms=3.9, label="Annual mean"),
        ],
        bbox_to_anchor=(0.538, 0.531),
        loc="upper center",
        ncol=2,
        handlelength=1.65,
        handletextpad=0.55,
        fontsize=8.6,
        columnspacing=1.8,
    )
    fig.supxlabel("Held-out year", x=0.538, y=0.016, fontsize=9.5)
    export(fig, out, "Fig4_annual")


def residuals(pooled, out):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(WIDTH, 2.03), dpi=144)
    fig.subplots_adjust(left=0.139, right=0.986, bottom=0.256, top=0.826, wspace=0.115)
    for j, (k, a) in enumerate(zip(FIELDS, axes)):
        x = [pooled[m, k][2] - pooled[m, k][1] for m in KEYS]
        a.set_title(
            f"({chr(97 + j)})  {TRAITS[j]}", loc="left", fontsize=9.5, pad=6, fontweight="bold"
        )
        a.axvline(0, color=GRAY, ls=DASH, lw=0.72, zorder=0)
        a.boxplot(
            x,
            orientation="horizontal",
            positions=[4, 3, 2, 1],
            widths=0.52,
            whis=1.5,
            patch_artist=True,
            boxprops=dict(linewidth=0.75, facecolor="white", edgecolor=INK),
            whiskerprops=dict(color=INK, lw=0.65),
            capprops=dict(color=INK, lw=0.65),
            medianprops=dict(color=BLUE, lw=1.55),
            flierprops=dict(markeredgecolor=INK, marker="o", mfc="white", mew=0.57, ms=2.65),
            manage_ticks=False,
            showfliers=True,
        )
        limits = [(-9.4, 2.3), (-6, 2.3), (-5, 4.25)][j]
        ticks = [[-8, -6, -4, -2, 0, 2], [-6, -4, -2, 0, 2], [-4, -2, 0, 2, 4]][j]
        assert all(np.min(z) > limits[0] and np.max(z) < limits[1] for z in x)
        a.set(xlim=limits, xticks=ticks, yticks=[4, 3, 2, 1], yticklabels=NAMES, ylim=(0.4, 4.6))
        a.tick_params(axis="y", length=0, pad=4)
    fig.supxlabel("Prediction − observation " + UNIT, x=0.56, y=0.023, fontsize=9.5)
    export(fig, out, "FigS1_boxplot")


if __name__ == "__main__":
    pooled, cases, delta, annual, scores, stats = collect(FOLDER / "summary")
    with (HERE / "scatter_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "trait", "n", "RMSE_t_ha", "PBIAS_pct"])
        for key, name in zip(KEYS, NAMES):
            for k in FIELDS:
                writer.writerow(
                    [name, k, len(pooled[key, k][0]), *[f"{x:.8f}" for x in stats[key, k]]]
                )
    parity(pooled, stats, OUT)
    by_year(cases, delta, annual, OUT)
    residuals(pooled, OUT)
    # Keep the comparison of all ten models as numeric data, outside the figures.
    with (HERE / "annual_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                *[f"Mean3_{y}_pct" for y in YEARS],
                "Mean3_four_year_pct",
                "lower_than_CROPGRO",
                "total_cases",
            ]
        )
        for mod, label, values in zip(KEYS + OTHERS, NAMES + OTHERS, annual):
            count = int(np.sum((scores[mod] - scores["CROPGRO"]).mean(axis=1) < 0))
            writer.writerow(
                [
                    label,
                    *[f"{x:.6f}" for x in values],
                    f"{values.mean():.6f}",
                    count if mod != "CROPGRO" else "",
                    len(cases),
                ]
            )

    with (HERE / "delta_by_case.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["held", "case", *KEYS[1:]])
        for (y, c), v in zip(cases, delta.T):
            writer.writerow([y, c, *v])
    with (HERE / "pooled_audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "trait",
                "held",
                "n",
                "obs_above_4",
                "max_pred_at_obs_above_4",
                "prediction_too_low",
                "median_pred_minus_obs",
            ]
        )
        for m in KEYS:
            for k in FIELDS:
                years, o, p = pooled[m, k]
                for y in YEARS:
                    use = years == y
                    high = use & (o > 4)
                    writer.writerow(
                        [
                            m,
                            k,
                            y,
                            use.sum(),
                            high.sum(),
                            max(p[high], default=""),
                            sum(p[use] < o[use]),
                            np.median(p[use] - o[use]),
                        ]
                    )
