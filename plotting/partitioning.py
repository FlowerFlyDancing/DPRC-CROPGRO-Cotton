"""Matplotlib journal plots from the frozen Refit22 runs. No fitting."""

import csv
from collections import defaultdict
from datetime import date, timedelta

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_settings import DATA, FONT, PNG
from plot_settings import OUTPUT as F

D = DATA / "diagnostics"


def get(name):
    with (D / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def vec(rows, col):
    return np.asarray([float(r[col]) for r in rows])


font = FONT
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 9.4,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.58,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.unicode_minus": True,
        "legend.fontsize": 8.6,
        "legend.frameon": False,
        "legend.handlelength": 2.5,
        "legend.handletextpad": 0.55,
        "legend.borderaxespad": 0.25,
        "legend.labelspacing": 0.28,
        "axes.labelpad": 4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt",
        "path.simplify": False,
    }
)
ink = "#252525"
net = "#136486"
brown = "#B24927"
spe = "#707070"
gray = "#414141"
band = "#DCEAF0"
width = 180 / 25.4


def save(fig, n, title):
    assert abs(fig.get_figwidth() - width) < 0.0001
    fig.savefig(
        F / (n + ".pdf"), metadata=dict(Title=title, Creator="Matplotlib", CreationDate=None)
    )
    if PNG:
        fig.savefig(F / (n + ".png"), dpi=600)
    plt.close(fig)


def fig9():
    runs = get("flux_daily_cases")
    assert len(runs) == 154 * 112
    # The stage column marks the end of stage 1 at R1 and of stage 2 at R5.
    t0 = date(2026, 5, 8)
    d = [t0 + timedelta(i) for i in range(112)]
    R1, R5 = date(2026, 6, 28), date(2026, 7, 17)
    groups = defaultdict(list)
    for r in runs:
        groups[(r["model"], r["beta"], r["seed"], r["case"])].append(r)
    assert len(groups) == 154
    for rows in groups.values():
        assert [r["date"] for r in rows] == [v.isoformat() for v in d]
        assert [int(r["stage"]) for r in rows] == [1 + (v > R1) + (v > R5) for v in d]

    def data(b, m, key):
        av = defaultdict(list)
        for (name, beta, seed, case), v in groups.items():
            if name == m and beta in ("", b):
                av[seed].append(vec(v, key))
        assert all(len(v) == 7 for v in av.values()) and len(av) == (5 if m == "DPRC-Net" else 1)
        return np.array([np.mean(a, axis=0) for a in av.values()])

    fig, ax = plt.subplots(3, 2, figsize=(width, 5.85), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.092, right=0.987, bottom=0.092, top=0.882, hspace=0.17, wspace=0.105)
    styles = {
        "CROPGRO": (ink, (0, (4.7, 2.1)), 1.03),
        "SPE": (spe, (0, (1.1, 1.55)), 1.03),
        "DPRC-Rule": (brown, (0, (3.3, 1.95)), 1.03),
        "DPRC-Net": (net, "-", 1.10),
    }
    for j, b in enumerate(["0", "0.5"]):
        ax[0, j].set_title(r"$\beta = " + ("0" if j == 0 else "0.50") + "$", fontsize=11, pad=6)
        for i, a in enumerate(ax[:, j]):
            a.set_xlim(d[0] - timedelta(days=1), d[-1] + timedelta(days=1))
            a.set_ylim(*[(-6.3, 15.6), (-1.5, 92), (-0.075, 0.287)][i])
            a.set_yticks(
                [
                    [-6, -3, 0, 3, 6, 9, 12],
                    [0, 20, 40, 60, 80],
                    [-0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25],
                ][i]
            )
            a.text(
                0.026,
                0.93,
                "(" + chr(97 + i * 2 + j) + ")",
                va="top",
                ha="left",
                transform=a.transAxes,
                weight="bold",
                fontsize=9.8,
            )
            for day, tag in [(R1, "R1"), (R5, "R5")]:
                a.axvline(
                    day,
                    color="#777777",
                    lw=0.65,
                    ls=(0, (2.5, 2.6)),
                    zorder=0.8,
                    ymax=0.87 if i == 0 else 1,
                )
                if i == 0:
                    a.text(day, 15.28, tag, ha="center", va="top", fontsize=8.5)
            if i == 0:
                a.axhline(0, color="#B9B9B9", lw=0.5, zorder=0.5)
            if i == 2:
                a.axhline(0, color=brown, lw=0.85, ls=(0, (3.3, 1.95)), zorder=1)
            key = ("d1_pp", "root_pct", "root_kg_ha")[i]
            for m, (color, ls, lw) in styles.items():
                if i == 0 and m in ("CROPGRO", "SPE"):
                    continue
                if i == 2 and m in ("CROPGRO", "DPRC-Rule"):
                    continue
                q = data(b, m, key)
                if i == 2:
                    q = (q - data(b, "DPRC-Rule", key)) / 1000
                if m == "DPRC-Net":
                    a.fill_between(d, q.min(0), q.max(0), color=band, edgecolor="none", zorder=0.6)
                a.plot(
                    d,
                    q.mean(0),
                    drawstyle="steps-post" if i == 0 and m == "DPRC-Rule" else "default",
                    color=color,
                    ls=ls,
                    lw=lw,
                    label=m,
                    zorder=3 if m == "DPRC-Rule" else 2.4,
                )
            assert q.max() < a.get_ylim()[1] and q.min() > a.get_ylim()[0]
        ax[2, j].set_xticks(
            [date(2026, i, 15) for i in (5, 6, 7, 8)], ["15 May", "15 Jun", "15 Jul", "15 Aug"]
        )
        ax[2, j].set_xlabel("Date (2026)")
    for a, l in zip(
        ax[:, 0], [r"$\delta_1$ (pp)", "Root share (%)", r"$\Delta$ root dry mass (t ha$^{-1}$)"]
    ):
        a.set_ylabel(l)
    handles = [Line2D([], [], color=c, ls=l, lw=w) for c, l, w in styles.values()] + [
        Patch(fc=band, ec="none")
    ]
    fig.legend(
        handles,
        [*styles, "DPRC-Net seed range"],
        loc="upper center",
        bbox_to_anchor=(0.534, 0.997),
        ncol=5,
        columnspacing=1.55,
        fontsize=9,
    )
    save(
        fig,
        "Fig9_partitioning",
        "Daily root allocation and root dry mass relative to DPRC-Rule in 2026",
    )


def fig10():
    p = get("profile")

    def pick(yr, m="DPRC-Rule"):
        v = [r for r in p if int(r["held"]) == yr and r["model"] == m and r["beta"] == "0"]
        assert list(vec(v, "delta1_pp")) == list(range(13)) and all(r["feasible"] == "1" for r in v)
        return v

    fig, ax = plt.subplots(2, 2, figsize=(width, 5.22))
    fig.subplots_adjust(left=0.092, right=0.985, bottom=0.098, top=0.941, hspace=0.47, wspace=0.235)
    X = np.arange(13)

    def points(a, v, label, color, marker, ls="-", fill=False):
        a.plot(
            X,
            v,
            lw=0.95,
            label=label,
            marker=marker,
            ms=3.6,
            mew=0.82,
            color=color,
            mfc=color if fill else "white",
            ls=ls,
        )

    for a, t in zip(
        ax.flat,
        [
            "(a)  Training, 2026 held out",
            "(b)  Root evaluation, 2026 T1–T7",
            "(c)  Training by held-out year",
            "(d)  Yield weighting, 2026 held out",
        ],
    ):
        a.set_title(t, loc="left", pad=7)
        a.set_xticks(X)
        a.set_xlim(-0.27, 12.32)
        a.set_xlabel(r"First-stage $\delta_1$ (pp)")
    a, b, c, e = ax.flat
    fitted = []
    for model, color, symbol, ls in [
        ("DPRC-Rule", brown, "o", "-"),
        ("DPRC-Const", gray, "s", (0, (4, 2.5))),
    ]:
        r = pick(2026, model)
        ix = next(i for i, v in enumerate(r) if v["frozen"] == "1")
        for aa, name in [(a, "objective"), (b, "root5")]:
            v = vec(r, name)
            points(aa, v, model, color, symbol, ls)
            aa.plot(ix, v[ix], marker=symbol, mec=color, mfc=color, mew=0.8, ms=5.4, zorder=4)
        fitted.append(Line2D([], [], marker=symbol, mfc=color, mec=color, ls="none", ms=4.8))
    a.set_ylabel(r"Training objective ($\beta=0$)")
    a.set_ylim(40.98, 42.43)
    a.set_yticks(np.arange(41, 42.41, 0.2))
    b.set_ylabel("Root dry mass nRMSE (%)")
    b.set_ylim(24, 44.3)
    b.set_yticks(range(24, 45, 4))
    for aa, loc in ((a, "upper right"), (b, "upper left")):
        hh, ll = aa.get_legend_handles_labels()
        aa.legend(
            [*hh, tuple(fitted)],
            [*ll, "Fitted values"],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.12)},
            loc=loc,
            handlelength=2.4,
        )
    for yy, color, symbol, ls in [
        (2023, ink, "D", (0, (5, 2, 1, 2))),
        (2024, spe, "s", (0, (3.5, 2.2))),
        (2025, net, "^", "-"),
        (2026, brown, "o", "-"),
    ]:
        points(c, vec(pick(yy), "change_vs_frozen"), str(yy), color, symbol, ls, yy == 2026)
    c.set_ylabel("Change from fitted objective (pp)")
    c.legend(loc="upper right", ncol=2, columnspacing=0.9)
    c.set_ylim(-0.16, 3.94)
    c.set_yticks([0, 1, 2, 3])
    r = pick(2026)
    e.axhline(0, lw=0.65, ls=(0, (2.5, 2.5)), color="#888888")
    for bb, col, mark, ls in [(0, brown, "o", "-"), (0.5, net, "^", (0, (4, 1.9)))]:
        v = vec(r, "E") + bb * vec(r, "train_yield")
        assert np.argmin(v) == (8 if bb else 11)
        points(e, v - v[7], r"$\beta=" + ("0" if bb == 0 else "0.50") + "$", col, mark, ls, bb == 0)
    e.set_ylabel("Change in objective (pp)")
    e.legend(loc="upper right", fontsize=9)
    e.set_ylim(-0.455, 1.0)
    e.set_yticks(np.arange(-0.4, 1.01, 0.2))
    save(
        fig,
        "Fig10_substitution",
        "Sensitivity of training objective and held-out root dry mass error to first-stage allocation",
    )


if __name__ == "__main__":
    fig9()
    fig10()
