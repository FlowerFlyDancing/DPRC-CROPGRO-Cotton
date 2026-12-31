"""Figure 6 and Figure S2. Draw daily trajectories and sampling-date means."""

from datetime import date

import matplotlib as mpl
import numpy as np
from plot_settings import FONT, PNG
from plot_settings import OUTPUT as F
from seasonal_data import arr, bydate, cases, daily, models, points, write

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
        "legend.borderpad": 0.15,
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
width = 180 / 25.4
styles = [
    ("#111111", "none", 0, "o"),
    ("#252525", (0, (4.7, 2.1)), 1.03, "s"),
    ("#707070", (0, (1.1, 1.55)), 1.03, "^"),
    ("#B24927", (0, (3.3, 1.95)), 1.03, "D"),
    ("#136486", "-", 1.10, "v"),
]


def marker(i, small=False):
    c, ls, lw, m = styles[i]
    return dict(
        marker=m,
        ms=(3.3 if small else 3.75) if m != "D" else 3.45,
        mfc=c if i in (0, 4) else "white",
        mec=c,
        mew=0.7,
        ls="none",
    )


def legend(fig, y, lines=True):
    handles = []
    for i, (c, ls, lw, m) in enumerate(styles):
        kw = dict(ls=ls, lw=lw) if lines and i else marker(i)
        handles.append(Line2D([], [], color=c, label=models[i], **kw))
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.525, y),
        ncol=5,
        columnspacing=2.3 if lines else 3.05,
        handlelength=3 if lines else 1.15,
    )


def save(fig, name, title):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for a in fig.axes:
        labels = [t.get_window_extent(renderer) for t in a.get_xticklabels() if t.get_visible()]
        for t1, t2 in zip(labels, labels[1:]):
            assert t1.x1 < t2.x0
    bb = fig.get_tightbbox(renderer)
    assert min(bb.x0, bb.y0) >= 0 and bb.x1 < fig.get_figwidth() and bb.y1 < fig.get_figheight(), bb
    fig.savefig(
        F / (name + ".pdf"), metadata=dict(Title=title, Creator="Matplotlib", CreationDate=None)
    )
    if PNG:
        fig.savefig(F / (name + ".png"), dpi=600)
    plt.close(fig)


def series(a, c, component, lo, hi, ticks, showx=True, showy=True):
    days, pred = daily[c]
    y = days[0].year
    d, obs = points[c]
    if component is None:
        pred = pred.sum(axis=2)
        obs = obs.sum(axis=1)
    else:
        pred = pred[:, :, component]
        obs = obs[:, component]
    assert min(pred.min(), obs.min()) > lo and max(pred.max(), obs.max()) < hi
    first = next(i for i, val in enumerate(pred[0]) if val > 0)
    last = days.index(date(y, 9, 1))
    for i, (color, ls, lw, _) in enumerate(styles[1:]):
        # Keep the model trajectories continuous between samples.
        a.plot(
            days[first : last + 1],
            pred[i, first : last + 1],
            color=color,
            ls=ls,
            lw=lw,
            zorder=3 if i == 2 else 2.4,
        )
    a.plot(d, obs, **{**marker(0, True), "mec": "white", "mew": 0.37, "ms": 4.05}, zorder=4)
    a.set_xticks([date(y, m, 15) for m in (5, 6, 7, 8)], ["15 May", "15 Jun", "15 Jul", "15 Aug"])
    a.set_xlim(date(y, 5, 4), date(y, 9, 1))
    a.set_ylim(lo, hi)
    a.set_yticks(ticks)
    a.tick_params(labelbottom=showx, labelleft=showy)


def tag(a, s, x=0.045, y=0.96, size=9.5):
    a.text(x, y, s, transform=a.transAxes, ha="left", va="top", fontsize=size, weight="bold")


def fig6():
    fig = plt.figure(figsize=(width, 6.00))
    cols = ["2024_M1", "2024_M5", "26_113_T4", "26_113_T1"]
    legend(fig, 0.975)
    upper = fig.add_gridspec(
        2, 4, left=0.084, right=0.989, top=0.915, bottom=0.448, hspace=0.13, wspace=0.135
    )
    for r in range(2):
        for j, c in enumerate(cols):
            a = fig.add_subplot(upper[r, j])
            if r == 0:
                series(a, c, r, -0.34, 12, [0, 3, 6, 9, 12], False, j == 0)
                a.set_title(str(points[c][0][0].year) + "  " + c.split("_")[-1], pad=5)
            else:
                series(a, c, r, -0.28, 10, [0, 2, 4, 6, 8, 10], True, j == 0)
            tag(a, "(" + chr(97 + r * 4 + j) + ")")
            if j == 0:
                a.set_ylabel(("Leaf" if r == 0 else "Stem") + r" dry mass (t ha$^{-1}$)")
    fig.text(0.536, 0.395, "Date", ha="center", va="center")
    legend(fig, 0.352, False)
    lower = fig.add_gridspec(1, 2, left=0.084, right=0.989, top=0.311, bottom=0.075, wspace=0.11)
    for i, y in enumerate([2024, 2026]):
        a = fig.add_subplot(lower[0, i])
        days = sorted(d for d in bydate if d.startswith(str(y)))
        data = np.array([arr(d).sum(axis=2) for d in days])
        assert data.shape == (5, len(cases[y]), 5)
        assert data.max() < 20
        for j, (color, _, _, _) in enumerate(styles):
            x = np.arange(5) + (j - 2) * 0.142
            vals = data[:, :, j]
            a.vlines(x, vals.min(axis=1), vals.max(axis=1), color=color, lw=0.8, zorder=2)
            a.plot(x, vals.mean(axis=1), **marker(j), zorder=3)
        a.set_xticks(
            range(5), [f"{date.fromisoformat(d).day} {date.fromisoformat(d):%b}" for d in days]
        )
        a.set_ylim(-0.63, 20)
        a.set_yticks([0, 5, 10, 15, 20])
        a.set_xlim(-0.49, 4.49)
        tag(a, f"({chr(105 + i)})  {y}", 0.04)
        if i == 0:
            a.set_ylabel(r"Leaf + stem dry mass (t ha$^{-1}$)")
    fig.text(0.536, 0.017, "Sampling date", ha="center", va="center")
    save(fig, "Fig6_seasonal", "Seasonal leaf and stem dry mass in 2024 and 2026")


def figs2():
    fig = plt.figure(figsize=(width, 7.18))
    g = fig.add_gridspec(
        6, 8, left=0.087, right=0.989, top=0.981, bottom=0.063, wspace=0.42, hspace=0.24
    )
    key = fig.add_subplot(g[3:5, 6:8])
    key.set_axis_off()
    handles = [
        Line2D([], [], color=c, label=models[i], **(dict(ls=ls, lw=lw) if i else marker(i)))
        for i, (c, ls, lw, m) in enumerate(styles)
    ]
    key.legend(
        handles=handles,
        loc="center",
        handlelength=3.1,
        handletextpad=0.75,
        labelspacing=1.3,
        fontsize=9.4,
    )
    limits = {
        2023: (-0.52, 14, [0, 4, 8, 12]),
        2024: (-0.75, 20, [0, 5, 10, 15, 20]),
        2025: (-0.46, 12, [0, 3, 6, 9, 12]),
        2026: (-0.7, 18, [0, 5, 10, 15]),
    }
    rows = [
        cases[2023],
        cases[2024],
        cases[2025][:4],
        cases[2025][4:],
        cases[2026][:3],
        cases[2026][3:],
    ]
    for r, row in enumerate(rows):
        for j, c in enumerate(row):
            y = points[c][0][0].year
            k = 2 * j
            a = fig.add_subplot(g[r, k : k + 2])
            series(a, c, None, *limits[y], r == 5, j == 0)
            tag(a, f"{y}  {c.split('_')[-1]}", x=0.04, y=0.956, size=9.15)
    fig.text(
        0.021, 0.522, r"Leaf + stem dry mass (t ha$^{-1}$)", rotation=90, ha="center", va="center"
    )
    fig.text(0.536, 0.016, "Date", ha="center", va="center")
    save(
        fig,
        "FigS2_seasonal",
        "Seasonal leaf plus stem dry mass across 22 treatment–year combinations",
    )


if __name__ == "__main__":
    write()
    fig6()
    figs2()
