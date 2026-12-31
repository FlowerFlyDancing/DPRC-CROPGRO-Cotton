"""Figure 7: replot the frozen treatment and leave-year-out comparisons."""

import csv

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_settings import DATA, FONT, PNG
from plot_settings import OUTPUT as F


def rows(name):
    with (DATA / "summary" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 9.4,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.58,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.6,
        "legend.frameon": False,
        "axes.labelpad": 4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
    }
)
ink = "#252525"
blue = "#136486"
fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(180 / 25.4, 131 / 25.4))
fig.subplots_adjust(left=0.082, right=0.986, top=0.934, bottom=0.162, hspace=0.52, wspace=0.25)
pts = {r["model"]: (float(r["Mean3"]), float(r["root_nRMSE"])) for r in rows("table4")}
assert pts["Const-Rule"] == pts["Pos1-Rule"] and len(pts) == 10
a.set_title("(a)  Aboveground and root prediction errors", loc="left")
a.set(
    xlim=(36.96, 41.53),
    ylim=(23.8, 48.2),
    xlabel="Four-year Mean3 (%)",
    ylabel="2026 root dry mass nRMSE (%)",
    xticks=[37, 38, 39, 40, 41],
    yticks=[24, 28, 32, 36, 40, 44, 48],
)
labelpos = {
    "CROPGRO": (41.23, 43.35),
    "SPE": (38.08, 27.69),
    "Pos2-Rule": (40.15, 45.7),
    "Const-Rule": (38.14, 42),
    "DPRC-Const": (38.08, 38.04),
    "DPRC-Rule": (38.3, 40.0),
    "DPRC-Rule-Sym": (37.15, 35.13),
    "DPRC-Net": (37.15, 30.86),
    "DPRC-PT": (37.72, 25.07),
}
for m, l in labelpos.items():
    x, y = pts[m]
    col = ink if m in ["CROPGRO", "SPE"] else blue
    shape = "s" if m in ["CROPGRO", "SPE"] else "^" if m in ["DPRC-PT", "DPRC-Net"] else "o"
    openmark = m in ["DPRC-Rule-Sym", "SPE", "DPRC-PT"]
    a.plot(
        x,
        y,
        marker=shape,
        mfc="white" if openmark else col,
        mec=col,
        ms=4.0 if shape != "^" else 4.65,
        mew=0.77,
        ls="none",
        zorder=5,
    )
    lab = "Const-Rule / Pos1-Rule" if m == "Const-Rule" else m
    a.annotate(
        lab,
        xy=(x, y),
        xytext=l,
        ha="right" if m in ["CROPGRO", "Pos2-Rule"] else "left",
        va="center",
        fontsize=8.25,
        arrowprops=dict(arrowstyle="-", lw=0.48, color="#535353", shrinkA=1.4, shrinkB=3.2)
        if m not in ["SPE", "Pos2-Rule", "CROPGRO"]
        else None,
    )
Y = [2023, 2024, 2025, 2026]
S = [31, 73, 127, 211, 307]
rr = {
    (r["model"], r["beta"], int(r["seed"]), int(r["held"])): float(r["Mean3"])
    for r in rows("annual_seed")
    if r["seed"]
}
for ax, title, p in zip(
    [b, c, d],
    [
        "(b)  State inputs (11D − 9D)",
        "(c)  Initialization (Pretrained − Random)",
        "(d)  Weather coverage (30 yr − 3 yr)",
    ],
    rows("paired")[:3],
):
    diff = np.array(
        [
            [rr[p["left"], p["beta"], seed, y] - rr[p["right"], p["beta"], seed, y] for seed in S]
            for y in Y
        ]
    )
    diff = np.vstack([diff, diff.mean(axis=0)])
    assert np.allclose(diff[-1], [float(p["seed_" + str(i)]) for i in S]) and np.isclose(
        diff[-1].mean(), float(p["mean_pp"])
    )
    ax.set_title(title, loc="left")
    ax.set_xlim(-0.53, 4.53)
    ax.set_ylim(-1.19, 1.19)
    ax.set_yticks(np.arange(-1, 1.1, 0.5))
    ax.set_xticks([0, 1, 2, 3, 4.08], [str(yr) for yr in Y] + ["4-yr mean"])
    ax.set_ylabel("ΔMean3 (pp)")
    ax.set_xlabel("Held-out year")
    ax.xaxis.set_label_coords(2.03 / 5.06, -0.15)
    ax.axvline(3.5, color=".65", lw=0.5)
    ax.axhline(0, color=".35", lw=0.6, ls=(0, (4, 3)))
    for x, values in zip([0, 1, 2, 3, 4.08], diff):
        off = np.array([-0.175, -0.175, -0.175, -0.175, -0.175])
        for i, v in enumerate(values):
            for k in [0, 0.11, -0.11, 0.22]:
                if all(
                    abs(v - values[j]) > 0.1 or abs(off[j] - (-0.175 + k)) > 0.095 for j in range(i)
                ):
                    off[i] += k
                    break
        off -= (off.max() + off.min()) / 2 + 0.125
        ax.scatter(x + off, values, s=11.6, fc="white", ec=ink, lw=0.65, zorder=3)
        ax.plot(
            x + 0.20, values.mean(), marker="D", ms=4.5, mfc=blue, mec="white", mew=0.38, zorder=5
        )
fig.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            ms=4,
            mfc="white",
            mec=ink,
            mew=0.7,
            label="Paired difference by seed",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="",
            ms=4.5,
            mfc=blue,
            mec="white",
            mew=0.38,
            label="Mean across seeds",
        ),
    ],
    ncol=2,
    loc="lower center",
    bbox_to_anchor=(0.53, 0.002),
    handlelength=1,
    handletextpad=0.45,
    columnspacing=2,
)
pdf = F / "Fig7_ablation.pdf"
fig.savefig(
    pdf,
    metadata={
        "Title": "Model structure, state inputs and encoder pretraining",
        "CreationDate": None,
    },
)
if PNG:
    fig.savefig(pdf.with_suffix(".png"), dpi=600)
plt.close(fig)
