"""Fig. 8, Fig. S3 and independent checks of Table 5, 22-case LOYO, 2026 holdout.
No fitting or parameter selection. Data are in kg/ha; convert to t/ha for display.
"""

import csv
from collections import defaultdict
from datetime import date

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from plot_settings import CHECKS as H
from plot_settings import DATA as D
from plot_settings import FONT, PNG
from plot_settings import OUTPUT as F

R = D / "root"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(name, rows):
    with (H / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


t7 = [f"26_113_T{i}" for i in range(1, 8)]
ck = ["26_113_CK"]
cvid = ["51", "63", "118"]
cv = [f"26_{c}_{t}" for c in cvid for t in ("CK", "T5")]
names = ["Lumian 51", "Lumian 63", "Zhongmian 118"]
groups = {
    "T1-T7": t7,
    "113-CK": ck,
    "Cross-6": cv,
    **{f"CV-{c}": cv[i * 2 : i * 2 + 2] for i, c in enumerate(cvid)},
}
cases = t7 + ck + cv
M = ["CROPGRO", "SPE", "DPRC-Rule", "DPRC-Net"]
seeds = {m: [0] if m != M[-1] else [31, 73, 127, 211, 307] for m in M}


def load(path):
    runs = defaultdict(list)
    for r in read(path):
        m = r["model"]
        if m in M and r["beta"] == ("" if m == M[0] else "0.5"):
            runs[(m, int(r["seed"]), r["case"])].append(r)
    assert len(runs) == 8 * 14
    return runs


def vals(rows, col):
    return np.array([float(r[col]) for r in rows])


def dates(rows):
    return [date.fromisoformat(r["date"]) for r in rows]


def vec(rows, suff):
    return np.array([vals(rows, organ + "_" + suff) for organ in ["leaf", "stem", "root"]])


def d(m, day):
    return date(2026, m, day)


sample_dates = [d(6, 6), d(6, 24), d(7, 17), d(8, 1), d(8, 27)]
pr = load(R / "paired.csv")
daily = load(R / "daily.csv")
obs, sim = {}, {}
stats = {}
for c in cases:
    obs[c] = vec(pr[M[0], 0, c], "obs")
    for m in M:
        preds = []
        for s in seeds[m]:
            k = (m, s, c)
            rows = pr[k]
            assert dates(rows) == sample_dates
            assert np.array_equal(obs[c], vec(rows, "obs"))
            day = dates(daily[k])
            pred = vec(rows, "pred")
            assert np.array_equal(
                pred, vec(daily[k], "pred")[:, [day.index(t) for t in sample_dates]]
            )
            assert (
                len(set(r["yield_obs"] for r in rows))
                == len(set(r["yield_pred"] for r in rows))
                == 1
            )
            nr = np.sqrt(np.mean((pred - obs[c]) ** 2, axis=1)) / obs[c].mean(axis=1) * 100
            yo = rows[0]["yield_obs"]
            stats[k] = dict(
                leaf=nr[0],
                stem=nr[1],
                root=nr[2],
                yield_error=abs(float(rows[0]["yield_pred"]) / float(yo) - 1) * 100
                if yo
                else np.nan,
            )
            preds.append(vals(daily[k], "root_pred"))
        sim[m, c] = np.mean(preds, axis=0)
day0 = dates(daily[M[0], 0, ck[0]])
assert all(dates(r) == day0 for r in daily.values())
assert all((t1 - t0).days == 1 for t0, t1 in zip(day0, day0[1:]))
for m in M:
    for t in (0, 1):
        assert all(np.array_equal(sim[m, c], sim[m, cv[t]]) for c in cv[t::2])


def rooterr(m, c):
    return np.array([stats[m, s, c]["root"] for s in seeds[m]])


def pbias(m, s, cset):
    measured = np.array([obs[c][2] for c in cset])
    predicted = np.array([vals(pr[m, s, c], "root_pred") for c in cset])
    return (predicted - measured).sum() / measured.sum() * 100


def check(a, b):
    assert abs(a - float(b)) < 1e-8, (a, b)


def summarize():
    lookup = {(r["model"], r["cohort"]): r for r in read(D / "summary/table5.csv")}
    pooled = {
        (r["model"], r["group"]): r
        for r in read(D / "summary/root_pooled.csv")
        if r["dates"] == "5" and r["beta"] in ("", "0.5")
    }
    seeddict = {
        (r["model"], int(r["seed"]), r["case"]): r
        for r in read(R / "case_seed.csv")
        if r["dates"] == "5" and r["beta"] in ("", "0.5")
    }
    for k, record in stats.items():
        check(record["root"], seeddict[k]["root"])
    metrics = []
    for g, cs in groups.items():
        metrics_in = (
            ["leaf", "stem", "yield_error", "mean3", "root", "root_pbias"]
            if g == "T1-T7"
            else (
                ["leaf", "stem", "yield_error", "root"]
                if g == "113-CK"
                else (
                    ["leaf", "stem", "yield_error", "root", "root_pbias"]
                    if g == "Cross-6"
                    else ["root"]
                )
            )
        )
        for measure in metrics_in:
            row = {"cohort": g, "metric": measure}
            for m in M:
                avg = []
                for s in seeds[m]:
                    if measure == "root_pbias":
                        avg.append(pbias(m, s, cs))
                    elif measure == "mean3":
                        avg.append(
                            np.mean(
                                [
                                    stats[m, s, c][metric]
                                    for c in cs
                                    for metric in ["leaf", "stem", "yield_error"]
                                ]
                            )
                        )
                    else:
                        avg.append(np.nanmean([stats[m, s, c][measure] for c in cs]))
                row[m] = np.mean(avg)
                if m == M[-1]:
                    row[m + "_sd"] = np.std(avg, ddof=1)
                if measure == "root_pbias":
                    check(row[m], pooled[m, g]["pooled_PBIAS"])
                else:
                    check(row[m], lookup[m, g][measure])
                    if m == M[-1]:
                        check(row[m + "_sd"], lookup[m, g][measure + "_sd"])
                if measure == "root" and m == M[-1]:
                    print(g, "per-seed root", np.round(avg, 4))
            print(g, measure, *[round(v, 5) for v in list(row.values())[2:]])
            metrics.append(row)
    assert len(metrics) * 4 == 72
    write("table5_check.csv", metrics)
    rows = []
    for c in cases:
        errs = [rooterr(m, c).mean() for m in M]
        print(c, "nRMSE", np.round(errs, 5), "Net - Rule", round(errs[-1] - errs[2], 5))
        rows.append(
            {
                "case": c,
                **dict(zip(M, errs)),
                **{f"Net-{s}": v for s, v in zip(seeds[M[-1]], rooterr(M[-1], c))},
            }
        )
    write("by_case_check.csv", rows)
    rows = []
    for g, cs in (("T1-T7", t7), ("Cross-6", cv), *((c, [c]) for c in cases)):
        for i, t in enumerate(sample_dates):
            measured = np.array([obs[c][2, i] for c in cs]) / 1000
            pred = [np.mean([sim[m, c][day0.index(t)] for c in cs]) / 1000 for m in M]
            rows.append(
                dict(
                    group=g,
                    date=t,
                    observed=measured.mean(),
                    minimum=measured.min(),
                    maximum=measured.max(),
                    **dict(zip(M, pred)),
                )
            )
            if g in ("T1-T7", "Cross-6") or (g in (t7[4], t7[6]) and i == 3):
                print(g, t, "obs", round(measured.mean(), 6), "pred", np.round(pred, 6))
    write("dates_check.csv", rows)


font = FONT
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 9.4,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.58,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 2.6,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.unicode_minus": True,
        "legend.fontsize": 9.3,
        "legend.frameon": False,
        "legend.handlelength": 2.8,
        "legend.handletextpad": 0.58,
        "legend.borderaxespad": 0.25,
        "legend.labelspacing": 0.28,
        "axes.labelpad": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 9.85,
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
black = "#141414"
width = 180 / 25.4
styles = {
    "CROPGRO": (ink, (0, (4.7, 2.1)), 1.03),
    "SPE": (spe, (0, (1.1, 1.55)), 1.03),
    "DPRC-Rule": (brown, (0, (3.3, 1.95)), 1.03),
    "DPRC-Net": (net, "-", 1.10),
}


def save(fig, n, title):
    assert abs(fig.get_figwidth() - width) < 0.0001
    fig.savefig(
        F / (n + ".pdf"), metadata=dict(Title=title, Creator="Matplotlib", CreationDate=None)
    )
    if PNG:
        fig.savefig(F / (n + ".png"), dpi=600)
    plt.close(fig)


def legend(fig, x, y):
    handles = [Line2D([], [], ls="none", marker="o", color=black, ms=4.3, label="Observed")]
    for m, (col, ls, lw) in styles.items():
        handles.append(Line2D([], [], ls=ls, lw=lw, color=col, label=m))
    fig.legend(handles=handles, ncol=5, loc="center", bbox_to_anchor=(x, y), columnspacing=1.62)


def base_ax(a, cs, ylab=True, small=False):
    for m in [M[0], M[1], M[3], M[2]]:
        col, ls, lw = styles[m]
        y = np.mean([sim[m, c] for c in cs], axis=0) / 1000
        a.plot(day0, y, color=col, ls=ls, lw=lw)
    a.set_xlim(d(5, 4), d(9, 6))
    a.set_xticks(
        [d(i, 15) for i in range(5, 9)],
        ["15 May", "15 Jun", "15 Jul", "15 Aug"],
        fontsize=8.1 if small else 8.4,
    )
    a.set_ylim(-0.055, 2.16)
    a.set_yticks([0, 0.5, 1, 1.5, 2.0])
    a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    if ylab:
        a.set_ylabel(r"Root dry mass (t ha$^{-1}$)")
    else:
        a.tick_params(labelleft=False)


def mark(a, caption, compact=False):
    a.text(
        0.05 if compact else 0.025,
        0.949,
        caption,
        fontsize=9.35 if len(caption) > 3 else 9.8,
        ha="left",
        va="top",
        fontweight="bold",
        transform=a.transAxes,
    )


def fig8():
    fig = plt.figure(figsize=(width, 5.43))
    legend(fig, 0.516, 0.976)
    msymbols = ["^", "D", "v"]
    for j, (cs, coltitle) in enumerate(
        [(t7, "Zhongmian 113 (T1–T7)"), (cv, "Other cultivars (CK and T5)")]
    ):
        left = 0.091 + j * 0.484
        a = fig.add_axes([left, 0.5669, 0.412, 0.3281])
        base_ax(a, cs)
        if j:
            a.set_ylabel("")
        a.set_title(coltitle, pad=6)
        mark(a, ["(a)", "(b)"][j])
        a.set_xlabel("Date")
        ref = np.array([obs[c][2] for c in cs]) / 1000
        a.vlines(sample_dates, ref.min(axis=0), ref.max(axis=0), lw=0.63, color=black, zorder=3)
        a.plot(
            sample_dates,
            ref.mean(axis=0),
            ls="none",
            marker="o",
            mfc=black,
            mec="white",
            mew=0.4,
            ms=4.7,
            zorder=4,
        )
        b = fig.add_axes([left, 0.091, 0.412, 0.3038])
        mark(b, ["(c)", "(d)"][j])
        b.set_ylim(-56, 21)
        b.set_yticks(np.arange(-50, 21, 10))
        b.set_xlim(-0.5, len(cs) - 0.5)
        b.set_xticks(np.arange(len(cs)), [c.split("_")[-1] for c in cs])
        if not j:
            b.set_ylabel("Change in root nRMSE (pp)")
            b.set_xlabel("Treatment")
        else:
            for x in [1.5, 3.5]:
                b.axvline(x, color="#bcbcbc", lw=0.55, zorder=0)
            for x, n in zip([0.5, 2.5, 4.5], names):
                b.text(
                    x,
                    -0.14,
                    n,
                    ha="center",
                    va="top",
                    transform=b.get_xaxis_transform(),
                    fontsize=8.6,
                )
        b.axhline(0, color="#505050", lw=0.7, dashes=(4, 2.8), zorder=1)
        for i, m in enumerate(M[1:]):
            delta = np.array([rooterr(m, c) - rooterr(M[0], c) for c in cs])
            assert delta.min() > -55 and delta.max() < 20
            col = styles[m][0]
            x = np.arange(len(cs)) + (i - 1) * (0.21 if not j else 0.18)
            y = delta.mean(axis=1)
            if i == 2:
                b.errorbar(
                    x,
                    y,
                    yerr=[y - delta.min(axis=1), delta.max(axis=1) - y],
                    fmt="none",
                    capsize=1.35,
                    capthick=0.63,
                    elinewidth=0.68,
                    ecolor=col,
                    zorder=2,
                )
            b.plot(
                x,
                y,
                ls="none",
                marker=msymbols[i],
                mec=col,
                mew=0.8,
                mfc=col if i == 2 else "white",
                ms=[4.7, 4.25, 4.55][i],
                label=m,
                zorder=3,
            )
    fig.legend(
        *b.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.532, 0.452),
        frameon=False,
        ncol=3,
        fontsize=9.15,
        handlelength=1.1,
        columnspacing=3.0,
        handletextpad=0.45,
    )
    save(fig, "Fig8_root", "Root dry mass in the held-out 2026 season")


def figs3():
    fig = plt.figure(figsize=(width, 6.76))
    legend(fig, 0.516, 0.982)
    for j, c in enumerate(t7 + ck):
        a = fig.add_axes(
            [0.083 + 0.23247 * (j % 4), 0.70372 - 0.30162 * (j // 4), 0.20757, 0.22828]
        )
        base_ax(a, [c], j % 4 == 0, True)
        mark(a, f"({chr(ord('a') + j)})  {c.split('_')[-1]}", True)
        a.plot(
            sample_dates,
            obs[c][2] / 1000,
            ls="none",
            marker="o",
            mfc=black,
            mec="white",
            mew=0.37,
            ms=4.25,
            zorder=4,
        )
    for j in range(2):
        cs = cv[j::2]
        a = fig.add_axes([0.083 + 0.46494 * j, 0.064, 0.44004, 0.26479])
        base_ax(a, cs, j == 0)
        mark(a, ["(i)  CK", "(j)  T5"][j])
        for i, c in enumerate(cs):
            # The three markers share the observation date. Dodge by points on paper only.
            trans = a.transData + mpl.transforms.ScaledTranslation(
                (i - 1) * 5.1 / 72, 0, fig.dpi_scale_trans
            )
            a.plot(
                sample_dates,
                obs[c][2] / 1000,
                ls="none",
                marker=["o", "s", "^"][i],
                mfc=[black, "white", "#747474"][i],
                mec=["white", black, "white"][i],
                mew=[0.4, 0.75, 0.35][i],
                ms=[4.45, 4.12, 5.0][i],
                zorder=4,
                transform=trans,
                label=names[i],
            )
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.534, 0.355),
        frameon=False,
        ncol=3,
        fontsize=9.2,
        handlelength=1.1,
        columnspacing=3.05,
        handletextpad=0.45,
    )
    fig.text(0.535, 0.019, "Date", fontsize=9.65, va="center", ha="center")
    save(fig, "FigS3_root", "Root dry mass by treatment and cultivar in the held-out 2026 season")


if __name__ == "__main__":
    summarize()
    fig8()
    figs3()
