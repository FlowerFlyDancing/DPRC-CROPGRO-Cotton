"""Recalculate supplementary process tables using published outputs, Python 3.10+."""
import csv
from collections import defaultdict
from datetime import date, timedelta
from itertools import product
from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev

DATA = Path(__file__).resolve().parents[1] / "data"
CASES = {f"26_113_T{i}" for i in range(1, 8)}
DATES = [(date(2026, 5, 8) + timedelta(days=i)).isoformat() for i in range(112)]


def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def near(a, b, label):
    if not isclose(float(a), float(b), abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"{label}: {a} vs {b}")


def key(row):
    return row["model"], row["beta"]


def compare(name, results, keys=key, ids=("model", "beta")):
    ref = rows(name)
    require(len(ref) == len(results) and set(map(keys, ref)) == set(results), name)
    cells = 0
    for r in ref:
        k = keys(r)
        for col, value in r.items():
            if col in ids or value == "":
                continue
            near(value, results[k][col], (name, k, col))
            cells += 1
    print(f"{name}: {len(results)} rows and {cells} numerical entries verified")


def budgets():
    # Average cases within year, then give equal weight to each of the four years.
    season = [r for r in rows("flows/budgets_by_case")
              if r["period"] == "season" and r["profile"] == "held-out"]
    require(len({(r["model"], r["case"]) for r in season}) == len(season) == 88, "S6 sample")
    values = defaultdict(lambda: defaultdict(list))
    for r in season:
        for trait in ("leaf_growth", "stem_growth", "ls_growth", "root_growth",
                      "veg_growth", "root_loss", "root_net", "PG", "uptake"):
            v = (float(r["leaf_growth"]) + float(r["stem_growth"])
                 if trait == "ls_growth" else float(r[trait]))
            values[trait, r["model"]][r["year"]].append(v if trait == "uptake" else v / 1000)
    result = defaultdict(dict)
    for (trait, m), years in values.items():
        require(sorted(map(len, years.values())) == [4, 4, 7, 7], (m, trait))
        result[trait][m] = fmean(map(fmean, years.values()))
    compare("flows/S6", result, lambda r: r["trait"], ("trait",))


def root_errors():
    # Include the three counterfactuals and reconcile four overlapping baseline runs.
    series = defaultdict(dict)
    for r in rows("root/paired"):
        if r["case"] in CASES:
            d = series[key(r), r["seed"], r["case"]]
            require(r["date"] not in d, "duplicate main evaluation date")
            d[r["date"]] = float(r["root_obs"]), float(r["root_pred"])
    for r in rows("flows/paired_root"):
        m = r["model"]
        t = r["date"]
        d = series[(m, "" if m == "CROPGRO" else "0"), "0", r["case"]]
        pair = float(r["obs"]), float(r["RWAD"])
        for old, new in zip(d.setdefault(t, pair), pair):
            near(old, new, (m, t))
    result = defaultdict(dict)
    for n in (4, 5):
        stats = defaultdict(lambda: defaultdict(dict))
        for (k, seed, case), d in series.items():
            require(len(d) == 5, (k, case))
            pairs = [d[t] for t in sorted(d)[:n]]
            rmse = sqrt(fmean((a - b) ** 2 for a, b in pairs))
            stats[k][seed][case] = 100 * rmse / fmean(a for a, _ in pairs)
        for k, seeds in stats.items():
            require(all(set(d) == CASES for d in seeds.values()), k)
            means = [fmean(d.values()) for d in seeds.values()]
            result[k][f"root_{n}"] = fmean(means)
            result[k][f"sd_{n}"] = stdev(means) if len(means) > 1 else 0
        for r in rows("summary/S8"):
            if r["reference"]:
                d = result[key(r)]
                d[f"delta_{n}"] = d[f"root_{n}"] - result[r["reference"], "0"][f"root_{n}"]
    compare("summary/S8", result, ids=("model", "beta", "reference"))
    return result


def stages_and_balances(errors):
    # Compute ratios within a run first, before averaging treatments and seeds.
    groups = defaultdict(list)
    for row in rows("diagnostics/flux_daily_cases"):
        groups[key(row), row["seed"], row["case"]].append(row)
    require(len(groups) == 154, "number of daily series")
    stages = defaultdict(lambda: defaultdict(list))
    balances = defaultdict(lambda: defaultdict(list))
    for (k, seed, case), series in groups.items():
        series.sort(key=lambda r: r["date"])
        require([r["date"] for r in series] == DATES and case in CASES, (k, seed, case))
        for stage, (start, end) in enumerate(((0, 52), (52, 71), (71, 112)), 1):
            w = series[start:end]
            require(all(int(r["stage"]) == stage for r in w), (k, case, stage))
            weights = [float(r["veg_new"]) for r in w]
            total = fsum(weights)
            out = {"veg_new": total / 1000, "root_end": float(w[-1]["root_kg_ha"]) / 1000,
                   "root_new": fsum(float(r["root_new"]) for r in w) / 1000}
            for col, weighted in (("root_pct", "weighted_pct"), ("d1_pp", "weighted_d1_pp")):
                if col == "d1_pp" and k[0] in {"SPE", "CROPGRO"}:
                    continue
                numbers = [float(r[col]) for r in w]
                out[col] = fmean(numbers)
                out[weighted] = fsum(v * a for v, a in zip(numbers, weights)) / total
            for col, val in out.items():
                stages[k][f"stage{stage}_{col}"].append(val)
        b = balances[k]
        begin, end = [float(series[j]["root_kg_ha"]) / 1000 for j in (51, 111)]
        b["root_begin"].append(begin)
        b["root_end"].append(end)
        b["root_net"].append(end - begin)
        for var, col in (("root_new", "root_growth"), ("root_loss", "root_loss"),
                         ("root_remob", "root_remob"), ("root_add", "root_reserve_add")):
            b[col].append(fsum(float(r[var]) for r in series[52:]) / 1000)
    def means(table):
        return {k: {c: fmean(v) for c, v in record.items()} for k, record in table.items()}
    a, b = means(stages), means(balances)
    for r in a.values():
        r["root_net_after_R5"] = r["stage3_root_end"] - r["stage2_root_end"]
    compare("diagnostics/S7_stages", a)
    # Only the aggregated 60-day budgets are available for the substitution runs.
    for r in rows("flows/common_window_2026"):
        m = r["model"]
        k = m, "" if m == "CROPGRO" else "0"
        require(int(r["days"]) == 60, k)
        result = b.setdefault(k, {})
        for col in ("root_begin", "root_growth", "root_loss", "root_remob",
                    "root_reserve_add", "root_net", "root_end"):
            value = float(r[col]) / 1000
            near(result.setdefault(col, value), value, (k, col))
        near(r["root_nRMSE"], errors[k]["root_5"], k)
    for k, r in b.items():
        r["root_nRMSE"] = errors[k]["root_5"]
        near(r["root_end"] - r["root_begin"], r["root_net"], k)
    compare("diagnostics/S7_balances", b)


def paired_design():
    runs = rows("diagnostics/diag26")
    lookup = {(r["aug20"], r["CK_dates"], r["T6"], r["model"], r["net_bag"]): r for r in runs}
    require(len(lookup) == len(runs) == 32, "16 settings by two rules")
    result = defaultdict(dict)
    for k in product("01", repeat=3):
        for model, prefix in (("DPRC-Const", "const"), ("DPRC-Rule", "rule")):
            x, y = (lookup[k + (model, bag)] for bag in "01")
            for col in ("p1", "p2", "p3", "p4", "p5", "p6", "objective", "root5", "root4"):
                near(x[col], y[col], (k, model, col))
            require(max(float(x["gap"]), float(y["gap"])) <= 1, (k, model))
            result[k]["p_" + prefix] = x["p1"]
            result[k][prefix + "_objective"] = x["objective"]
            for n in ("4", "5"):
                result[k][prefix + "_" + n] = x["root" + n]
    ids = ("aug20", "CK", "T6")
    compare("diagnostics/S9_paired", result, lambda r: tuple(r[i] for i in ids), ids)


if __name__ == "__main__":
    budgets()
    stages_and_balances(root_errors())
    paired_design()
