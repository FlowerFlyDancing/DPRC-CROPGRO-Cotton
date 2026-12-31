"""Recompute held-out metrics from paired predictions and daily model outputs."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import fmean, stdev


BASE = Path(__file__).resolve().parent.parent
YEARS = ("2023", "2024", "2025", "2026")
SEEDS = ("31", "73", "127", "211", "307")
MAIN = ("CROPGRO", "SPE", "DPRC-Rule", "DPRC-Net")
EXTERNAL = tuple(f"{p}-{m}" for p in ("Pure", "Res") for m in ("MLP", "RF", "Ridge"))
NETS = {"Net": "DPRC-Net", "Rand": "DPRC-Net-Rand", "PT": "DPRC-PT", "W1": "DPRC-Net-30yr"}
SCALE = ("A360", "A3000", "A10000", "B10000")
RULES = ("SPE", "Const-Rule", "Pos1-Rule", "Pos2-Rule", "DPRC-Const", "DPRC-Rule", "DPRC-Rule-Sym")
SCORES = ("leaf", "stem", "yield_ape", "Mean3")
TOL = 1e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def index(rows, *keys):
    by_key = grouped(rows, *keys)
    require(len(rows) == len(by_key), f"Duplicate rows for key {keys}")
    return {k: v[0] for k, v in by_key.items()}


def aggregate(rows, columns=SCORES, with_sd=False, single_sd=0.0):
    """Compute the mean of scores. Use sample SD across runs when requested."""
    out = {}
    for k in columns:
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = fmean(vals) if vals else None
        if with_sd:
            out[k + "_sd"] = stdev(vals) if len(vals) > 1 else single_sd
    return out


def errors(rows, trait):
    """Return normalized RMSE (%), RMSE (kg/ha), and signed PBIAS (%)."""
    obs = [float(r[trait + "_obs"]) for r in rows]
    diff = [float(r[trait + "_pred"]) - o for r, o in zip(rows, obs)]
    rmse = math.sqrt(fmean(v * v for v in diff))
    return 100 * rmse / fmean(obs), rmse, 100 * sum(diff) / sum(obs)


def score(mass, harvest, yield_nrmse=False):
    leaf, stem = (errors(mass, t)[0] for t in ("leaf", "stem"))
    if yield_nrmse:
        y = errors(harvest, "yield")[0]
    else:
        y = 100 * fmean(abs(float(r["yield_pred"]) / float(r["yield_obs"]) - 1) for r in harvest)
    return dict(leaf=leaf, stem=stem, yield_ape=y, Mean3=(leaf + stem + y) / 3)


def score_years(mass, harvest):
    """Give each treatment in its year equal weight, then give each year equal weight."""
    by_case = grouped(mass, "held", "case")
    by_harvest = index(harvest, "held", "case")
    require(by_case.keys() == by_harvest.keys(), "Dry mass and harvest cases differ")
    cases = {key: score(rows, [by_harvest[key]]) for key, rows in by_case.items()}
    years = {y: aggregate([v for (yr, _), v in cases.items() if yr == y])
             for y in sorted({k[0] for k in cases})}
    return cases, years, aggregate(years.values())


def primary_predictions(data):
    """Check that all supplied model runs use the same observation keys and values."""
    runs = {}
    for prefix, file, fields in (
        ("mass", "mass.csv", ("leaf_obs", "stem_obs")),
        ("yield", "harvest.csv", ("yield_obs",)),
    ):
        keys = ("held", "case", "date") if prefix == "mass" else ("held", "case")
        rows = read(data / "summary" / file) + read(data / "external" / ("refit_" + file))
        groups = grouped(rows, "model", "seed")
        expected = {(model, seed) for model in MAIN + EXTERNAL
                    for seed in (SEEDS if model in EXTERNAL + ("DPRC-Net",) else ("0",))}
        require(set(groups) == expected, f"Unexpected {prefix} model/seed combinations")
        ref = index(groups["CROPGRO", "0"], *keys)
        expected_n = (32, 20, 34, 35) if prefix == "mass" else (4, 4, 7, 7)
        require(tuple(sum(k[0] == y for k in ref) for y in YEARS) == expected_n,
                f"Unexpected counts in {file}")
        for run, values in groups.items():
            actual = index(values, *keys)
            require(actual.keys() == ref.keys(), f"Observation keys differ for {run}")
            for k in ref:
                for field in fields:
                    require(abs(float(actual[k][field]) - float(ref[k][field])) < TOL,
                            f"Different {field} at {run}, {k}")
            runs.setdefault(run, {})[prefix] = values
    return runs


def daily_predictions(data, reference):
    """Sample each simulated day at the observation date, with a second pairing for S2."""
    for path in sorted((data / "held").glob("*/*.json.gz")):
        held = path.parent.name
        tag, beta, *suffix = path.name.removesuffix(".json.gz").split("_")
        seed = suffix[0] if suffix else "0"
        model = NETS.get(tag, tag)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            trajectories = json.load(f)
        harvest = [dict(held=held, case=r["case"], yield_obs=r["yield_obs"],
                        yield_pred=trajectories[r["case"]][1])
                   for r in reference["yield"] if r["held"] == held]
        require({r["case"] for r in harvest} == set(trajectories), f"Invalid cases in {path.name}")
        mass, alt = [], []
        for r in reference["mass"]:
            if r["held"] != held:
                continue
            series = trajectories[r["case"]][0]
            day = date.fromisoformat(r["date"]).strftime("%Y%j")
            obs = {key: r[key] for key in ("held", "case", "date", "leaf_obs", "stem_obs")}
            leaf, stem, _ = series[day]
            mass.append(dict(obs, leaf_pred=leaf, stem_pred=stem))
            if day == "2024233":
                leaf, stem, _ = series["2024215"]
                alt.append(dict(obs, date="2024-08-02", leaf_pred=leaf, stem_pred=stem))
            else:
                alt.append(mass[-1])
        yield (model, beta, seed), mass, harvest, alt


def scenarios(mass, harvest, alt, cases, main):
    """Evaluation-only perturbations keep all fitted model parameters fixed."""
    yield "main", main
    yield "per_case", aggregate(cases.values())
    yield "within_pool", aggregate([score([r for r in mass if r["held"] == y],
                                          [r for r in harvest if r["held"] == y]) for y in YEARS])
    yield "pooled", score(mass, harvest)
    yield "pooled_all_nrmse", score(mass, harvest, yield_nrmse=True)
    yield "yield50", dict(main, Mean3=(main["leaf"] + main["stem"] + 2 * main["yield_ape"]) / 4)
    yield "aug02", score_years(alt, harvest)[2]
    yield "drop_2024_last", score_years([r for r in mass if r["date"] != "2024-08-20"], harvest)[2]
    for name, omit in [("drop_anchors", {"2023_CK", "2024_M1", "2025_CK"}), ("drop_T6", {"2025_T6"})]:
        yield name, score_years([r for r in mass if r["case"] not in omit],
                               [r for r in harvest if r["case"] not in omit])[2]


def aboveground(data, out):
    pairs = primary_predictions(data)
    scores = defaultdict(list)
    years = defaultdict(list)
    cases = defaultdict(list)
    pooled = defaultdict(list)
    for (model, seed), rows in pairs.items():
        mass, harvest = rows["mass"], rows["yield"]
        by_case, annual, total = score_years(mass, harvest)
        scores[model].append(total)
        years[model].append({y: v["Mean3"] for y, v in annual.items()})
        cases[model].append({k[1]: v["Mean3"] for k, v in by_case.items()})
        if model in MAIN:
            vals = {}
            for t in ("leaf", "stem", "yield"):
                _, vals[t + "_rmse"], vals[t + "_pbias"] = errors(harvest if t == "yield" else mass, t)
            pooled[model].append(vals)
    for model in MAIN:
        out["pooled"].append(dict(model=model, **aggregate(pooled[model], pooled[model][0])))
    baseline = cases["CROPGRO"][0]
    for model in MAIN + EXTERNAL:
        vals = aggregate(scores[model], with_sd=True)
        out["main22"].append(dict(model=model, **vals))
        diff = {k: fmean(v[k] for v in cases[model]) - baseline[k] for k in sorted(baseline)}
        out["annual_all"].append(dict(model=model, **aggregate(years[model], YEARS),
                                      Mean3=vals["Mean3"], Mean3_sd=vals["Mean3_sd"],
                                      improved_cases=sum(v < -TOL for v in diff.values()),
                                      worse_cases=" ".join(k for k in diff if diff[k] > TOL)))

    daily = defaultdict(lambda: ([], [], []))
    for key, mass, harvest, alt in daily_predictions(data, pairs["CROPGRO", "0"]):
        for part, rows in zip(daily[key], (mass, harvest, alt)):
            part.extend(rows)
    require(sum(len({r["held"] for r in h}) for _, h, _ in daily.values()) == 220,
            "Expected 220 held-out trajectories by fold, configuration and seed")
    totals, sensitivity = defaultdict(dict), defaultdict(list)
    individual = defaultdict(list)
    for (model, beta, seed), (mass, harvest, alt) in daily.items():
        c, y, overall = score_years(mass, harvest)
        require(tuple(y) == (YEARS[:3] if model in SCALE else YEARS), f"Missing years for {model}")
        totals[model, beta][seed] = overall
        for (held, case), case_score in c.items():
            individual[model, beta, held, case].append(case_score)
        for held, year_score in y.items():
            out["annual_seed"].append(dict(model=model, beta=beta, seed=seed,
                                           held=held, **year_score))
        if model == "CROPGRO" or (model in MAIN and beta == "0.5"):
            for scenario, result in scenarios(mass, harvest, alt, c, overall):
                sensitivity[model, scenario].append(result)
    for (model, beta, held, case), vals in individual.items():
        out["case"].append(dict(model=model, beta=beta, held=held, case=case,
                                **aggregate(vals, with_sd=True)))
    for (model, scenario), vals in sensitivity.items():
        out["S2"].append(dict(scenario=scenario, model=model, **aggregate(vals, with_sd=True)))
    for (model, beta), runs_by_seed in totals.items():
        vals = list(runs_by_seed.values())
        is_scale = model in SCALE
        row = dict(model=model, beta=beta, n_year=3 if is_scale else 4,
                   n_case=15 if is_scale else 22, n_seed=len(vals), **aggregate(vals, with_sd=True))
        if is_scale:
            e = [(v["leaf"] + v["stem"]) / 2 for v in vals]
            out["S5"].append(dict(row, E=fmean(e), E_sd=stdev(e)))
        if model in ("SPE", "DPRC-Rule", *NETS.values()):
            out["S4"].append(row)
        if beta == "0" and model in ("CROPGRO", *RULES, "DPRC-PT", "DPRC-Net"):
            out["table4"].append(dict(row))
    for left, right, beta in [("DPRC-Net", "DPRC-PT", "0"),
                              ("DPRC-Net", "DPRC-Net-Rand", "0.5"),
                              ("DPRC-Net-30yr", "DPRC-Net", "0.5"),
                              ("A10000", "A360", "0"), ("B10000", "A10000", "0")]:
        deltas = {f"seed_{s}": totals[left, beta][s]["Mean3"] - totals[right, beta][s]["Mean3"]
                  for s in SEEDS}
        out["paired"].append(dict(left=left, right=right, beta=beta,
                                  mean_pp=fmean(deltas.values()), sd_pp=stdev(deltas.values()),
                                  improved_out_of_5=sum(d < 0 for d in deltas.values()), **deltas))


def root_evaluation(data, out):
    """Use only date-matched root samples. A missing yield stays missing."""
    pairs = read(data / "root" / "paired.csv")
    groups = {"T1-T7": [f"26_113_T{i}" for i in range(1, 8)], "113-CK": ["26_113_CK"]}
    for cultivar in ("51", "63", "118"):
        groups[f"CV-{cultivar}"] = [f"26_{cultivar}_{t}" for t in ("CK", "T5")]
    groups["Cross-6"] = [k for g, keys in groups.items() if g.startswith("CV-") for k in keys]
    metrics = ("root", "stem", "leaf", "yield_error", "mean3")
    summaries = defaultdict(list)
    for (model, beta, seed), samples in grouped(pairs, "model", "beta", "seed").items():
        index(samples, "case", "date")
        by_case = grouped(sorted(samples, key=lambda r: r["date"]), "case")
        expected = groups["T1-T7"] + (groups["113-CK"] + groups["Cross-6"] if beta != "0" else [])
        require(set(by_case) == {(k,) for k in expected}, f"Unexpected root cases for {model}, {beta}")
        for group, cases in groups.items():
            if group != "T1-T7" and beta == "0":
                continue
            for n in (4, 5):
                pooled, records = [], []
                for case in cases:
                    rows = by_case[case,]
                    require(len(rows) == 5, f"Expected five root dates at {case}")
                    rows = rows[:n]
                    pooled.extend(rows)
                    val = {trait: errors(rows, trait)[0] for trait in ("leaf", "stem", "root")}
                    harvest = rows[0]
                    if harvest["yield_obs"]:
                        y = 100 * abs(float(harvest["yield_pred"]) / float(harvest["yield_obs"]) - 1)
                        val.update(yield_error=y, mean3=(val["leaf"] + val["stem"] + y) / 3)
                    else:
                        val.update(yield_error=None, mean3=None)
                    records.append(val)
                result = aggregate(records, metrics)
                result["n_yield"] = sum(r["yield_error"] is not None for r in records)
                if result["n_yield"] != len(records):
                    result["mean3"] = None
                _, result["rmse"], result["pbias"] = errors(pooled, "root")
                summaries[model, beta, group, n].append(result)

    sensitivity = {}
    for (model, beta, group, n), rows in summaries.items():
        vals = [r["root"] for r in rows]
        if n == 5 and beta != "0":
            out["table5"].append(dict(cohort=group, dates=n, n_mass=len(groups[group]),
                                      n_yield=rows[0]["n_yield"], model=model, beta=beta,
                                      **aggregate(rows, metrics, with_sd=True, single_sd=None),
                                      seeds=len(rows)))
        if not group.startswith("CV-"):
            out["root_pooled"].append(dict(model=model, beta=beta, group=group, dates=n,
                                          nRMSE=fmean(vals), nRMSE_sd=stdev(vals) if len(vals) > 1 else 0,
                                          r_min=min(vals), r_max=max(vals),
                                          pooled_RMSE_kg_ha=fmean(r["rmse"] for r in rows),
                                          pooled_PBIAS=fmean(r["pbias"] for r in rows)))
        if group == "T1-T7":
            s = sensitivity.setdefault((model, beta), dict(model=model, beta=beta, reference=""))
            s[f"root_{n}"] = fmean(vals)
            # The original substitution block does not report deterministic SD.
            blank_sd = model in ("CROPGRO", "Pos1-Rule", "DPRC-Const", "DPRC-Rule") and beta != "0.5"
            s[f"sd_{n}"] = None if blank_sd else (stdev(vals) if len(vals) > 1 else 0)
            s[f"delta_{n}"] = None
    for row in out["table4"]:
        root = sensitivity[row["model"], "" if row["model"] == "CROPGRO" else "0"]
        row.update(root_nRMSE=root["root_5"], root_sd=root["sd_5"] if row["n_seed"] > 1 else None)
    out["S8"].extend(sensitivity.values())

    contrasts = {"Const-S1d1-from-Rule": "DPRC-Const", "Rule-S1d1-from-Const": "DPRC-Rule",
                 "Rule-late-d2-from-Const": "DPRC-Rule"}
    swaps = grouped(read(data / "flows" / "paired_root.csv"), "model", "case")
    for model, reference in contrasts.items():
        row = dict(model=model, beta="0", reference=reference)
        for n in (4, 5):
            scores = []
            for case in groups["T1-T7"]:
                rows = sorted(swaps[model, case], key=lambda r: r["date"])
                require(len(rows) == 5, f"Incomplete substitution records for {model}, {case}")
                values = [dict(root_obs=r["obs"], root_pred=r["RWAD"]) for r in rows[:n]]
                scores.append(errors(values, "root")[0])
            row[f"root_{n}"] = fmean(scores)
            row[f"sd_{n}"] = None
            row[f"delta_{n}"] = fmean(scores) - sensitivity[reference, "0"][f"root_{n}"]
        out["S8"].append(row)


KEYS = {"main22": "model", "annual_all": "model", "pooled": "model", "table4": "model",
        "table5": "model cohort", "S2": "model scenario", "S4": "model beta",
        "S5": "model", "S8": "model beta", "root_pooled": "model beta group dates",
        "annual_seed": "model beta seed held", "case": "model beta case", "paired": "left right beta"}


def verify_and_save(data, dest, tables):
    """Compare keys, missing cells and all values at full precision before writing results."""
    verified = {}
    for name, by in KEYS.items():
        ref = read(data / "summary" / f"{name}.csv")
        fields = list(ref[0])
        expected = index(ref, *by.split())
        rows = [{k: "" if v is None else str(v) for k, v in r.items()} for r in tables[name]]
        actual = index(rows, *by.split())
        require(actual.keys() == expected.keys(), f"Different row keys in {name}")
        largest = 0
        for key, values in actual.items():
            require(values.keys() == expected[key].keys(), f"Different columns in {name}")
            for field, value in values.items():
                target = expected[key][field]
                if target == value:
                    continue
                try:
                    delta = abs(float(value) - float(target))
                except ValueError:
                    delta = math.inf
                require(delta <= TOL, f"{name} {key} {field}: computed {value}, expected {target}")
                largest = max(largest, delta)
        print(f"PASS {name:12} {len(rows):2} rows   max. absolute difference {largest:.2g}")
        verified[name] = (fields, [actual[k] for k in expected])
    if dest:
        dest.mkdir(exist_ok=True, parents=True)
        for name, (fields, rows) in verified.items():
            with (dest / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fields)
                writer.writeheader()
                writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data", help="Input directory")
    parser.add_argument("--out", type=Path, default=BASE / "outputs", help="Result directory")
    parser.add_argument("--check-only", action="store_true", help="Validate without writing files")
    args = parser.parse_args()
    data, dest = args.data.resolve(), args.out.resolve()
    if not args.check_only and (dest == data or data in dest.parents):
        parser.error("Choose an output path outside the data directory.")
    result = defaultdict(list)
    aboveground(data, result)
    root_evaluation(data, result)
    verify_and_save(data, None if args.check_only else dest, result)
    for r in result["main22"]:
        print(f"{r['model']:11} Mean3 = {r['Mean3']:.2f}%")


if __name__ == "__main__":
    main()
