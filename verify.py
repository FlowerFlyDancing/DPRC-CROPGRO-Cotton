"""Verify the Refit22 release without network access or third-party packages."""
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(test, where):
    if not test:
        raise ValueError(f"Check failed at {where}")


def same(a, b, label):
    if a == b == "":
        return
    require(math.isclose(float(a), float(b), abs_tol=1e-7, rel_tol=0), (label, a, b))


def rows(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(records, *keys):
    result = {tuple(row[k] for k in keys): row for row in records}
    require(len(records) == len(result), ("duplicate", keys))
    return result


def integrity():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        expected, name = entry.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and path.is_file(), name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
    print(f"Verified {len(entries)} files against SHA256SUMS.")


def observations():
    cases = {r["case"]: r for r in rows("field/management")}
    require(Counter(r["year"] for r in cases.values()) ==
            {"2023": 4, "2024": 4, "2025": 7, "2026": 7}, "management")
    samples = index(rows("field/samples"), "case")
    events = index(rows("field/applications"), "case", "date")
    require(len(events) == 245 and {c for c, _ in events} == cases.keys(), "applications")
    obs = index(rows("field/observations"), "case", "date")
    mass, harvest, dates = {}, {}, defaultdict(list)
    for (c, t), r in sorted(obs.items()):
        day = date.fromisoformat(t)
        require(day.strftime("%Y%j") == r["day"], (c, t))
        require(str((day - date.fromisoformat(cases[c]["sowing_date"])).days) == r["DAS"], (c, t))
        if r["yield_kg_ha"]:
            require(c not in harvest and not r["leaf_kg_ha"] and not r["stem_kg_ha"], c)
            require(t == cases[c]["harvest_date"], c)
            harvest[c] = r["yield_kg_ha"]
        else:
            require(r["leaf_kg_ha"] and r["stem_kg_ha"], (c, t))
            mass[c, t] = r
            dates[c].append(t)
    require(len(mass) == 121 and harvest.keys() == cases.keys(), "sample counts")
    require(Counter(t[:4] for _, t in mass) ==
            {"2023": 32, "2024": 20, "2025": 34, "2026": 35}, "fold sizes")
    for c, r in cases.items():
        s = samples[c,]
        require(dates[c] == s["dates"].split() and len(dates[c]) == int(s["n"]), c)
        same(s["yield_kg_ha"], harvest[c], c)
        for col, days in (("irrigation_mm", "irrigation_days"), ("nitrogen_kg_ha", "nitrogen_days")):
            values = [float(e[col]) for (k, _), e in events.items() if k == c]
            same(math.fsum(values), r[col], (c, col))
            require(sum(v > 0 for v in values) == int(r[days]), (c, days))
    for name in ("summary/mass", "external/refit_mass", "external/biomass_22"):
        paired = set()
        for r in rows(name):
            k = r["case"], r["date"]
            paired.add(k)
            for organ in ("leaf", "stem"):
                same(r[organ + "_obs"], mass[k][organ + "_kg_ha"], (name, k, organ))
        require(paired == mass.keys(), name)
    for name in ("summary/harvest", "external/refit_harvest", "external/yield_22"):
        for r in rows(name):
            same(r.get("yield_obs", r.get("obs_yield")), harvest[r["case"]], name)
    roots = index(rows("field/evaluation_2026"), "case", "date")
    require(len(roots) == 70 and set(Counter(c for c, _ in roots).values()) == {5}, "roots")
    for (c, t), r in roots.items():
        require((r["yield_obs"] == "") == c.startswith("26_118_"), (c, t))
        if c in cases:
            for organ in ("leaf", "stem"):
                same(r[organ + "_obs"], mass[c, t][organ + "_kg_ha"], (c, t, organ))
            same(r["yield_obs"], harvest[c], c)
    for r in rows("root/paired"):
        k = r["case"], r["date"]
        for field in ("leaf_obs", "stem_obs", "root_obs", "yield_obs"):
            same(r[field], roots[k][field], (k, field))
    print("Verified 22 cases, 245 application dates, 121 leaf/stem pairs, 22 yields and 70 root means.")


def parameters():
    fits = json.loads((ROOT / "model/fits.json").read_text(encoding="utf-8"))
    rules = [r for r in rows("summary/S3") if r["model"] == "DPRC-Rule"]
    require(len(rules) == 8, "DPRC-Rule fits")
    for r in rules:
        v = fits[r["held"]]["rules"][r["beta"]]
        for i in (1, 2):
            for j in (1, 2, 3):
                key = f"d{i}_{j}"
                same(r[key], 100 * v[f"delta{i}"][j - 1], (r["held"], r["beta"], key))
    print("Verified 48 stage-specific coefficients against the fitted rule vectors.")


if __name__ == "__main__":
    integrity()
    observations()
    parameters()
    sys.stdout.flush()
    for script, *args in [
        ("analysis/recompute.py", "--check-only"),
        ("model/check.py",),
        ("model/process_checks.py",),
    ]:
        subprocess.run([sys.executable, "-B", script, *args], cwd=ROOT, check=True)
    print("Refit22 checks passed.")
