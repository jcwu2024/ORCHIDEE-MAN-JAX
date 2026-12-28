"""D12: verify denominators and publish the existing compute-node scores. Never call a simulator here."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from . import canopy_data as data
from . import forge_pool as pool
from . import succession_plan as plan
from . import succession_receive as rx
from . import succession_score as measures
from .delivery_capture import verify
from .forge_release import portable_copy

CASES = {"261.0-097.0", "167.0-101.0", "089.0-109.0"}
MODES = ("strict", "signed")
REFS = {"compact": 63, "native": 18}
NAMES = {measures.CONTROL, *[a + "-" + k for k in measures.STAGES for a in pool.ARMS]}
TRAINED = {a + "-" + k for k in ("F1", *plan.EPOCH) for a in pool.ARMS}
TABLES = ("training", "coverage", "metrics", "changes", "stations", "failures")


def read_table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", strict=True))


def table(out, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)


def read(box):
    pin = json.loads((box / "verified.json").read_bytes())["score"]
    score = data.sealed(box, pin)
    verify(
        score["plan"] == plan.PLAN
        and score["runtime"]["git"] == rx.EXECUTION
        and set(score["inputs"]) == NAMES
        and set(score["endpoints"]) == TRAINED
        and set(score["tables"]) == set(TABLES),
        "complete D12 endpoints",
    )
    rows = {k: read_table(data.checked(box / (k + ".tsv"), score["tables"][k])) for k in TABLES}
    return score, rows


def coverage(rows):
    keys = {r["model"]: r for r in rows["training"]}
    verify(len(keys) == len(rows["training"]) and set(keys) == TRAINED, "training models")
    work = {s: {"site": s} for s in sorted(pool.pool())}
    groups = defaultdict(list)
    for r in rows["coverage"]:
        groups[r["model"]].append(r)
    verify(set(groups) == TRAINED, "coverage arms")
    for model in sorted(TRAINED):
        k = model.split("-")[1]
        r = keys[model]
        seed, order = pool.groups("F", plan.EPOCH.get(k, 0))
        days = 365 * (2 if k == "S" else 50)
        verify(
            int(r["seed"]) == seed
            and int(r["years"]) * 365 == days
            and int(r["seen"]) == 363
            and int(r["opportunities"]) == 91
            and len(groups[model]) == 363,
            "order, years or sample size",
        )
        steps = int(r["initial"])
        actual = 0
        refused = []
        pos = 0
        for i, sites in enumerate(order, 1):
            members = groups[model][pos : pos + len(sites)]
            pos += len(sites)
            updated = int(members[0]["updated"])
            verify(updated in (0, 1) and [v["site"] for v in members] == sites, "reshuffle")
            steps += updated
            if not updated:
                refused.append(str(i))
            for v in members:
                verify(
                    int(v["batch"]) == i
                    and int(v["step"]) == steps
                    and int(v["updated"]) == updated
                    and int(v["days"]) == days * updated
                    and bool(v["loss"]) == bool(updated)
                    and bool(v["rejection"]) != bool(updated),
                    "coverage row",
                )
                actual += updated
                work[v["site"]][model] = updated
                work[v["site"]]["batch-" + ("F1" if k in ("S", "B") else k)] = i
        verify(
            steps == int(r["adam"]) == int(r["initial"]) + int(r["updates"])
            and actual == int(r["stations"])
            and int(r["station_days"]) == actual * days
            and r["rejected"] == ",".join(refused),
            "updated station budget",
        )
    return list(work.values())


def denominators(records, panels):
    """Reconcile membership and failures using the produced tables, not predictions or model outputs."""
    stations = {}
    missing = set()
    eligible = defaultdict(set)
    paired = defaultdict(set)
    successes = defaultdict(set)
    counts = defaultdict(int)
    for r in records["stations"]:
        site, model, mode, ref = r["site"], r["model"], r["mode"], r["reference"]
        key = (site, model, mode, ref)
        verify(
            key not in stations and site in data.plan.DEV and model in NAMES and mode in MODES and ref in REFS,
            "invalid station key",
        )
        stations[key] = r
        ok = r["success"] == "1"
        has = r["missing"] == ""
        match = r["paired"] == "1"
        verify(
            ok == (not r["rejection"]) and match == (has and ok) and all(bool(r[k]) == match for k in measures.FIELDS),
            "missing result without cause",
        )
        if has:
            eligible[ref].add(site)
        if match:
            paired[model, mode, ref].add(site)
        if not ok:
            missing.add((site, model, mode, r["rejection"], r["first_clock"]))
        else:
            successes[model, mode].add(site)
        counts[model, mode, ref] += int(ok)
    verify(len(stations) == len(NAMES) * 68 * 4 and all(len(eligible[ref]) == n for ref, n in REFS.items()), "roster")
    failures = {(r["site"], r["model"], r["mode"], r["reason"], r["clock"]) for r in records["failures"]}
    verify(missing == failures and len(failures) == len(records["failures"]), "inconsistent failures")
    both = eligible["native"] & eligible["compact"]
    for k, r in panels.items():
        ref, mode = r["reference"], r["mode"]
        subset = both if k.split("/")[0].endswith("-cross") else eligible[ref]
        s = set.intersection(subset, *(paired[x, mode, ref] for x in r["names"]))
        verify(r["common"] == sorted(s) and r["refs"] == len(subset) and r["total"] == 68, "paired stations " + k)
        twin = k.removesuffix(mode).replace("/native/", "/compact/") + mode
        if k.split("/")[0].endswith("-cross"):
            verify(panels[twin]["common"] == r["common"], "changed reference group")
    for r in records["metrics"]:
        model, mode, ref = r["model"], r["mode"], r["reference"]
        verify(
            int(r["success"]) == counts[model, mode, ref] == len(successes[model, mode])
            and 0 <= int(r["common"]) <= int(r["paired"]) <= int(r["success"]) <= 68,
            "wrong metric denominator",
        )
    for r in records["changes"]:
        verify(sum(int(r[k]) for k in ("improved", "tied", "worse")) == int(r["common"]), "gain counts")
    return dict(
        both=sorted(both),
        eligible={k: sorted(v) for k, v in eligible.items()},
        success={model: {mode: len(successes[model, mode]) for mode in MODES} for model in sorted(NAMES)},
    )


def audit(home):
    base = home / "review"
    score, records = read(base / "results")
    status = denominators(records, score["panels"])
    cov = coverage(records)
    packages = {k: json.loads((base / k / "verified.json").read_bytes()) for k in rx.GROUPS}
    previous = plan.history()
    inputs = score["inputs"]
    verify(
        inputs[measures.CONTROL] == previous["history"]
        and packages["preflight"]["proof"] == score["runtime"]["rehearsal"],
        "historic or rehearsal mismatch",
    )
    for arm in pool.ARMS:
        j = arm + "-J"
        f1 = arm + "-F1"
        old = previous["run"]["arms"][arm]
        verify(
            inputs[j] == previous["score_inputs"][j]
            and inputs[f1] == old["eval"]
            and score["endpoints"][f1] == old["fit"]
            and status["success"][f1] == old["counts"],
            "D11 baseline",
        )
        for key in plan.EPOCH:
            name = arm + "-" + key
            r = packages[name]
            verify(
                inputs[name] == r["eval"]
                and r["fit"] == score["endpoints"][name]
                and status["success"][name] == r["counts"],
                "wrong model " + name,
            )
            if key in ("F2", "F3"):
                src = old if key == "F2" else packages[arm + "-F2"]
                verify(r["parent"] == src["fit"] and r["initial"] == src["restored"]["adam"], "lost Adam")
            else:
                verify(
                    r["parent"] == data.manifest()["fit"][arm + "-" + plan.PARENT[key]] and r["initial"] == 0, "control"
                )
    historical = json.loads((home / "receipts/old-contrast.json").read_text(encoding="utf-8-sig"))
    (watch,) = [
        r
        for r in records["changes"]
        if r["scope"] == "D11"
        and r["reference"] == "compact"
        and r["mode"] == "strict"
        and r["before"] == measures.CONTROL
        and r["after"] == "intraday-F1"
        and r["metric"] == "late_net_abs_AGB"
    ]
    verify(
        historical["source"] == previous["original"]["stations"]
        and int(watch["common"]) == historical["n"] == 58
        and math.isclose(float(watch["share261"]), historical["share261"], abs_tol=1e-12, rel_tol=0),
        "historical reproduction",
    )
    return score, records, packages, cov, status, watch


def publish(home, dest):
    score, records, packages, cov, status, watch = audit(home)
    jobs = json.loads((home / "receipts/slurm-final.json").read_bytes())
    verify(
        jobs["jobs"][-1]["job"] == score["runtime"]["job"]
        and jobs["jobs"][-1]["state"] == "COMPLETED"
        and jobs["estimated_cny"] <= 2.55
        and len(jobs["jobs"]) in (1, 2),
        "accounting",
    )
    tables = {}
    for name in ("metrics", "changes", "training", "failures", "cases", "coverage"):
        fname = "SUCCESSION_" + name.upper() + ".tsv"
        out = dest / fname
        if name == "cases":
            table(out, [r for r in records["stations"] if r["site"] in CASES])
        elif name == "coverage":
            table(out, cov)
        else:
            portable_copy(home / "review/results" / (name + ".tsv"), out, score["tables"][name])
        tables[fname] = pool.digest(out)
    # Record each station set once even where several contrasts have identical membership.
    roster = {}
    panel = {}
    for label, details in sorted(score["panels"].items()):
        sites = details["common"]
        code = "s" + str(len(sites)) + "-" + train_key(sites)
        verify(roster.setdefault(code, sites) == sites, "set id")
        panel[label] = code
    manifest = dict(
        campaign=plan.TAG,
        execution=rx.EXECUTION,
        protocol=plan.PLAN,
        physics=pool.PHYSICS,
        previous=plan.PREVIOUS,
        split=data.plan.SPLIT_SHA,
        shards=plan.d11.SHARDS,
        dataset=plan.history()["dataset"],
        inputs=score["inputs"],
        endpoints=score["endpoints"],
        panels=panel,
        station_sets=roster,
        development=status,
        history_check=watch,
        packages=packages,
        slurm=jobs,
        score_wall_s=score["wall_s"],
        original=score["tables"],
        tables=tables,
    )
    path = dest / "SUCCESSION_MANIFEST.json"
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(manifest, f, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")
    print(pool.digest(path), len(roster), len(panel), len(cov))


def train_key(sites):
    from .delivery_capture import sha

    return sha(data.encoded(sites))[:12]


def check(dest):
    r = json.loads((dest / "SUCCESSION_MANIFEST.json").read_bytes())
    verify(
        r["execution"] == rx.EXECUTION
        and r["physics"] == pool.PHYSICS
        and r["protocol"] == plan.PLAN
        and r["previous"] == plan.PREVIOUS
        and r["split"] == plan.history()["split"]
        and set(r["inputs"]) == NAMES
        and r["dataset"] == plan.history()["dataset"]
        and set(r["packages"]) == set(rx.GROUPS),
        "wrong release",
    )
    for k, pin in r["tables"].items():
        data.checked(dest / k, pin)
    verify(
        len(read_table(dest / "SUCCESSION_COVERAGE.tsv")) == 363
        and len(read_table(dest / "SUCCESSION_CASES.tsv")) == len(CASES) * len(NAMES) * 4,
        "rosters",
    )
    for code in r["panels"].values():
        sites = r["station_sets"][code]
        verify(set(sites) <= set(data.plan.DEV) and code == f"s{len(sites)}-{train_key(sites)}", "membership")
    print("D12 verified", len(r["inputs"]), len(r["panels"]), len(r["tables"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path)
    p.add_argument("--dest", type=Path, default=pool.HERE)
    a = p.parse_args()
    if a.home:
        publish(a.home, a.dest)
    check(a.dest)
