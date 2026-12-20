"""Account for real update replays and a hypothetical single-seed architecture comparison."""

import argparse
import csv
import io
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import scale2_teacher as teacher
from . import shared_fit
from . import training_catalog as catalog
from . import training_mixed as mixed
from . import training_replay as replay
from . import training_review as review
from .delivery_capture import verify
from .fit_water import scripts

GROUPS = {"10A": 10, "10B": 10, "core29": 29, "expanded": 58}
ARMS = ["base", "vc90", "vc110", "slow_minus", "slow_plus"]
OLD = {"conditional": ("shared_20261219/cohort/roots_pre", 20), "checked": ("v2_20261220/cohort/checked_control", 10)}


def workload(sites, epochs):
    """Last singleton belongs to each epoch, never borrowed from the next one."""
    verify(sites > 0 and epochs > 0, "positive counts")
    double, single = divmod(sites * len(ARMS), 2)
    return dict(
        pairs=epochs * double,
        singles=epochs * single,
        updates=epochs * (double + single),
        exposures=epochs * sites * len(ARMS),
    )


def cohorts(path):
    plan, digest = review.read(path / "run.json")
    seal = review.read(path / "complete.json")[0]
    verify(seal["run"] == digest and plan["physics"] == review.PHYSICS, "cohort identity")
    groups = {}
    for key, count in GROUPS.items():
        row = plan["sets"][key]
        sites = row["ordered_sites"]
        verify(
            row["sites"] == len(sites) == len(set(sites)) == count and row["trajectories"] == len(ARMS) * count,
            "cohort size",
        )
        groups[key] = sites
    a, b, c, d = (set(groups[key]) for key in GROUPS)
    verify(not a & b and (a | b) <= c < d, "cohort nesting")
    return groups, digest


def replay_cost(folder, kind, base, original_sha):
    """Cross-check individual historical steps, source digests, counts and paired updates."""
    data, digest = review.read(folder / "comparison.json")
    joint = kind == "checked"
    steps = list(range(1, 11)) + ([73] if joint else [])
    checkpoints = [0, 1, 5, 10] + ([72, 73] if joint else [])
    methods = scripts(("training_parallel", "training_replay"))
    verify(data["status"] == "ok" and data["kind"] == kind, "comparison status")
    actual = {}
    costs = {}
    for mode in ("serial", "parallel"):
        r, run_sha = review.read(folder / mode / "run.json")
        link = data[mode]
        verify(
            r["status"] == link["status"] == "ok"
            and link["receipt"] == run_sha
            and r["kind"] == kind
            and r["mode"] == mode
            and r["method"] == methods
            and r["original"] == original_sha
            and r["roster"] == base["roster"]
            and r["original_command"] == base["command"]
            and r["identity"]["physics"] == review.PHYSICS,
            "replay method or original",
        )
        verify(
            [item["step"] for item in r["history"]] == steps
            and r["original_checkpoint_hashes"] == {str(i): base["checkpoints"][str(i)] for i in checkpoints},
            "replay schedule",
        )
        diagnostics = {}
        for row in r["history"]:
            i = row["step"]
            cpus = [2] if i == 73 else ([2, 4] if mode == "parallel" else [2, 2])
            verify([s["cpu"] for s in row["examples"]] == cpus, "actual replay sample placement")
            diagnostics[str(i)] = replay.compare_row(base["history"][i - 1], row, kind)
        verify(diagnostics == r["checks"] and all(a["pass_all"] for a in diagnostics.values()), "archived diagnostics")
        for i in checkpoints:
            for key, count in (("network", 34562), ("adam", 69025)):
                check = r["checkpoints"][str(i)][key]
                verify(check["pass_all"] and check["count"] == count and check["max_abs"] <= 1e-8, "checkpoint")
        warm = r["history"][1:10]
        supervisor = link["supervisor"]
        costs[mode] = dict(
            run=run_sha,
            supervisor_cpu_s=supervisor["supervisor_cpu_s"],
            total_cpu_s=r["sum_cpu_s"],
            total_wall_s=r["wall_s"],
            peak_mib=supervisor["sampled_combined_peak_mib"],
            warm_pairs=len(warm),
            warm_wall_s=sum(row["wall_s"] for row in warm),
        )
        actual[mode] = r
    verify(actual["serial"]["schedule"] == actual["parallel"]["schedule"], "paired schedule")
    direct = data["comparison"]
    rows = {
        str(i): replay.compare_row(a, b, kind)
        for i, a, b in zip(steps, actual["serial"]["history"], actual["parallel"]["history"], strict=True)
    }
    verify(rows == direct["rows"], "pair identity")
    checks = list(rows.values())
    for key, counts in [
        ("gradients", {str(i): 34512 * (1 if i == 73 else 2) for i in steps}),
        ("checkpoints", {str(i): 103587 for i in checkpoints}),
    ]:
        verify({i: v["count"] for i, v in direct[key].items()} == counts, "incomplete paired checks")
        checks.extend(direct[key].values())
    result = replay.summarize(checks)
    verify(
        all(direct[k] == v for k, v in result.items()) and result["pass_all"] and result["max_abs"] <= 1e-8,
        "paired update mismatch",
    )
    return dict(
        schedule=actual["serial"]["schedule"],
        receipt=digest,
        **costs,
        **result,
        warm_ratio=costs["serial"]["warm_wall_s"] / costs["parallel"]["warm_wall_s"],
    )


def budget_phase(base, epochs, groups, architectures):
    ref = workload(29, epochs)
    verify(
        base["completed"] == len(base["history"]) == ref["updates"]
        and base["parameters"] == 34512
        and base["arms"] == ARMS
        and base["batch"] == 2
        and base["epochs"] == epochs
        and base["days"] == 2190
        and base["roster"]["group"] == "train"
        and [r["site"] for r in base["roster"]["rows"] if r["status"] == "admitted"] == groups["core29"],
        "original design",
    )
    expected = sorted((site, arm) for site in groups["core29"] for arm in ARMS)
    for epoch in range(1, epochs + 1):
        seen = [tuple(e["key"]) for r in base["history"] if r["epoch"] == epoch for e in r["examples"]]
        verify(sorted(seen) == expected, "incomplete training epoch")
    # Keep start, compilation, checkpoint and first-step overhead once per fit.
    costs = {}
    work = {k: workload(len(sites), epochs) for k, sites in groups.items()}
    for k in ("cpu_s", "wall_s"):
        single = [r[k] for r in base["history"] if len(r["examples"]) == 1]
        pair = [r[k] for r in base["history"] if len(r["examples"]) == 2]
        verify(len(single) == ref["singles"] and len(pair) == ref["pairs"], "original sample counts")
        per_pair = sum(pair[1:]) / (len(pair) - 1)
        per_single = sum(single) / len(single)
        startup = base[k] - len(pair) * per_pair - sum(single)
        verify(startup >= 0, "overhead")
        values = {tag: startup + w["pairs"] * per_pair + w["singles"] * per_single for tag, w in work.items()}
        verify(abs(values["core29"] - base[k]) < 1e-7, "historical cost reconstruction")
        costs[k] = dict(
            original=base[k],
            fixed=startup,
            per_pair=per_pair,
            per_single=per_single,
            estimates=values,
            total=sum(values.values()) * architectures,
        )
    return dict(
        by_group=work, all_networks={k: sum(row[k] for row in work.values()) * architectures for k in ref}, cost=costs
    )


def long_counts(root, groups):
    base = root.parent / "shared_20261219"
    old, old_sha = review.read(base / "long_labels/manifest.json")
    _, physics_sha = review.read(base / "long_panel/manifest.json")
    extra = root / "long_ext"
    plan, plan_sha = teacher.load_sealed(extra, "selection")
    final, final_sha = teacher.load_sealed(extra, "long-ext")
    verify(
        old["physics"] == plan["physics"] == review.PHYSICS
        and old["physical_manifest"] == plan["prior_long_manifest"] == physics_sha
        and old["days"] == 8760
        and plan["labels_years"] == [1963, 1986],
        "long provenance",
    )
    first = []
    for site, row in old["sites"].items():
        if row["status"] == "ok":
            verify(
                set(row["arms"]) == set(ARMS) and all(a["status"] == "ok" for a in row["arms"].values()),
                "old incomplete label",
            )
            first.append(site)
    indexed = {r["site"]: r for r in plan["candidates"]}
    ordered = [indexed[k] for k in plan["order"]]
    verify(
        len(ordered) == len(set(plan["order"])) == 6
        and first == plan["anchors"]
        and len(first) == 3
        and not set(plan["order"]) & old["sites"].keys()
        and set(plan["order"] + first) <= set(groups["core29"]),
        "long cohort",
    )
    # scale2_teacher --phase audit performs full rehash. Here recheck the sealed nested receipts.
    fresh = teacher.summary(extra, ordered, plan_sha)
    verify(all(final[k] == v for k, v in fresh.items()), "long receipt")
    admitted = []
    for r in fresh["rows"]:
        if r["status"] == "admitted":
            verify(r["physical_verified"] and set(r["training"]["arms"]) == set(ARMS), "unsupported teaching arm")
            admitted.append(r["site"])
    sites = first + admitted
    verify(fresh["admitted_arms"] == 5 * len(admitted), "new arm count")
    return dict(
        original=old_sha,
        selection=plan_sha,
        receipt=final_sha,
        sites=sites,
        considered=len(old["sites"]) + len(ordered),
        retained=len(sites),
        trajectories=len(sites) * 5,
        training_years=[1963, 1986],
        reserved_years=[1987, 2010],
        cost=fresh["costs"],
    )


def short(root):
    groups, digest = cohorts(root.parent / "scaling_round1_3fed736e/cohorts")
    fits, methods = {}, {}
    for kind, (rel, epochs) in OLD.items():
        base, original = review.read(root.parent / rel / "run.json")
        methods[kind] = replay_cost(root / "replay" / kind, kind, base, original)
        fits[kind] = dict(original=original, **budget_phase(base, epochs, groups, 5))
    totals = {k: sum(p["cost"][k]["total"] for p in fits.values()) / 3600 for k in ("cpu_s", "wall_s")}
    return dict(
        cohort=digest,
        architectures=5,
        seeds=1,
        assumption="same update and startup costs as the archived network",
        six_year=fits,
        estimated_cpu_hours=totals["cpu_s"],
        estimated_serial_hours=totals["wall_s"],
        replay=methods,
    ), groups


def catalog_receipt(root, groups, info):
    """Rebind the training reader output to its sealed cohorts, time windows and prefix checks."""
    folder = root / "catalog"
    result, run = review.read(folder / "run.json")
    table = (folder / "training.tsv").read_bytes()
    seal = dict(run=run, table=review.sha(table))
    verify(review.read(folder / "complete.json")[0] == seal, "training catalog seal")
    names, rows, evidence = catalog.index(root.resolve().parents[3], root / "long_ext")
    verify(
        result["groups"] == names == groups
        and result["inputs"] == evidence
        and result["physics"] == review.PHYSICS
        and result["protocol"] == review.sha(catalog.NOTE.read_bytes())
        and result["source"] == scripts(catalog.SOURCES)
        and result["training_years"] == info["training_years"]
        and result["inputs"]["extension"] == info["receipt"]
        and result["inputs"]["original_long"] == info["original"]
        and result["extended"] == [site for site in groups["expanded"] if site in info["sites"]],
        "training catalog inputs",
    )
    records = list(csv.DictReader(io.StringIO(table.decode()), delimiter="\t"))
    expected = []
    pairs = []
    for site in groups["expanded"]:
        for arm in ARMS:
            for years in (6, 24) if site in info["sites"] else (6,):
                kind, _, _, source = rows[site, years]
                expected.append(
                    dict(
                        site=site,
                        arm=arm,
                        years=str(years),
                        source=kind,
                        case=source["case"],
                        label=source["arms"][arm],
                        report=source["report"],
                    )
                )
                if years == 24:
                    pairs.append((site, arm))
    verify(records == expected and len(expected) == result["records"], "training catalog membership")
    checks = result["comparisons"]
    verify([(r["site"], r["arm"]) for r in checks] == pairs and len(pairs) == info["trajectories"], "prefix coverage")
    sizes = {"initial": 3753, "forcing": 2527260, "target": 2689320}
    for key, count in sizes.items():
        tol = catalog.long_panel.ATOL if key == "target" else 0.0
        verify(
            all(r[key]["elements"] == count and 0 <= r[key]["max_abs"] <= tol for r in checks), "prefix changed " + key
        )
    return dict(
        **seal,
        records=len(records),
        paired=len(pairs),
        elements_per_pair=sizes,
        max_abs={k: max(r[k]["max_abs"] for r in checks) for k in sizes},
        extended_by_group={k: len(set(ls) & set(info["sites"])) for k, ls in groups.items()},
        cpu_s=result["cpu_s"],
        wall_s=result["wall_s"],
        peak_mib=result["peak_mib"],
    )


def long_examples(info, rows, epochs=1):
    """Two paired windows on the same sites. Conditional computational examples only."""
    count = workload(info["retained"], epochs)
    by_name = {row["run"]: row for row in rows if row["status"] == "passed"}
    result = {}
    for y in (6, 24):
        one, two = (by_name[f"serial{y}b{b}"] for b in (1, 2))
        verify(
            all(
                a["cpus"] == "10" and a["years"] == y and a["mode"] == "serial" and not a["block"] and a["batch"] == b
                for b, a in enumerate([one, two], 1)
            ),
            "long example shape",
        )
        result[str(y)] = {k: count["pairs"] * two[k] + count["singles"] * one[k] for k in ("step_cpu_s", "step_s")}
    return dict(
        epochs=epochs,
        work=count,
        simulated_years_added=(24 - 6) * count["exposures"],
        windows=result,
        assumption="one network, warm joint objective only, no loading, fitting or evaluation",
    )


def mixed_receipt(root):
    report, digest = review.sealed(root / "mixed")
    # The post-processing code acquired native-interruption handling after this run.
    # Recheck its actual tracked source at the recorded commit. All method files stay pinned.
    source = scripts(mixed.SOURCES)
    if report["source"]["training_review"] != source["training_review"]:
        rev = report["git"]
        verify(re.fullmatch("[0-9a-f]{40}", rev), "revision")
        here = Path(__file__).resolve().parent
        archived = subprocess.check_output(
            ["git", "show", rev + ":research/monthly_coarse_graining/training_review.py"], cwd=here
        )
        source["training_review"] = review.sha(archived)

    verify(
        report["status"] == "passed"
        and report["physics"] == review.PHYSICS
        and report["precision"] == "float64"
        and report["cpu"] == 10
        and report["backend"] == "cpu"
        and report["source"] == source
        and report["plan"] == review.sha(mixed.data.PLAN.read_bytes())
        and report["extension"] == review.sha(mixed.NOTE.read_bytes()),
        "mixed run source",
    )
    for year, name in ((6, "legacy6b2"), (24, "serial24b2")):
        case = report[str(year)]
        primary, tag = review.sealed(root / "timings" / name)
        verify(
            case["control"] == dict(run=tag, control=primary["parity"]["binding"])
            and case["inputs"] == primary["inputs"],
            "mixed controls",
        )
    joint = report["mixed"]
    verify(len(joint["rows"]) == 2 and set(joint["rejected"]) == review.CHECKS, "mixed checks")
    for i, test in enumerate([report["zero"]["control"], *joint["rows"]]):
        categories = review.ERRORS if i == 0 else review.ERRORS - {"average", "candidate", "adam"}
        verify(
            test["passed"]
            and test["exact"] == dict(flux_sign=True, counts=True)
            and set(test["errors"]) == categories
            and all(0 <= v <= 1e-8 for v in test["errors"].values()),
            "mixed trajectory comparison",
        )
    checks = joint["independent"]["checks"]
    verify(
        {k: v["count"] for k, v in checks.items()} == dict(loss=1, gradient=34512, weights=34512, adam=69025)
        and all(v["pass_all"] and not v["mismatch"] and 0 <= v["max_abs"] <= 1e-8 for v in checks.values()),
        "mixed direct derivative",
    )
    stats = {k: review.timing(report[k], y, 2, report["repeat"]) for k, y in (("zero", 6), ("mixed", 15))}
    return dict(run=digest, stats=stats, checks=checks, cpu_s=report["cpu_s"], wall_s=report["wall_s"])


def calendar(sites, extended):
    """Same shuffle and epoch boundaries in both arms. Change durations only."""
    verify(set(extended) <= set(sites) and len(extended) == len(set(extended)), "long sites")
    tasks = list(shared_fit.steps(SimpleNamespace(rows=sites), 10, 17, 2))
    shapes = Counter()
    for _, keys in tasks:
        years = sorted(24 if site in extended else 6 for site, _ in keys)
        shapes["+".join(map(str, years))] += 1
    expected = workload(len(sites), 10)
    years = 6 * expected["exposures"] + 18 * 10 * len(ARMS) * len(extended)
    verify(
        sum(shapes.values()) == expected["updates"]
        and sum(v * sum(map(int, k.split("+"))) for k, v in shapes.items()) == years,
        "calendar accounting",
    )
    return dict(schedule=review.sha(json.dumps(tasks).encode()), shapes=dict(shapes), years=years, **expected)


def scenario(groups, info, rows, receipt, original):
    """Warm sequential calculation time only, excluding training I/O, selection and launch."""
    timings = {r["run"]: r for r in rows if r["status"] == "passed"}
    costs = {
        "+".join([str(y)] * b): {k: timings[f"serial{y}b{b}"][k] for k in ("step_s", "step_cpu_s")}
        for y in (6, 24)
        for b in (1, 2)
    }
    pair = receipt["stats"]["mixed"]
    costs["6+24"] = dict(step_s=pair["wall_s"]["median"], step_cpu_s=pair["cpu_s"]["median"])
    schedules = {}
    for key in ("core29", "expanded"):
        arms = {}
        for tag, ids in [("unchanged", []), ("mixed", info["sites"])]:
            task = calendar(groups[key], ids)
            arms[tag] = dict(
                **task, **{k: sum(n * costs[s][k] for s, n in task["shapes"].items()) for k in ("step_s", "step_cpu_s")}
            )
        verify(arms["unchanged"]["schedule"] == arms["mixed"]["schedule"], "unpaired calendar")
        schedules[key] = arms
    verify(schedules["core29"]["mixed"]["schedule"] == original, "historical schedule")
    return dict(
        assumption="one model, 10 joint epochs, equal per-trajectory weights, warm sequential evaluation only",
        costs=costs,
        groups=schedules,
    )


def build(root):
    result, groups = short(root)
    info = long_counts(root, groups)
    rows, _ = review.review(root)
    runs = review.table(rows)
    verify((root / "timing_summary/runs.tsv").read_bytes() == runs, "timing ledger")
    receipt = mixed_receipt(root)
    projected = scenario(groups, info, rows, receipt, result["replay"]["checked"]["schedule"])
    return dict(
        **result,
        long=info,
        catalog=catalog_receipt(root, groups, info),
        example=long_examples(info, rows),
        ledger=review.sha(runs),
        mixed=receipt,
        scenario=projected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    result = build(args.root)
    raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    review.save_once(args.root / "timing_summary/budget.json", raw)
    if args.ledger:
        verify(args.ledger.read_bytes() == raw, "published budget")
    print(review.sha(raw), result["estimated_cpu_hours"], result["estimated_serial_hours"], result["example"])
