"""Read back B8b process traces and apply the registered station-paired criteria."""

import argparse
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "input", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_report as audit
from . import bridge_soil_archive as archive
from . import bridge_soil_eval as e


def require(flag, msg):
    if not flag:
        raise ValueError(msg)


def checked_payload(path, receipt, target, *, old=False):
    file = path / receipt["file"]
    require(file.stat().st_size == receipt["bytes"], "trace length")
    audit.checked(file, receipt["sha"])
    with np.load(file, allow_pickle=False) as data:
        payload = dict(data)
    arrays = dict(
        h=(e.DAYS, 48),
        mc=(e.DAYS, 11),
        roots=(e.DAYS, 11),
        growth=(3, 3),
        profile=(3, 11, 3),
        profile_zero=(3, 11),
        profile_switch=(3, 11),
    )
    require(set(payload) == set(arrays), "trace fields")
    for k, shape in arrays.items():
        v = payload[k]
        require(v.shape == shape and np.isfinite(v).all(), (k, "shape/finite"))
        if k in ("profile_zero", "profile_switch"):
            require(v.dtype.kind in "iu" and (v >= 0).all(), (k, "counts"))
            np.testing.assert_array_equal(v[0] + v[1], v[2])
        else:
            require(v.dtype == np.float64, (k, "precision"))
        if k in ("growth", "profile"):
            require((v[..., 1:] >= 0).all(), (k, "positive moments"))
            np.testing.assert_allclose(v[0] + v[1], v[2], atol=1e-8, rtol=1e-11)
    for key in ("h", "mc", "roots"):
        maximum = e.day.SATURATION if key == "mc" and not old else 1.0
        require(payload[key].min() >= -1e-12 and payload[key].max() <= maximum + e.ATOL, (key, "readback range"))
    np.testing.assert_allclose(payload["roots"].sum(axis=1), 1, atol=e.ATOL, rtol=0)
    np.testing.assert_array_equal(payload["roots"][:, 0], 0)
    # Check feasible zero counts using the actual archived profile in each window.
    for w, cut in enumerate(e.WINDOWS.values()):
        n = target.h[cut].size
        actual = (target.profile[cut] == 0).sum(axis=(0, 1))
        predicted, changed = payload["profile_zero"][w], payload["profile_switch"][w]
        require(
            (predicted <= n).all()
            and (changed <= n).all()
            and (changed >= abs(actual - predicted)).all()
            and (changed <= np.minimum(actual + predicted, 2 * n - actual - predicted)).all(),
            "profile zero counts",
        )
    return payload


def group_rows(rows, dimensions, measures):
    """Per-arm and every-defined-arm station means, followed by equal station weights.

    `rows` can contain any extra metrics; these are only reported when the
    corresponding denominator is nonempty. Incomplete station rosters should
    be filtered by the caller before interpreting the all-arm row.
    """
    groups = defaultdict(list)
    for row in rows:
        k = tuple(row[d] for d in dimensions)
        groups[(*k, row["arm"])].append(row)
        groups[(*k, "all")].append(row)
    summary = []
    for k, part in groups.items():
        out = dict(zip((*dimensions, "arm"), k, strict=True))
        out.update(sites=len({r["site"] for r in part}), rows=len(part), count=sum(r["count"] for r in part))
        for measure in measures:
            per_station = defaultdict(list)
            for r in part:
                value = r.get(measure)
                if value is not None:
                    per_station[r["site"]].append(value)
            values = [mean(v) for v in per_station.values()]
            out[measure] = mean(values) if values else None
            out[measure + "_sites"] = len(values)
            out[measure + "_rows"] = sum(map(len, per_station.values()))
        summary.append(out)
    return summary


def complete_sites(attempts):
    """Success in all five arms, excluding missing or failed conditions."""
    grouped = defaultdict(dict)
    for r in attempts:
        k = r["mode"], r["seed"], r["condition"], r["site"]
        require(r["arm"] not in grouped[k], "duplicate attempt")
        grouped[k][r["arm"]] = r["status"]
    complete = defaultdict(set)
    for (mode, seed, condition, site), arms in grouped.items():
        complete[mode, seed, condition]
        require(set(arms) == set(e.ARMS), "missing attempt")
        if all(value == "ok" for value in arms.values()):
            complete[mode, seed, condition].add(site)
    return complete


def station_primary(levels, changes, allowed):
    """Recover the same-site, all-five or all-four average before pairing modes."""
    values = defaultdict(dict)
    for row in levels:
        if (
            row["variable"] == "h"
            and row["period"] == "lit"
            and row["site"] in allowed[row["mode"], row["seed"], row["condition"]]
        ):
            values[row["mode"], row["seed"], row["condition"], row["window"], row["site"]].setdefault("level", {})[
                row["arm"]
            ] = row["mae"]
    for row in changes:
        if row["period"] == "lit" and row["site"] in allowed[row["mode"], row["seed"], row["condition"]]:
            item = values[row["mode"], row["seed"], row["condition"], row["window"], row["site"]]
            item.setdefault("response", {})[row["arm"]] = row["error_abs"]
            item.setdefault("zero_response", {})[row["arm"]] = row["physical_abs"]
    result = {}
    for k, item in values.items():
        require(set(item) == {"level", "response", "zero_response"}, "missing primary score")
        require(
            set(item["level"]) == set(e.ARMS) and set(item["response"]) == set(e.ARMS[1:]), "primary arm denominator"
        )
        if all(v is not None for x in item.values() for v in x.values()):
            result[k] = {name: mean(arms.values()) for name, arms in item.items()}
    return result


def pair(primary, mode, seed, condition, reference, ref_condition, window, metric, expected, minimum):
    a = {k[4]: v[metric] for k, v in primary.items() if k[:4] == (mode, seed, condition, window)}
    b = {k[4]: v[metric] for k, v in primary.items() if k[:4] == (reference, seed, ref_condition, window)}
    if reference == "zero_response":
        require(metric == "response", "zero response is a response reference")
        b = {k[4]: v["zero_response"] for k, v in primary.items() if k[:4] == (mode, seed, condition, window)}
    common = sorted(a.keys() & b.keys())
    x, y = [a[s] for s in common], [b[s] for s in common]
    lower = sum(v < q for v, q in zip(x, y, strict=True))
    higher = sum(v > q for v, q in zip(x, y, strict=True))
    actual, baseline = (mean(x), mean(y)) if common else (None, None)
    passed = bool(len(common) == expected and actual < baseline and lower >= minimum)
    return dict(
        mode=mode,
        seed=seed,
        condition=condition,
        reference=reference,
        ref_condition=ref_condition,
        window=window,
        metric=metric,
        planned=expected,
        available=len(a),
        reference_available=len(b),
        common=len(common),
        estimate=actual,
        baseline=baseline,
        delta=(actual - baseline) if common else None,
        lower=lower,
        higher=higher,
        equal=len(common) - lower - higher,
        passed=passed,
    )


def decisions(pairs):
    def passed(mode, condition, ref, ref_condition):
        selected = [
            r
            for r in pairs
            if (r["mode"], r["condition"], r["reference"], r["ref_condition"], r["window"])
            == (mode, condition, ref, ref_condition, "late")
        ]
        require(
            len(selected) == 4
            and {(r["seed"], r["metric"]) for r in selected}
            == {(s, m) for s in e.SEEDS for m in ("level", "response")},
            "registered decision comparisons",
        )
        return all(r["passed"] for r in selected)

    day = passed("carry", "day", "masked", "day")
    free = passed("carry", "free", "masked", "free")
    old = passed("carry", "free", "old", "free")
    return dict(day=day, free=free, free_vs_old=old, carbon_feedback=free and old)


def read_jobs(root, archive_path, input_path):
    record, archive_sha = archive.sealed(archive_path)
    maps = archive.arrays(archive_path, record)
    for value in maps.values():
        value._mmap.close()
    del maps
    jobs = {}
    for mode in e.MODES:
        for seed in e.SEEDS:
            folder = input_path / mode / str(seed)
            r, digest = e.sealed(folder)
            require(
                r["mode"] == mode
                and r["seed"] == seed
                and not r["pilot"]
                and r["archive"] == archive_sha
                and r["sites"] == record["sites"]
                and r["runtime"] == record["runtime"],
                "evaluation/physical provenance",
            )
            if mode == "old":
                from . import bridge_trace

                require(r["checkpoint"]["report"] == bridge_trace.REPORTS["extended", seed], "old M48 weight")
                old = r["checkpoint"]
                old_folder = root / old["folder"]
                meta = audit.read_json(old_folder / "run.json", old["report"])
                ck = meta["checkpoints"][str(old["step"])]
                require(ck["sha"] == old["weights"], "old checkpoint weight identity")
                audit.checked(old_folder / ck["file"], ck["sha"])
            else:
                from . import bridge_soil_fit as fit

                fit_folder = root / archive.BASE / "fit" / mode / str(seed)
                f, fit_sha = fit.sealed(fit_folder, mode, seed)
                require(
                    r["checkpoint"] == dict(report=fit_sha, **f["epochs"][-1]["checkpoint"])
                    and f["archive"] == archive_sha,
                    "trained head",
                )
            jobs[mode, seed] = (folder, r, digest)
    return record, archive_sha, jobs


def validate_control(check):
    require(
        check["days"] == e.DAYS
        and check["h_entry_seams"] == e.DAYS - 1
        and check["year_resets"] == 6
        and check["clock_first"] == 35088
        and check["clock_last"] == 140160
        and check["root_support_reactivation"] == 0,
        "time and root support checks",
    )
    require(
        check["first"]["max_abs"] <= e.ATOL and check["first"]["elements"] == 48 * 2 + 48 * 11 + 22, "first day control"
    )
    require(set(check["replay"]) == {"roots", "h", "growth"}, "root replay controls")
    for name, v in check["replay"].items():
        require(v["max_abs"] <= e.ATOL and v["elements"] == e.DAYS * (11 if name == "roots" else 48), "root replay")


def physical_replay(initial, targets, year, reset, site):
    """Audit teacher diagnostic profiles with their own entering root support."""
    rows = []
    for arm, target in targets.items():
        prev = e.previous(initial, target)
        entering = np.where(year[:, None], reset, prev.roots)
        roots, h, growth = e.root_replay(entering, target.profile)
        for name, actual, reconstructed, threshold in (
            ("roots", target.roots, roots, 0),
            ("h", target.h, h, e.GATE),
            ("growth", target.growth, growth, 0),
        ):
            maximum = float(abs(actual - reconstructed).max())
            mismatch = int(((actual > threshold) != (reconstructed > threshold)).sum())
            rows.append(
                dict(
                    mode="teacher",
                    seed=None,
                    site=site,
                    condition="day",
                    arm=arm,
                    control="replay/" + name,
                    status="ok" if maximum <= e.ATOL and mismatch == 0 else "mismatch",
                    elements=actual.size,
                    max_abs=maximum,
                    gate_mismatch=mismatch,
                )
            )
    return rows


def read_site(site, i, record, archive_path, jobs, attempts, controls, levels, layers, changes):
    source = record["receipts"][site]
    labels = e.read_site(archive_path, record, i)
    light = e.next_light(labels["swdown"])
    year = np.arange(e.DAYS) % 365 == 0
    initial = e.State(labels["initial_mc"], labels["reset"], labels["initial_h"])
    targets = {arm: e.site_target(labels, j) for j, arm in enumerate(e.ARMS)}
    controls.extend(physical_replay(initial, targets, year, labels["reset"], site))
    for (mode, seed), (folder, r, _) in jobs.items():
        ticket = audit.read_json(folder / site / "site.json", r["receipts"][site])
        require(
            ticket["site"] == site
            and ticket["case"] == source["case"]
            and ticket["teacher"] == source["report"]
            and ticket["reference"] == source["reference"]
            and tuple(ticket["conditions"]) == tuple(r["conditions"]),
            "site lineage",
        )
        base, paired = {}, {}
        if mode == "masked":
            p = {(x["arm"], x["first"], x["second"]): x for x in ticket["pairs"]}
            require(
                len(p) == len(ticket["pairs"])
                and set(p) == {(a, x, y) for a in e.ARMS for x, y in (("day", "root"), ("water", "free"))},
                "masked pair receipts",
            )
            for (arm, a, b), result in p.items():
                successful = all(ticket["conditions"][c][arm]["status"] == "ok" for c in (a, b))
                require((result["status"] == "ok") == successful, "masked pair status")
                if result["status"] == "ok":
                    require(
                        result["max_abs"] == 0 and result["elements"] == e.DAYS * (48 * 2 + 48 * 11 + 22),
                        "masked equality",
                    )
                controls.append(
                    dict(
                        mode=mode,
                        seed=seed,
                        site=site,
                        arm=arm,
                        condition=a,
                        control="masked/" + b,
                        **{k: v for k, v in result.items() if k not in ("arm", "first", "second")},
                    )
                )
        for condition, rows in ticket["conditions"].items():
            require(tuple(rows) == e.ARMS, "arm order")
            for arm, attempt in rows.items():
                key = dict(mode=mode, seed=seed, condition=condition, site=site, arm=arm)
                attempts.append(
                    dict(
                        **key,
                        status=attempt["status"],
                        reason=attempt.get("reason"),
                        cpu_s=attempt.get("cpu_s"),
                        wall_s=attempt.get("wall_s"),
                    )
                )
                if attempt["status"] == "failed":
                    require(attempt["reason"], "failure reason")
                    continue
                require(attempt["status"] == "ok", "attempt status")
                validate_control(attempt["checks"])
                check = attempt["checks"]
                require(check["entering_checked"] == (mode != "old"), "input selection control")
                controls.append(dict(**key, control="first", status="ok", **check["first"]))
                for name, result in check["replay"].items():
                    controls.append(dict(**key, control="replay/" + name, status="ok", **result))
                target = targets[arm]
                y = checked_payload(folder / site, attempt["raw"], target, old=mode == "old")
                expected = e.previous(initial, e.Output(y["h"], None, None, y["mc"], y["roots"]))
                truth = e.previous(initial, target)
                teacher_root = condition in ("day", "root") and mode != "old"
                allowed = np.where(year[:, None], labels["reset"], truth.roots if teacher_root else expected.roots)
                require(not ((y["roots"] > 0) & ~(allowed > 0)).any(), "readback root support")
                if mode == "masked":
                    match = {"root": "day", "free": "water"}.get(condition)
                    if match is None:
                        paired[condition, arm] = y
                    elif (match, arm) in paired:
                        earlier = paired.pop((match, arm))
                        for k in y:
                            np.testing.assert_array_equal(y[k], earlier[k])
                a, b = e.level_rows(key, target, y, light)
                levels.extend(a)
                layers.extend(b)
                if arm == "base":
                    base[condition] = y["h"]
                elif condition in base:
                    changes.extend(e.change_rows(key, target.h, y["h"], targets["base"].h, base[condition], light))


def run(args):
    from . import bridge_trace
    from .compact_audit import sha
    from .fit_horizon import write
    from .fit_water import identity, scripts
    from .memory_inputs import runtime

    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    bridge_trace.batch_parents.check_runtime(args, ids)
    sources = (*e.source_files(), "bridge_soil_report")
    code = scripts(sources)
    require(all(os.getenv(k) == v for k, v in ENV.items()) and sha(e.day.PLAN) == e.PROTOCOL, "report runtime")
    require(args.output.resolve().is_relative_to((args.root / archive.BASE).resolve()), "output inside B8 directory")
    physical, archive_sha, jobs = read_jobs(args.root, args.archive, args.input)
    stamps = {k: (args.archive / p["file"]).stat().st_mtime_ns for k, p in physical["files"].items()}
    attempts, controls, levels, layers, changes = [], [], [], [], []
    for i, site in enumerate(physical["sites"]):
        read_site(site, i, physical, args.archive, jobs, attempts, controls, levels, layers, changes)
        if i % 10 == 9 or i == 57:
            print(i + 1, site, round(process_time() - cpu, 2), flush=True)
    complete = complete_sites(attempts)
    require(len(attempts) == 58 * 5 * (2 * 4 + 1) * 2, "all evaluation attempts")
    for (mode, seed), (_, r, _) in jobs.items():
        subset = [a for a in attempts if a["mode"] == mode and a["seed"] == seed]
        require(
            sum(x["status"] == "ok" for x in subset) == r["successes"]
            and sum(x["status"] == "failed" for x in subset) == r["failures"],
            "job attempt counts",
        )
    common = {s: set.intersection(*(v for k, v in complete.items() if k[1] == s)) for s in e.SEEDS}
    coverage = [
        dict(mode=mode, seed=seed, condition=cond, planned=58, complete=len(sites), common=len(common[seed]))
        for (mode, seed, cond), sites in complete.items()
    ]

    def allowable(r):
        return r["site"] in complete[r["mode"], r["seed"], r["condition"]]

    def common_allowed(r):
        return r["site"] in common[r["seed"]]

    level_fields = (
        "bias",
        "mae",
        "rmse",
        "target_zero",
        "predicted_zero",
        "zero_switch",
        "root_support_miss",
        "root_missing",
        "root_extra",
        "root_tv",
        "target_below_wilt",
        "predicted_below_wilt",
        "wilt_node_switch",
        "predicted_outside_saturation",
    )
    layer_fields = (
        "bias",
        "mae",
        "rmse",
        "target_zero",
        "predicted_zero",
        "zero_switch",
        "target_below_wilt",
        "predicted_below_wilt",
        "wilt_node_switch",
    )
    change_fields = ("physical", "predicted", "error", "physical_abs", "predicted_abs", "error_abs")
    level_summary, layer_summary, change_summary = [], [], []
    for scope, accept in (("complete", allowable), ("common", common_allowed)):
        for dst, rows, dims, fields in (
            (level_summary, levels, ("variable", "period"), level_fields),
            (layer_summary, layers, ("variable", "layer"), layer_fields),
            (change_summary, changes, ("period",), change_fields),
        ):
            groups = group_rows([r for r in rows if accept(r)], ("mode", "seed", "condition", "window", *dims), fields)
            dst.extend(dict(scope=scope, **row) for row in groups)
    primary = station_primary(levels, changes, complete)
    site_scores = [
        dict(zip(("mode", "seed", "condition", "window", "site"), k, strict=True), **v) for k, v in primary.items()
    ]
    pairs = []
    for seed in e.SEEDS:
        comparisons = [("carry", x, "masked", x) for x in e.CONDITIONS]
        comparisons += [("carry", "free", "old", "free")]
        comparisons += [(mode, c, mode, "day") for mode in ("carry", "masked") for c in ("water", "root", "free")]
        for mode, condition, ref, ref_condition in comparisons:
            for window in e.WINDOWS:
                for metric in ("level", "response"):
                    pairs.append(pair(primary, mode, seed, condition, ref, ref_condition, window, metric, 58, 30))
        for mode in e.MODES:
            for condition in ("free",) if mode == "old" else e.CONDITIONS:
                for window in e.WINDOWS:
                    pairs.append(
                        pair(primary, mode, seed, condition, "zero_response", "none", window, "response", 58, 30)
                    )
    gate = decisions(pairs)
    teacher_checks = [r for r in controls if r["mode"] == "teacher"]
    gate["teacher_replay"] = len(teacher_checks) == 58 * 5 * 3 and all(r["status"] == "ok" for r in teacher_checks)
    require(
        scripts(sources) == code
        and sha(args.archive / "run.json") == archive_sha
        and all(
            (args.archive / physical["files"][k]["file"]).stat().st_mtime_ns == stamp for k, stamp in stamps.items()
        )
        and all(sha(folder / "run.json") == digest for folder, _, digest in jobs.values()),
        "input or code changed",
    )
    files = dict(
        attempts=attempts,
        controls=controls,
        coverage=coverage,
        levels=level_summary,
        layers=layer_summary,
        responses=change_summary,
        sites=site_scores,
        pairs=pairs,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    receipts = {
        k: audit.save(args.output / ("BRIDGE_SOIL_EVAL_" + k.upper() + ".tsv"), rows)
        for k, rows in files.items()
        if rows
    }
    # Full station/arm records are available in the output tree for auditing.
    for k, data in (("level_entries", levels), ("layer_entries", layers), ("response_entries", changes)):
        if data:
            receipts[k] = audit.save(args.output / (k + ".tsv"), data)
    result = dict(
        **ids,
        runtime=ident,
        source=code,
        protocol=e.PROTOCOL,
        archive=archive_sha,
        jobs={
            f"{m}/{s}": dict(report=digest, cpu_s=r["cpu_s"], wall_s=r["wall_s"], peak_mib=r["peak_mib"])
            for (m, s), (_, r, digest) in jobs.items()
        },
        common={str(k): sorted(v) for k, v in common.items()},
        gate=gate,
        files=receipts,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(gate, result["cpu_s"], result["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
