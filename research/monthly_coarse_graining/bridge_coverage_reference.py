"""B27a: acquire the missing 1.10x native teachers on the fixed 24 B23 fit stations."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import psutil

ENV = dict(
    PJRT_NPROC="1",
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--phase", choices=("pilot", "batch", "finalize", "verify"), required=True)
    parser.add_argument("--shard", type=int, choices=range(3))
    args = parser.parse_args()
    if (args.phase == "batch") != (args.shard is not None):
        parser.error("--shard is required only for --phase batch")
    return args


if __name__ == "__main__":
    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])


# ruff: noqa: E402
import numpy as np

from . import bridge_enrich_reference as prior
from .compact_audit import read_json, sha
from .delivery_capture import sha as digest
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = prior.BASE.parent / "coverage"
PLAN = Path(__file__).with_name("BRIDGE_COVERAGE_PROTOCOL.md")
PLAN_SHA = "d84b5f27b3b52179550076724b1f23a60ab709320a5080f6fb4f5b1a588d5170"
B23_TEACHER = "2201abccaaa49194fd32859cfee0684c59c505b3906c73a4132c8e81500097ac"
B23_VERIFICATION = "d62033be9091e63c677721d96cd5f7b97421600ef1e30f7b3fde975b598279f8"
B15_SELECTION = "c1c4af605dc9495136b725097084dfc31880c10f40bfe21f5d26fdced9c2bc88"
B1_SELECTION = "1f901f5d84f14751212863402247ef76282bf6017b9bcad5a3334236bae3e7af"
SITES = (
    "307.0-099.0",
    "255.0-101.0",
    "231.0-075.0",
    "273.0-101.0",
    "301.0-085.0",
    "103.0-113.0",
    "295.0-083.0",
    "327.0-085.0",
    "289.0-087.0",
    "023.0-111.0",
    "223.0-089.0",
    "311.0-077.0",
    "325.0-081.0",
    "333.0-065.0",
    "307.0-097.0",
    "173.0-095.0",
    "315.0-079.0",
    "281.0-103.0",
    "295.0-085.0",
    "101.0-097.0",
    "227.0-077.0",
    "105.0-113.0",
    "249.0-111.0",
    "143.0-077.0",
)
FACTOR = 1.1
KEY = "1.1"
ARMS = prior.ARMS
JOBS = ((1.0, "base"), *((FACTOR, arm) for arm in ARMS))
LABELS = tuple(prior.arm_key(f, arm) for f, arm in JOBS)
CONTROL = prior.CONTROL
DAYS, CLOCK, PHYSICS = prior.DAYS, prior.CLOCK, prior.PHYSICS
SOURCES = tuple(dict.fromkeys((*prior.SOURCES, "bridge_coverage_reference")))
CALLER = ("bridge_enrich_reference", "bridge_coverage_reference")
old = prior.old
changed_days = prior.changed_days


def folder_of(root):
    return Path(root) / BASE / "teacher"


def select(fit, additions, transfer):
    excluded = set(additions) | set(transfer)
    verify(
        len(fit) == len(set(fit)) == 38
        and len(additions) == 12
        and len(transfer) == 4
        and len(excluded) == 16
        and tuple(s for s in fit if s not in excluded) == SITES,
        "B27 frozen ordered concentration coverage",
    )
    return SITES


def roster(phase, shard=None):
    if phase == "pilot":
        verify(shard is None, "one B27 pilot")
        return SITES[:1]
    if phase == "batch":
        verify(shard in range(3), "three B27 teacher shards")
        return SITES[1:][shard::3]
    verify(phase in ("finalize", "verify") and shard is None, "B27 complete roster")
    return SITES


def parent_records(root, ident, data):
    """Read the pinned B23/B15 receipts using unchanged six-year rows, even in the B15 expanded catalog."""
    root = Path(root)
    folder = prior.folder_of(root)
    verify(read_json(folder / "complete.json") == dict(run=B23_TEACHER, sites=58), "B27 B23 teacher seal")
    teacher = read_json(folder / "run.json", B23_TEACHER)
    spec = read_json(folder / "contract.json", teacher["contract"])
    verify(
        teacher["protocol"] == spec["protocol"] == prior.PLAN_SHA
        and teacher["selection"] == spec["selection"] == prior.SELECTION
        and teacher["runtime"] == spec["runtime"] == ident
        and teacher["physics"] == spec["physics"] == PHYSICS
        and teacher["source"] == spec["source"] == scripts(prior.SOURCES)
        and teacher["summary"] == prior.summarize(teacher["sites"])
        and teacher["summary"]["zero_controls"] == 58
        and teacher["summary"]["new_labels"] == 230
        and list(teacher["sites"]) == spec["sites"]
        and set(data.rows) == set(spec["sites"])
        and all(prior.declared_input(root, data, s) == spec["inputs"][s] for s in spec["sites"])
        and prior.verification_seal(root, teacher, B23_TEACHER) == B23_VERIFICATION,
        "B27 original B23 selection, source and full readback",
    )
    selection = root / BASE.parent / "expand/teacher"
    marker = read_json(selection / "selection-complete.json")
    verify(marker["sha256"] == B15_SELECTION, "B27 B15 selection seal")
    expansion = read_json(selection / "selection.json", B15_SELECTION)
    verify(expansion["reference"] == B1_SELECTION, "B27 B1 transfer roster")
    select(spec["fit"], expansion["order"], expansion["transfer"])
    for site in SITES:
        row = teacher["sites"][site]
        verify(
            row["site"] == site
            and row["role"] == "fit"
            and row["status"] == "admitted"
            and row["zero_control"] is True
            and tuple(row["arms"]) == ("1.2",)
            and tuple(row["arms"]["1.2"]) == tuple(ARMS),
            (site, "B27 requires the admitted B23 high-concentration station"),
        )
    return teacher, spec


def contract(root, ident, data):
    verify(
        sha(PLAN) == PLAN_SHA and ident["backend"] == "cpu" and ident["x64"] and not ident["disable_jit"],
        "B27 registered protocol and numeric runtime",
    )
    teacher, spec = parent_records(root, ident, data)
    return dict(
        format=1,
        protocol=PLAN_SHA,
        physics=PHYSICS,
        runtime=ident,
        source=scripts(SOURCES),
        selection=prior.SELECTION,
        parent=dict(
            teacher=B23_TEACHER,
            verification=B23_VERIFICATION,
            contract=teacher["contract"],
            expansion=B15_SELECTION,
            transfer=B1_SELECTION,
        ),
        sites=list(SITES),
        days=DAYS,
        clock=CLOCK,
        years=list(prior.YEARS),
        arms=list(ARMS),
        factors=[1.0, FACTOR],
        multipliers={k: list(prior.native.ARMS[k]) for k in ARMS},
        inputs={s: spec["inputs"][s] for s in SITES},
        prior_rows={s: teacher["sites"][s] for s in SITES},
    )


def frozen_contract(root, ident, data, pilot=False):
    expected = contract(root, ident, data)
    path = folder_of(root) / "contract.json"
    if pilot and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, expected)
    verify(read_json(path) == expected, "B27 frozen input changed")
    return expected, sha(path)


def source_for(root, spec, site):
    """Authenticate the original source and the selected B23 control/high labels through its existing receipt checker."""
    source = prior.source_input(root, spec["inputs"][site], site)
    parent = spec["prior_rows"][site]
    folder = Path(root) / parent["folder"]
    verify(folder.resolve().is_relative_to(prior.folder_of(root).resolve()), "B27 parent station path")
    old_spec = read_json(prior.folder_of(root) / "contract.json", spec["parent"]["contract"])
    receipt, stamp = prior.inspect_attempt(
        folder,
        prior.header(old_spec, spec["parent"]["contract"], site, parent["number"]),
        old_spec,
        source,
        rehash=False,
    )
    verify(
        stamp == parent["receipt"]
        and receipt["report"] == parent["report"]
        and receipt["status"] == "admitted"
        and receipt["zero_control"]
        and receipt["arms"] == parent["arms"],
        "B27 prior zero-control and high-concentration receipts",
    )
    return source


def origin_for(source, site):
    overlay = dict(
        protocol=PLAN_SHA,
        site=site,
        parent=source["origin"]["case"],
        forcing=source["origin"]["forcing"],
        annual=source["co2"],
        factors=["1.0", KEY],
        prior=B23_TEACHER,
    )
    key = digest(json.dumps(overlay, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8"))
    return dict(source["origin"], case=key, co2_overlay=overlay)


def header(spec, stamp, site, number):
    return dict(
        protocol=PLAN_SHA,
        contract=stamp,
        site=site,
        attempt=number,
        original=spec["inputs"][site],
        prior={k: spec["prior_rows"][site][k] for k in ("receipt", "report", "arms", "zero_control")},
    )


def new_record(ids, spec, stamp, site, number):
    return dict(
        **ids,
        format=1,
        days=DAYS,
        runtime=spec["runtime"],
        environment=ENV,
        affinity=[ids["cpu"]],
        source=scripts(old.PHYSICAL_SOURCE),
        script=scripts(("daily_labels",)),
        caller=scripts(CALLER),
        coverage=header(spec, stamp, site, number),
        parameter_axes=list(prior.PARAMS),
        exposures={},
        control=None,
        arms={},
        failures={},
        readbacks={},
    )


def run_arms(folder, run, data, site, source, compiler, proc, started):
    import jax

    case = data.case(site, 6)
    prior.check_case(case, source)
    original = old.original_target(data, site, case, source)
    run["source_fields"] = sorted(original)
    write(folder / "run.json", run)
    current = None
    for factor, arm in JOBS:
        key, name = prior.factor_key(factor), prior.arm_key(factor, arm)
        c, t = process_time(), perf_counter()
        params = np.asarray(case.params) * np.asarray(prior.native.ARMS[arm], dtype=np.float64)
        metrics = dict(
            factor=factor,
            arm=arm,
            parameters=params.tolist(),
            multipliers=list(prior.native.ARMS[arm]),
            arjv=float(case.site.arjv),
        )
        prior.check_parameters(metrics, source, arm)
        phase = "exposure"
        end = daily = z = fields = loaded = None
        try:
            if key != current:
                days = changed_days(case.days, factor)
                proof = prior.exposure(case.days, days, factor, source)
                verify(proof == prior.expected_exposure(source, factor), "B27 actual registered CO2")
                values = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, days)))
                np.testing.assert_array_equal(jax.device_get(values[3].air.ccanopy), days.air.ccanopy)
                run["exposures"][key] = proof
                current = key
                write(folder / "run.json", run)
            metrics["exposure"] = run["exposures"][key]["physical"]["sha"]
            phase = "compile"
            executable, build = compiler.get(values)
            phase = "physical transition"
            (end, (daily, z)), timing = prior.execute(
                executable, values[0], values[1], jax.device_put(params), values[3]
            )
            end, daily, z = jax.device_get((end, daily, z))
            phase = "native audit"
            fields = prior.package.flatten(daily)
            verify(not (fields.keys() & z.keys()), "B27 native label collision")
            fields.update(z)
            verify(sorted(fields) == run["source_fields"], "B27 complete native label schema")
            metrics.update(build=build, timing=timing)
            metrics = prior.evaluate_fields(case, days, fields, end, source, metrics)
            prior.check_metrics(metrics, source, arm)
            phase = "publication"
            prior.peak(proc)
            if name == CONTROL:
                phase = "zero change"
                prior.zero_control(folder, run, metrics, fields, original, source)
                run["control"].update(cpu_s=process_time() - c, wall_s=perf_counter() - t)
            else:
                run.update(**old.measurements(proc, started))
                prior.commit_arm(folder, run, name, fields, metrics)
                phase = "public label readback"
                loaded, proof = prior.labels(folder, run["origin"], name, days)
                verify(proof["daily"] == run["arms"][name]["sha"], "B27 published SHA")
                np.testing.assert_array_equal(proof["parameters"], params)
                prior.native.validate(loaded, days.end_clock, case.state)
                old.compare_readback(fields, loaded)
                prior.peak(proc)
                run["readbacks"][name] = dict(
                    sha=proof["daily"],
                    parameters=proof["parameters"],
                    fields=sorted(loaded),
                    exposure=metrics["exposure"],
                    exact=True,
                    cpu_s=process_time() - c,
                    wall_s=perf_counter() - t,
                )
            run.update(**old.measurements(proc, started))
            write(folder / "run.json", run)
            print(site, name, "verified", round(run["peak_mib"], 2), flush=True)
        except Exception as exc:
            state = old.error_kind(exc, phase)
            if phase == "zero change" and run["control"] and not run["control"]["comparison"]["failed"]:
                state = "technical_failed"
            run["failures"][name] = dict(
                **{k: metrics[k] for k in ("factor", "arm", "parameters", "multipliers", "arjv")},
                status=state,
                phase=phase,
                reason=f"{type(exc).__name__}: {exc}",
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
            )
            run.update(**old.measurements(proc, started))
            write(folder / "run.json", run)
            print(site, name, state, run["failures"][name]["reason"], flush=True)
            if state == "technical_failed":
                break
        finally:
            if name == CONTROL:
                del original
            del end, daily, z, fields, loaded


def mapped_arms(run):
    answer = {}
    for f, arm in JOBS[1:]:
        key = prior.arm_key(f, arm)
        if key in run["readbacks"]:
            answer.setdefault(prior.factor_key(f), {})[arm] = run["arms"][key]["sha"]
    return answer


def zero_passed(run):
    return bool(run["control"] and run["control"]["certified"] and CONTROL not in run["failures"])


def outcome(run, interrupted=False):
    if any(v["status"] == "physical_failed" for v in run["failures"].values()) or (
        run["control"] and run["control"]["comparison"]["failed"]
    ):
        return "physical_failed"
    expected = LABELS[1:]
    if interrupted or run.get("technical_failure") or run["failures"] or not zero_passed(run):
        return "technical_failed"
    return "admitted" if tuple(run["readbacks"]) == expected else "technical_failed"


def unfinished(run):
    keys = LABELS
    seen = set(run["arms"]) | set(run["failures"])
    if run["control"] is not None:
        seen.add(CONTROL)
    unverified = [key for key in keys[1:] if key in run["arms"] and key not in run["readbacks"]]
    if run["control"] and not zero_passed(run):
        unverified.insert(0, CONTROL)
    return [key for key in keys if key not in seen], unverified


def attempt_receipt(folder, start, run, *, interrupted, reason, measure):
    files = old.file_inventory(folder)
    status = outcome(run, interrupted) if run else "technical_failed"
    if reason is None and status != "admitted":
        reason = "; ".join(f"{k}: {v['reason']}" for k, v in run["failures"].items()) or "incomplete physical labels"
    unattempted, unverified = unfinished(run) if run else (list(LABELS), [])
    answer = dict(
        start=start,
        status=status,
        reason=reason,
        interrupted=interrupted,
        report=files.get("run.json", {}).get("sha"),
        zero_control=zero_passed(run) if run else False,
        arms=mapped_arms(run) if run else {},
        failures=run["failures"] if run else {},
        unattempted=unattempted,
        unverified=unverified,
        files=files,
        bytes=sum(x["bytes"] for x in files.values()),
        **measure(),
    )
    verify(not (folder / "attempt.json").exists(), "B27 attempt already sealed")
    write(folder / "attempt.json", answer)
    return answer


def recover_interruption(folder, expected):
    path = folder / "start.json"
    if path.exists():
        start = read_json(path)
        verify(start["header"] == expected, "interrupted input identity")
    else:
        start = dict(header=expected, identity=None)
    run = read_json(folder / "run.json") if (folder / "run.json").exists() else None
    last = {k: run[k] for k in ("cpu_s", "wall_s", "peak_mib", "private_mib") if run and k in run}
    measurement = dict(cpu_s=None, wall_s=None, peak_mib=None, private_mib=None, last_measured=last)
    return attempt_receipt(
        folder, start, run, interrupted=True, reason="interrupted before terminal receipt", measure=lambda: measurement
    )


def process_attempt(args, spec, stamp, site, data, compiler, proc, ids, number):
    folder = args.output / "sites" / site / f"attempt-{number:04d}"
    folder.mkdir(parents=True, exist_ok=False)
    started = process_time(), perf_counter()
    start = dict(header=header(spec, stamp, site, number), identity=ids, environment=ENV, affinity=proc.cpu_affinity())
    write(folder / "start.json", start)
    record = new_record(ids, spec, stamp, site, number)
    write(folder / "run.json", record)
    reason = None
    try:
        source = source_for(args.root, spec, site)
        record.update(original=source, origin=origin_for(source, site))
        write(folder / "run.json", record)
        run_arms(folder, record, data, site, source, compiler, proc, started)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        record["technical_failure"] = reason
    record.update(**old.measurements(proc, started))
    write(folder / "run.json", record)
    receipt = attempt_receipt(
        folder, start, record, interrupted=False, reason=reason, measure=lambda: old.measurements(proc, started)
    )
    print(site, receipt["status"], f"attempt={number}", round(receipt["cpu_s"], 2), flush=True)
    return receipt


def check_run(run, expected, spec, source, files):
    verify(
        run["format"] == 1
        and run["days"] == DAYS
        and run["coverage"] == expected
        and run["runtime"] == spec["runtime"]
        and run["physics"] == spec["physics"]
        and run["source"] == scripts(old.PHYSICAL_SOURCE)
        and run["script"] == scripts(("daily_labels",))
        and run["caller"] == scripts(CALLER)
        and run["parameter_axes"] == list(prior.PARAMS)
        and run["environment"] == ENV
        and run["affinity"] == [run["cpu"]]
        and run["backend"] == "cpu"
        and run["precision"] == "float64",
        "B27 public label manifest",
    )
    jobs = JOBS
    keys = LABELS
    exposures = list(dict.fromkeys(prior.factor_key(f) for f, _ in jobs))
    for group, valid in (
        (run["exposures"], exposures),
        (run["arms"], keys[1:]),
        (run["readbacks"], keys[1:]),
        (run["failures"], keys),
    ):
        verify(list(group) == [k for k in valid if k in group], "B27 registered trajectory order")
    verify(run["readbacks"].keys() <= run["arms"].keys(), "readback without published label")
    if "original" not in run:
        verify(
            not (run["exposures"] or run["control"] or run["arms"] or run["failures"] or run["readbacks"])
            and "origin" not in run,
            "unverified B27 original inputs",
        )
        return
    verify(
        run["original"] == source
        and run["origin"] == origin_for(source, expected["site"])
        and source["origin"]["bundle"]["package"] == spec["runtime"]["source_sha256"],
        "B27 original or overlay identity",
    )
    if run["exposures"]:
        verify(
            run["source_fields"] == sorted(set(run["source_fields"])) and run["source_fields"], "source label schema"
        )
    for key, proof in run["exposures"].items():
        verify(proof == prior.expected_exposure(source, prior.FACTORS[key]), "B27 changed actual exposure")
    if run["control"] is not None:
        m = run["control"]["metrics"]
        verify(m["exposure"] == run["exposures"]["1.0"]["physical"]["sha"], "B27 base exposure")
        prior.check_control(run["control"], source, files)
        verify(
            set(run["control"]["original_fields"]) == set(run["source_fields"]), "zero-control complete source schema"
        )
    for factor, arm in jobs:
        label = prior.arm_key(factor, arm)
        if label in run["arms"]:
            m = run["arms"][label]
            prior.check_metrics(m, source, arm)
            verify(
                m["factor"] == factor
                and m["arm"] == arm
                and m["exposure"] == run["exposures"][prior.factor_key(factor)]["physical"]["sha"]
                and m["sha"] == files[label + ".npz"]["sha"],
                "published B27 arm identity",
            )
        if label in run["failures"]:
            fail = run["failures"][label]
            prior.check_parameters(fail, source, arm)
            verify(
                fail["factor"] == factor
                and fail["arm"] == arm
                and fail["status"] in ("physical_failed", "technical_failed")
                and fail["reason"]
                and (fail["status"] != "physical_failed" or label not in run["arms"]),
                "B27 failed trajectory evidence",
            )
        if label in run["readbacks"]:
            proof = run["readbacks"][label]
            m = run["arms"][label]
            verify(
                proof["sha"] == m["sha"]
                and proof["parameters"] == m["parameters"]
                and proof["exposure"] == m["exposure"]
                and proof["exact"] is True
                and proof["fields"] == run["source_fields"]
                and set(m["range"]) <= set(proof["fields"]),
                "B27 full public readback proof",
            )


def inspect_attempt(folder, expected, spec, source, *, rehash=False):
    receipt = read_json(folder / "attempt.json")
    old.verify_inventory(folder, receipt["files"], rehash=rehash)
    files = receipt["files"]
    start = receipt["start"]
    if "start.json" in files:
        verify(read_json(folder / "start.json", files["start.json"]["sha"]) == start, "B27 start bytes")
        verify(
            start["header"] == expected
            and start["identity"]["physics"] == spec["physics"]
            and start["identity"]["backend"] == "cpu"
            and start["identity"]["precision"] == "float64"
            and start["environment"] == ENV
            and start["affinity"] == [start["identity"]["cpu"]],
            "B27 start identity",
        )
    else:
        verify(
            start == dict(header=expected, identity=None) and receipt["interrupted"] and "run.json" not in files,
            "unstamped attempt",
        )
    report = files.get("run.json", {}).get("sha")
    verify(receipt["report"] == report, "B27 run digest")
    if report is None:
        run = None
        state, arms, failures, zero = "technical_failed", {}, {}, False
        missing, unverified = list(LABELS), []
    else:
        run = read_json(folder / "run.json", report)
        check_run(run, expected, spec, source, files)
        verify(run["cpu"] == start["identity"]["cpu"], "B27 attempt CPU identity")
        state, arms, failures, zero = (
            outcome(run, receipt["interrupted"]),
            mapped_arms(run),
            run["failures"],
            zero_passed(run),
        )
        missing, unverified = unfinished(run)
    verify(
        receipt["status"] == state
        and receipt["zero_control"] == zero
        and receipt["arms"] == arms
        and receipt["failures"] == failures
        and receipt["unattempted"] == missing
        and receipt["unverified"] == unverified
        and receipt["bytes"] == sum(v["bytes"] for v in files.values())
        and (state == "admitted") == (receipt["reason"] is None)
        and all(
            v is None or np.isfinite(v) and v >= 0.0
            for v in (receipt[k] for k in ("cpu_s", "wall_s", "peak_mib", "private_mib"))
        ),
        "B27 terminal attempt",
    )
    return receipt, sha(folder / "attempt.json")


def site_summary(root, output, spec, stamp, site, *, rehash=False):
    source = source_for(root, spec, site)
    attempts = old.attempt_paths(output, site)
    verify(attempts, ("B27 missing station", site))
    history = []
    for i, folder in enumerate(attempts, 1):
        receipt, key = inspect_attempt(folder, header(spec, stamp, site, i), spec, source, rehash=rehash)
        verify(i == len(attempts) or receipt["status"] == "technical_failed", "retry following a physical terminal")
        history.append(
            dict(
                number=i,
                receipt=key,
                folder=old.relative(root, folder),
                bytes=receipt["bytes"] + (folder / "attempt.json").stat().st_size,
                **{
                    k: receipt[k]
                    for k in (
                        "status",
                        "report",
                        "zero_control",
                        "arms",
                        "reason",
                        "cpu_s",
                        "wall_s",
                        "peak_mib",
                        "private_mib",
                    )
                },
            )
        )
    return dict(site=site, role="fit", group="fit", **history[-1], attempts=history)


def process_site(args, spec, stamp, site, data, compiler, proc, ids):
    folders = old.attempt_paths(args.output, site)
    if folders:
        for i, folder in enumerate(folders, 1):
            if not (folder / "attempt.json").exists():
                verify(i == len(folders), "previous B27 attempt unfinished")
                recover_interruption(folder, header(spec, stamp, site, i))
        prior = site_summary(args.root, args.output, spec, stamp, site)
        if prior["status"] != "technical_failed":
            print(site, prior["status"], "already terminal", flush=True)
            return
    process_attempt(args, spec, stamp, site, data, compiler, proc, ids, len(folders) + 1)


def complete_sites(root, output, spec, stamp):
    index = output / "sites"
    verify(index.is_dir() and {p.name for p in index.iterdir()} == set(spec["sites"]), "complete B27 station roster")
    return {s: site_summary(root, output, spec, stamp, s) for s in spec["sites"]}


def pilots_ready(root, output, spec, stamp):
    for site in SITES[:1]:
        row = site_summary(root, output, spec, stamp, site, rehash=True)
        verify(row["status"] == "admitted", ("B27 pilot must be admitted", site))


def read(root, row, case, factor, arm):
    """Read a successful public label after authenticating the original case and exact CO2 overlay."""
    key, name = prior.factor_key(factor), prior.arm_key(factor, arm)
    verify(
        key == KEY and row["role"] == "fit" and row["status"] == "admitted" and arm in row["arms"].get(key, {}),
        "B27 new label did not complete",
    )
    folder = Path(root) / row["folder"]
    verify(folder.resolve().is_relative_to(folder_of(root).resolve()), "B27 teacher label path")
    manifest = read_json(folder / "run.json", row["report"])
    source = manifest["original"]
    verify(
        manifest["coverage"]["site"] == row["site"]
        and row["group"] == "fit"
        and manifest["coverage"]["protocol"] == PLAN_SHA
        and manifest["origin"] == origin_for(source, row["site"])
        and manifest["caller"] == scripts(CALLER),
        "B27 station, role or overlay",
    )
    prior.check_case(case, source)
    adjusted = changed_days(case.days, factor)
    co2 = prior.exposure(case.days, adjusted, factor, source, check_network=False)
    verify(manifest["exposures"][key] == co2, "B27 derived input concentration")
    m, receipt = manifest["arms"][name], manifest["readbacks"][name]
    prior.check_metrics(m, source, arm)
    verify(
        m["factor"] == prior.FACTORS[key]
        and m["arm"] == arm
        and m["exposure"] == receipt["exposure"] == co2["physical"]["sha"]
        and m["sha"] == receipt["sha"] == row["arms"][key][arm]
        and receipt["exact"]
        and row["zero_control"] == zero_passed(manifest),
        "B27 arm concentration or label proof",
    )
    fields, proof = prior.labels(folder, manifest["origin"], name, adjusted)
    verify(proof["report"] == row["report"] and proof["daily"] == row["arms"][key][arm], "B27 label hash")
    np.testing.assert_array_equal(proof["parameters"], m["parameters"])
    prior.native.validate(fields, adjusted.end_clock, case.state)
    verify(sorted(fields) == receipt["fields"] == manifest["source_fields"], "B27 full target fields")
    return np.asarray(proof["parameters"], dtype=np.float64), fields


def verify_site(root, spec, stamp, data, site, row):
    source = source_for(root, spec, site)
    case = data.case(site, 6)
    prior.check_case(case, source)
    original = old.original_target(data, site, case, source)
    details = []
    for attempt in row["attempts"]:
        folder = Path(root) / attempt["folder"]
        receipt, key = inspect_attempt(folder, header(spec, stamp, site, attempt["number"]), spec, source, rehash=True)
        verify(key == attempt["receipt"], "B27 verification attempt digest")
        result = dict(
            number=attempt["number"],
            receipt=key,
            status=receipt["status"],
            arms={},
            zero=dict(status="unattempted", certified=False),
        )
        if receipt["report"] is not None:
            run = read_json(folder / "run.json", receipt["report"])
            for f, proof in run["exposures"].items():
                adjusted = changed_days(case.days, prior.FACTORS[f])
                verify(
                    proof == prior.exposure(case.days, adjusted, prior.FACTORS[f], source),
                    "independent B27 input exposure",
                )
            if "source_fields" in run:
                verify(run["source_fields"] == sorted(original), "original full native schema")
            result["zero"] = prior.verify_control(folder, run, case, source, original)
            for factor, arm in JOBS[1:]:
                label = prior.arm_key(factor, arm)
                if label not in run["arms"]:
                    continue
                f = prior.factor_key(factor)
                adjusted = changed_days(case.days, factor)
                try:
                    fields, readback = prior.labels(folder, run["origin"], label, adjusted)
                    metrics = run["arms"][label]
                    verify(
                        readback["daily"] == metrics["sha"] and sorted(fields) == sorted(original),
                        "independent B27 new label",
                    )
                    np.testing.assert_array_equal(readback["parameters"], metrics["parameters"])
                    prior.verify_saved_metrics(fields, case, adjusted, metrics, source, arm)
                    if label in run["readbacks"]:
                        verify(sorted(fields) == run["readbacks"][label]["fields"], "B27 readback field names")
                    info = dict(status="checked", sha=readback["daily"], report=readback["report"], fields=len(fields))
                    del fields
                except Exception as exc:
                    if label in run["readbacks"]:
                        raise
                    info = dict(status="previously_unverified", reason=f"{type(exc).__name__}: {exc}")
                result["arms"].setdefault(f, {})[arm] = info
        details.append(result)
    return dict(role=row["role"], group=row["group"], status=row["status"], attempts=details)


def summarize(rows):
    all_attempts = [a for row in rows.values() for a in row["attempts"]]
    return dict(
        counts={status: sum(row["status"] == status for row in rows.values()) for status in old.TERMINAL},
        zero_controls=sum(row["zero_control"] for row in rows.values()),
        new_labels=sum(len(arms) for row in rows.values() for arms in row["arms"].values()),
        factor_labels={key: sum(len(row["arms"].get(key, {})) for row in rows.values()) for key in (KEY,)},
        attempts=len(all_attempts),
        bytes=sum(a["bytes"] for a in all_attempts),
        attempt_cpu_s=sum(a["cpu_s"] or 0.0 for a in all_attempts),
        attempt_wall_s=sum(a["wall_s"] or 0.0 for a in all_attempts),
        unknown_cost_attempts=sum(a["cpu_s"] is None for a in all_attempts),
        peak_mib=max((a["peak_mib"] or 0.0 for a in all_attempts), default=0.0),
        private_mib=max((a["private_mib"] or 0.0 for a in all_attempts), default=0.0),
    )


def collect(args, spec, stamp, data, proc, ids, started):
    name = "pilot" if args.phase == "pilot" else f"batch-{args.shard}"
    parent = args.output / "workers" / name
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / f"attempt-{len(list(parent.iterdir())) + 1:04d}"
    folder.mkdir(exist_ok=False)
    scheduled = list(roster(args.phase, args.shard))
    report = dict(
        **ids,
        contract=stamp,
        runtime=spec["runtime"],
        source=spec["source"],
        environment=ENV,
        affinity=proc.cpu_affinity(),
        phase=args.phase,
        shard=args.shard,
        scheduled=scheduled,
        status="running",
        sites={},
        reason=None,
        **old.measurements(proc, started),
    )
    path = folder / "run.json"
    write(path, report)
    current = None
    try:
        if args.phase == "batch":
            pilots_ready(args.root, args.output, spec, stamp)
        compiler = prior.Compiler()
        for site in scheduled:
            current = site
            process_site(args, spec, stamp, site, data, compiler, proc, ids)
            attempt = old.attempt_paths(args.output, site)[-1]
            receipt = read_json(attempt / "attempt.json")
            report["sites"][site] = dict(
                folder=old.relative(args.root, attempt),
                receipt=sha(attempt / "attempt.json"),
                status=receipt["status"],
                report=receipt["report"],
            )
            report.update(**old.measurements(proc, started))
            write(path, report)
        current = None
        verify(
            frozen_contract(args.root, spec["runtime"], data)[1] == stamp and proc.cpu_affinity() == [args.cpu],
            "B27 collection contract or CPU changed",
        )
        if args.phase == "pilot":
            pilots_ready(args.root, args.output, spec, stamp)
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="failed", current=current, reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(**old.measurements(proc, started))
        write(path, report)


def worker_inventory(root, output, spec, stamp, rows):
    root = Path(root)
    index = output / "workers"
    slots = {"pilot": ("pilot", None), **{f"batch-{i}": ("batch", i) for i in range(3)}}
    verify(index.is_dir() and {p.name for p in index.iterdir()} == set(slots), "B27 four worker slots")
    history = {}
    for name, (phase, shard) in slots.items():
        history[name] = []
        folders = sorted((index / name).iterdir())
        verify(folders, "worker has no attempt")
        for i, folder in enumerate(folders, 1):
            verify(
                folder.is_dir()
                and folder.name == f"attempt-{i:04d}"
                and all(p.is_file() and p.name in ("run.json", "run.tmp") for p in folder.iterdir()),
                "worker attempt files",
            )
            files = old.file_inventory(folder)
            row = dict(folder=old.relative(root, folder), files=files)
            if "run.json" in files:
                r = read_json(folder / "run.json", files["run.json"]["sha"])
                scheduled = list(roster(phase, shard))
                verify(
                    r["contract"] == stamp
                    and r["runtime"] == spec["runtime"]
                    and r["source"] == spec["source"]
                    and r["physics"] == spec["physics"]
                    and r["environment"] == ENV
                    and r["affinity"] == [r["cpu"]]
                    and r["phase"] == phase
                    and r["shard"] == shard
                    and r["scheduled"] == scheduled
                    and r["status"] in ("running", "complete", "failed")
                    and (r["status"] == "failed") == bool(r["reason"])
                    and list(r["sites"]) == scheduled[: len(r["sites"])]
                    and (r["status"] != "complete" or list(r["sites"]) == scheduled)
                    and all(0 <= r[k] < float("inf") for k in ("cpu_s", "wall_s", "peak_mib", "private_mib")),
                    "B27 worker receipt",
                )
                for site, reported in r["sites"].items():
                    verify(
                        any(
                            all(reported[k] == x[k] for k in ("folder", "receipt", "status", "report"))
                            for x in rows[site]["attempts"]
                        ),
                        "worker site receipt changed",
                    )
                row.update(**{k: r[k] for k in ("status", "cpu_s", "wall_s", "peak_mib", "private_mib")})
            else:
                row.update(status="running", cpu_s=None, wall_s=None, peak_mib=None, private_mib=None)
            history[name].append(row)
    return history


def teacher_record(root, output, spec, stamp):
    rows = complete_sites(root, output, spec, stamp)
    verify(all(rows[s]["status"] == "admitted" for s in SITES[:1]), "B27 pilot gates")
    workers = worker_inventory(root, output, spec, stamp, rows)
    return dict(
        contract=stamp,
        protocol=PLAN_SHA,
        selection=spec["selection"],
        parent=spec["parent"],
        source=spec["source"],
        runtime=spec["runtime"],
        physics=PHYSICS,
        pilots={s: rows[s]["receipt"] for s in SITES[:1]},
        sites=rows,
        summary=summarize(rows),
        workers=workers,
        collection_costs=old.worker_costs(workers),
    )


def teacher_seal(root, ident, data):
    output = folder_of(root)
    spec, stamp = frozen_contract(root, ident, data)
    marker = read_json(output / "complete.json")
    record = read_json(output / "run.json", marker["run"])
    expected = teacher_record(root, output, spec, stamp)
    verify(
        marker == dict(run=marker["run"], sites=len(spec["sites"]))
        and list(record["sites"]) == spec["sites"]
        and all(record[k] == v for k, v in expected.items()),
        "B27 full teacher seal",
    )
    return record, marker["run"]


def finalize(args, spec, stamp, data, proc, ids, started):
    if (args.output / "complete.json").exists():
        return teacher_seal(args.root, spec["runtime"], data)
    record = teacher_record(args.root, args.output, spec, stamp)
    path = args.output / "run.json"
    if path.exists():
        previous = read_json(path)
        verify(all(previous[k] == v for k, v in record.items()), "B27 unfinished finalization changed")
    else:
        write(path, {**ids, **record, "finalization": old.measurements(proc, started)})
    write(args.output / "complete.json", dict(run=sha(path), sites=len(spec["sites"])))
    return teacher_seal(args.root, spec["runtime"], data)


def verification(args, spec, stamp, data, proc, ids, started):
    record, key = teacher_seal(args.root, spec["runtime"], data)
    output = args.output / "verification"
    output.mkdir(parents=True, exist_ok=True)
    folder = output / f"attempt-{len(list(output.iterdir())) + 1:04d}"
    folder.mkdir(exist_ok=False)
    result = dict(
        **ids,
        teacher=key,
        contract=stamp,
        protocol=PLAN_SHA,
        selection=spec["selection"],
        parent=spec["parent"],
        source=spec["source"],
        runtime=spec["runtime"],
        sites={},
    )
    current = None
    write(folder / "run.json", {**result, **old.measurements(proc, started)})
    try:
        for site, row in record["sites"].items():
            current = site
            c, t = process_time(), perf_counter()
            item = verify_site(args.root, spec, stamp, data, site, row)
            item.update(cpu_s=process_time() - c, wall_s=perf_counter() - t)
            result["sites"][site] = item
            prior.peak(proc)
            write(folder / "run.json", {**result, **old.measurements(proc, started)})
            print("verify", site, row["status"], flush=True)
        current = None
        verify(
            list(result["sites"]) == spec["sites"]
            and teacher_seal(args.root, spec["runtime"], data)[1] == key
            and proc.cpu_affinity() == [args.cpu],
            "full independent B27 readback",
        )
        result.update(**old.measurements(proc, started))
        write(folder / "run.json", result)
        write(folder / "complete.json", dict(run=sha(folder / "run.json"), sites=len(result["sites"])))
        print("verified", key, sha(folder / "run.json"), result["cpu_s"], flush=True)
    except Exception as exc:
        write(
            folder / "failure.json",
            {**result, **old.measurements(proc, started), "current": current, "reason": repr(exc)},
        )
        raise


def verification_seal(root, teacher, teacher_key):
    paths = sorted((folder_of(root) / "verification").glob("attempt-*/complete.json"))
    verify(paths, "B27 independent full-array verification required")
    marker = read_json(paths[0])
    check = read_json(paths[0].parent / "run.json", marker["run"])
    verify(
        marker == dict(run=marker["run"], sites=len(teacher["sites"]))
        and check["teacher"] == teacher_key
        and check["contract"] == teacher["contract"]
        and check["protocol"] == PLAN_SHA
        and check["selection"] == teacher["selection"]
        and check["parent"] == teacher["parent"]
        and check["source"] == teacher["source"]
        and check["runtime"] == teacher["runtime"]
        and list(check["sites"]) == list(teacher["sites"])
        and not (paths[0].parent / "failure.json").exists(),
        "B27 independent verification seal",
    )
    for site, row in teacher["sites"].items():
        proof = check["sites"][site]
        verify(
            (proof["role"], proof["group"], proof["status"]) == (row["role"], row["group"], row["status"])
            and len(proof["attempts"]) == len(row["attempts"]),
            "B27 verified station and attempts",
        )
        for a, q in zip(row["attempts"], proof["attempts"], strict=True):
            verify(
                (a["number"], a["receipt"], a["status"]) == (q["number"], q["receipt"], q["status"])
                and a["zero_control"] == q["zero"]["certified"],
                "B27 checked attempt/zero proof",
            )
            for f, arms in a["arms"].items():
                for name, sha_value in arms.items():
                    evidence = q["arms"][f][name]
                    verify(
                        evidence["status"] == "checked"
                        and evidence["sha"] == sha_value
                        and evidence["report"] == a["report"]
                        and evidence["fields"] > 0,
                        "B27 checked new label proof",
                    )
    return marker["run"]


def sealed(root, ident, data):
    """Return all fixed station records and compact teacher/verification evidence."""
    teacher, teacher_key = teacher_seal(root, ident, data)
    checked = verification_seal(root, teacher, teacher_key)
    return teacher["sites"], dict(
        selection=teacher["selection"],
        parent=teacher["parent"],
        all_admitted=all(row["status"] == "admitted" for row in teacher["sites"].values()),
        teacher=teacher_key,
        verification=checked,
        contract=teacher["contract"],
        protocol=PLAN_SHA,
        source=teacher["source"],
        runtime=ident,
        summary=teacher["summary"],
    )


def run(args):
    started = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    prior.trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == folder_of(args.root).resolve()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B27 local runtime and output",
    )
    data = prior.trace.inputs(args.root, ident)
    data.cache_size = 1
    spec, stamp = frozen_contract(args.root, ident, data, args.phase == "pilot")
    if args.phase in ("pilot", "batch"):
        verify(not (args.output / "complete.json").exists(), "B27 teacher already sealed")
        collect(args, spec, stamp, data, proc, ids, started)
    elif args.phase == "finalize":
        record, key = finalize(args, spec, stamp, data, proc, ids, started)
        print("complete", key, record["summary"], flush=True)
    else:
        verification(args, spec, stamp, data, proc, ids, started)
        sites, proof = sealed(args.root, ident, data)
        print("all", len(sites), proof["teacher"], proof["verification"], flush=True)


if __name__ == "__main__":
    run(cli)
