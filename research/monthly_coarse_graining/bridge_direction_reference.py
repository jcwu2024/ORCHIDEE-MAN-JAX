"""B18: acquire single-parameter native teacher labels on the frozen six-year training sites."""

import argparse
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
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--phase", choices=("pilot", "batch", "finalize", "verify"), required=True)
    parser.add_argument("--shard", type=int, choices=range(4))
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

from . import bridge_direction_plan as plan
from . import bridge_trace as trace
from . import compact_package as package
from . import daily_labels as native
from . import panel_directions as directions
from . import shared_data
from .compact_audit import read_json, sha
from .compact_run import PARAMS, audit, execute
from .daily_fit import labels
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .panel_labels import Compiler, commit_arm, peak

BASE = plan.BASE
PLAN = Path(__file__).with_name("BRIDGE_DIRECTION_PROTOCOL.md")
PLAN_SHA = plan.PLAN_SHA
ARMS = plan.ARMS
DAYS = directions.DAYS
CLOCK = 35040
YEARS = tuple(range(1963, 1969))
PHYSICS = trace.replay.PHYSICS
SOURCES = tuple(
    dict.fromkeys(
        (
            *trace.SOURCES,
            *package.SOURCES,
            "panel_directions",
            "panel_labels",
            "compact_run",
            "daily_labels",
            "daily_fit",
            "shared_data",
            "training_catalog",
            "bridge_direction_plan",
            "bridge_direction_reference",
        )
    )
)
PHYSICAL_SOURCE = (*package.SOURCES, "compact_run")
CALLER = ("panel_directions", "bridge_direction_plan", "bridge_direction_reference")
TERMINAL = ("admitted", "physical_failed", "technical_failed")
ATOL = 1e-8
CLOSURES = ("live_gC", "npp_gC", "soil", "canopy", "evaporation", "energy")


def relative(root, path):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def folder_of(root):
    return Path(root) / BASE / "teacher"


def declared_input(root, data, site):
    kind, case_folder, label_folder, row = data.paths[(site, 6)]
    verify(
        row["site"] == site and row["status"] == "admitted" and "base" in row["arms"],
        (site, "original training admission"),
    )
    return dict(
        pool=kind,
        case_folder=relative(root, case_folder),
        label_folder=relative(root, label_folder),
        case_receipt=row["case_receipt"],
        case=row["case"],
        report=row["report"],
        base=row["arms"]["base"],
    )


def contract(root, ident, data):
    """Bind the registered selection, source versions and original six-year training rows."""
    frozen, digest = plan.selection(root, ident, data)
    new, diagnostic, fit = (frozen[k] for k in ("new", "diagnostic", "fit"))
    verify(
        sha(PLAN) == PLAN_SHA
        and len(new) == len(set(new)) == 46
        and len(data.rows) == 58
        and set(new) <= set(data.rows)
        and diagnostic == new[:8]
        and fit == new[8:]
        and tuple(ARMS) == tuple(k for k in directions.ARMS if k not in directions.LINKED)
        and DAYS == 2190
        and ident["backend"] == "cpu"
        and ident["x64"]
        and not ident["disable_jit"],
        "B18 frozen six-year training selection or runtime",
    )
    return dict(
        format=1,
        protocol=PLAN_SHA,
        selection=digest,
        runtime=ident,
        physics=PHYSICS,
        source=scripts(SOURCES),
        original=data.evidence,
        new=new,
        diagnostic=diagnostic,
        fit=fit,
        days=DAYS,
        years=list(YEARS),
        initial_clock=CLOCK,
        arms=list(ARMS),
        multipliers={k: list(directions.ARMS[k]) for k in ARMS},
        parameter_axes=list(PARAMS),
        inputs={site: declared_input(root, data, site) for site in new},
    )


def frozen_contract(root, ident, data, *, pilot=False):
    expected = contract(root, ident, data)
    folder = folder_of(root)
    path = folder / "contract.json"
    if pilot and not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        write(path, expected)
    verify(read_json(path) == expected, "B18 teacher contract changed")
    return expected, sha(path)


def role(contract, site):
    if site in contract["diagnostic"]:
        return "diagnostic"
    verify(site in contract["fit"], "site outside B18 teacher roster")
    return "fit"


def roster(contract, phase, shard=None):
    sites = contract["new"]
    if phase == "pilot":
        verify(shard is None, "pilot has no shard")
        return sites[:1]
    if phase == "batch":
        verify(shard in range(4), "four B18 teacher shards")
        return sites[1:][shard::4]
    verify(phase in ("finalize", "verify") and shard is None, "complete roster")
    return sites


def source_input(root, declared, site):
    """Check the original receipt and restart's actual parameters and ARJV, without opening new labels."""
    root = Path(root)
    case_folder = root / declared["case_folder"]
    labels_folder = root / declared["label_folder"]
    case_path = case_folder / "cases" / site
    label_path = labels_folder / "labels" / site
    admission = read_json(case_folder / "receipts" / (site + ".json"), declared["case_receipt"])
    meta = read_json(case_path / "case.json", declared["case"])
    weather = read_json(case_path / "weather/run.json", meta["weather"])
    original = read_json(label_path / "run.json", declared["report"])
    base = original["arms"]["base"]
    bundle = meta["bundle"]
    origin = dict(
        case=declared["case"],
        initial=meta["initial"],
        weather=meta["weather"],
        forcing=weather["forcing"],
        bundle=bundle,
        mode="control",
    )
    verify(
        meta["format"] == original["format"] == 1
        and original["days"] == DAYS
        and original["origin"] == origin
        and original["source"] == scripts(PHYSICAL_SOURCE)
        and original["script"] == scripts(("daily_labels",))
        and bundle["physics"] == PHYSICS
        and bundle["site_code"] == site
        and bundle["start"]["initial_clock"] == CLOCK
        and admission["status"] == "admitted"
        and admission["site"] == site
        and admission["group"] == "train"
        and admission["selection_sha256"] == bundle["panel_selection"]
        and admission["case_sha256"] == declared["case"]
        and admission["initial_sha256"] == meta["initial"]
        and admission["weather_sha256"] == meta["weather"]
        and admission["atmosphere_sha256"] == weather["forcing"]
        and [y["year"] for y in weather["years"]] == list(YEARS)
        and weather["counts"] == [365] * len(YEARS)
        and weather["inputs"] == {k: bundle[k] for k in ("physics", "deck", "config", "start")}
        and base["sha"] == declared["base"]
        and base["multipliers"] == [1.0] * 4,
        (site, "original source, calendar and base"),
    )
    # The authenticated restart supplies actual parameters even when the label consumer
    # is only checking receipts. Actual atmosphere and target arrays are checked
    # again by TrainingWindows.case and shared_data.reference on run and verify.
    restart = package.read_npz(case_path / "initial.npz", meta["initial"])
    params = restart["params"]
    arjv = restart["site.arjv"]
    verify(
        params.shape == (4,)
        and params.dtype == np.float64
        and np.isfinite(params).all()
        and (params > 0).all()
        and arjv.shape == ()
        and np.isfinite(arjv)
        and int(restart["column.clock"]) == CLOCK,
        "source restart parameters and clock",
    )
    for expected in (bundle["start"]["parameter_readback"], admission["checks"]["parameters"], base["parameters"]):
        np.testing.assert_array_equal(params, expected)
    annual = base["annual"]
    check_years(annual)
    return dict(
        origin=origin,
        parameters=params.tolist(),
        arjv=float(arjv),
        original=dict(
            report=declared["report"],
            daily=declared["base"],
            parameters=params.tolist(),
            name="base",
            bytes=(label_path / "base.npz").stat().st_size,
            annual=annual,
        ),
        atmosphere_bytes=(case_path / "weather/atmosphere.npz").stat().st_size,
    )


def check_case(case, source):
    verify(case.origin == source["origin"] and int(case.state.clock) == CLOCK, "same initial case")
    np.testing.assert_array_equal(case.params, source["parameters"])
    np.testing.assert_array_equal(case.site.arjv, source["arjv"])
    np.testing.assert_array_equal(case.days.end_clock, CLOCK + 48 * np.arange(1, DAYS + 1))
    np.testing.assert_array_equal(case.days.new_year, np.arange(DAYS) % 365 == 0)


def original_target(data, site, case, source):
    _, _, folder, row = data.paths[(site, 6)]
    params, fields = shared_data.reference(folder, row, case, "base")
    np.testing.assert_array_equal(params, source["parameters"])
    native.validate(fields, case.days.end_clock, case.state)
    return fields


def check_years(rows):
    verify(
        len(rows) == len(YEARS) and [(row["year"], row["days"]) for row in rows] == [(y, 365) for y in YEARS],
        "six complete physical years",
    )


def check_parameters(arm, source, name):
    verify(name in ARMS and arm["multipliers"] == list(directions.ARMS[name]), (name, "registered multipliers"))
    expected = np.asarray(source["parameters"], dtype=np.float64) * np.asarray(directions.ARMS[name], dtype=np.float64)
    np.testing.assert_array_equal(arm["parameters"], expected, err_msg=name)
    np.testing.assert_array_equal(arm["arjv"], source["arjv"], err_msg="fixed ARJV " + name)


def check_zero(control, source):
    verify(control["source"] == source["original"] and not control["failed"], "base zero-change control")
    fields = control["fields"]
    verify(
        {"zero_gpp_steps", "zero_gpp_days"} <= set(fields) and len(fields) > 2,
        "zero-control readout coverage",
    )
    for key, value in fields.items():
        if "max_abs" in value:
            verify(0.0 <= value["max_abs"] <= ATOL, (key, "zero-control tolerance"))
        else:
            verify(value["mismatches"] == 0, (key, "zero-control discrete equality"))
    verify(all(v["exact"] for v in fields.values()) == control["exact"], "zero-control exact flag")


def check_success(arm, source, name):
    check_parameters(arm, source, name)
    verify(
        arm["last_clock"] == CLOCK + DAYS * 48
        and set(arm["closure"]) == set(CLOSURES)
        and all(0.0 <= v < (1e-7 if k == "energy" else ATOL) for k, v in arm["closure"].items())
        and np.isfinite(arm["min_soil_K"]),
        (name, "original native closure"),
    )
    check_years(arm["annual"])
    verify(
        arm["annual_delta_from_original_base"] == directions.annual_delta(arm["annual"], source["original"]["annual"]),
        (name, "annual physical response"),
    )
    if name == "base":
        check_zero(arm["readout_control"], source)


def compare_readback(fields, source_fields):
    verify(set(fields) == set(source_fields), "public label keys")
    for key, value in fields.items():
        expected = source_fields[key]
        verify(value.shape == expected.shape and value.dtype == expected.dtype, (key, "public label schema"))
        np.testing.assert_array_equal(value, expected, err_msg=key)


def header(contract, stamp, site, attempt):
    return dict(
        contract=stamp,
        selection=contract["selection"],
        protocol=contract["protocol"],
        site=site,
        role=role(contract, site),
        attempt=attempt,
        declared=contract["inputs"][site],
    )


def new_record(ids, contract, stamp, site, number):
    return dict(
        **ids,
        format=1,
        days=DAYS,
        runtime=contract["runtime"],
        environment=ENV,
        affinity=[ids["cpu"]],
        source=scripts(PHYSICAL_SOURCE),
        script=scripts(("daily_labels",)),
        caller=scripts(CALLER),
        directions=header(contract, stamp, site, number),
        parameter_axes=list(PARAMS),
        arms={},
        failures={},
        readbacks={},
    )


def measurements(proc, started):
    c, t = started
    mem = proc.memory_info()
    return dict(
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=mem.peak_wset / 2**20,
        private_mib=mem.peak_pagefile / 2**20,
    )


def error_kind(exc, phase):
    from jax.experimental import checkify

    if isinstance(exc, checkify.JaxRuntimeError) or (
        phase in ("native audit", "zero change") and isinstance(exc, (ValueError, AssertionError, FloatingPointError))
    ):
        return "physical_failed"
    return "technical_failed"


def run_arms(folder, record, data, site, source, compiler, proc, started):
    """Run the unchanged panel intervention and checks, with an independently readback label for each success."""
    import jax

    case = data.case(site, 6)
    check_case(case, source)
    source_fields = original_target(data, site, case, source)
    static, state, params, days = case[:4]
    values = jax.block_until_ready(jax.device_put((static, state, params, days)))
    for name in ARMS:
        t_arm, c_arm = perf_counter(), process_time()
        changed, actual, arm = directions.intervene(static, params, name)
        check_parameters(arm, source, name)
        np.testing.assert_array_equal(changed.arjv, static.arjv)
        phase = "compile"
        end = daily = z = fields = readback = None
        try:
            exe, build = compiler.get(values)
            record["build"] = build
            phase = "physical transition"
            (end, (daily, z)), timing = execute(
                exe, jax.device_put(changed), values[1], jax.device_put(actual), values[3]
            )
            end, daily, z = jax.device_get((end, daily, z))
            phase = "native audit"
            fields = package.flatten(daily)
            metrics = audit(fields, state, end, 0, YEARS[0])
            verify(not (fields.keys() & z.keys()), "label key collision")
            fields.update(z)
            checks = native.validate(fields, days.end_clock, state)
            for key in ("lai", "veget", "vcmax", "temp_growth"):
                np.testing.assert_array_equal(
                    fields[key][0], getattr(state.plant, key), err_msg="original entry " + key
                )
            checks["annual_delta_from_original_base"] = directions.annual_delta(
                metrics["annual"], source["original"]["annual"]
            )
            if name == "base":
                phase = "zero change"
                zero = directions.zero_readback(fields, source_fields)
                checks["readout_control"] = dict(source=source["original"], **zero)
                if zero["failed"]:
                    record["zero_change_failure"] = checks["readout_control"]
                    write(folder / "run.json", record)
                    # Preserve the original calculated output and the genuine
                    # comparison failure even if writing diagnostic bytes fails.
                    try:
                        record["zero_change_failure"]["diagnostic_sha"] = package.save_npz(
                            folder / "base-diagnostic.npz", fields
                        )
                    except Exception as exc:
                        record["zero_change_failure"]["diagnostic_error"] = repr(exc)
                    verify(False, ("zero change exceeds original tolerance", zero["failed"]))
            arm.update(timing=timing, build=build, **metrics, **checks)
            check_success(arm, source, name)
            phase = "publication"
            peak(proc)
            record.update(**measurements(proc, started))
            commit_arm(folder, record, name, fields, arm)
            phase = "public label readback"
            readback, proof = labels(folder, record["origin"], name, days)
            verify(proof["daily"] == record["arms"][name]["sha"], "published label digest")
            np.testing.assert_array_equal(proof["parameters"], actual)
            native.validate(readback, days.end_clock, state)
            compare_readback(readback, fields)
            # The original base has now been independently checked and the
            # newly written bytes match the actual physical output exactly.
            peak(proc)
            record["readbacks"][name] = dict(
                sha=proof["daily"], parameters=proof["parameters"], fields=sorted(readback), exact=True
            )
            record["readbacks"][name].update(cpu_s=process_time() - c_arm, wall_s=perf_counter() - t_arm)
            record.update(**measurements(proc, started))
            write(folder / "run.json", record)
            print(site, name, "verified", round(record["peak_mib"], 2), flush=True)
        except Exception as exc:
            # A technical publication/readback error can leave bytes or a
            # journal; the attempt receipt will preserve them for inspection.
            status = error_kind(exc, phase)
            record["failures"][name] = dict(
                multipliers=arm["multipliers"],
                parameters=arm["parameters"],
                arjv=arm["arjv"],
                status=status,
                phase=phase,
                reason=f"{type(exc).__name__}: {exc}",
                cpu_s=process_time() - c_arm,
                wall_s=perf_counter() - t_arm,
            )
            record.update(**measurements(proc, started))
            write(folder / "run.json", record)
            print(site, name, status, record["failures"][name]["reason"], flush=True)
            if status == "technical_failed":
                break
        finally:
            # These buffers can survive an exception raised during validation.
            # Keeping a previous failed trajectory while executing the next
            # arm would unnecessarily increase the one-process memory peak.
            if name == "base":
                del source_fields
            del end, daily, z, fields, readback


def attempt_paths(output, site):
    path = output / "sites" / site
    if not path.exists():
        return []
    folders = sorted(path.iterdir())
    verify(
        all(p.is_dir() and p.name == f"attempt-{i:04d}" for i, p in enumerate(folders, 1)),
        (site, "contiguous immutable teacher attempts"),
    )
    return folders


def file_inventory(folder):
    return {
        p.name: dict(bytes=p.stat().st_size, sha=sha(p))
        for p in sorted(folder.iterdir())
        if p.name != "attempt.json" and p.is_file()
    }


def verify_inventory(folder, files, *, rehash):
    paths = {p.name: p for p in folder.iterdir() if p.name != "attempt.json"}
    verify(set(paths) == set(files) and all(p.is_file() for p in paths.values()), "attempt file inventory")
    for name, p in paths.items():
        proof = files[name]
        verify(p.stat().st_size == proof["bytes"], (name, "attempt bytes"))
        if rehash or not name.endswith(".npz"):
            verify(sha(p) == proof["sha"], (name, "attempt digest"))


def outcome(run, interrupted=False):
    if any(r["status"] == "physical_failed" for r in run["failures"].values()):
        return "physical_failed"
    if interrupted or run.get("technical_failure") or run["failures"] or tuple(run["readbacks"]) != tuple(ARMS):
        return "technical_failed"
    return "admitted"


def finalize_attempt(folder, start, run, *, interrupted, reason, measure):
    """Publish the immutable attempt inventory, including failed and pending artifacts."""
    files = file_inventory(folder)
    report = files.get("run.json", {}).get("sha")
    arms = {name: run["arms"][name]["sha"] for name in run["readbacks"]} if run else {}
    status = outcome(run, interrupted) if run else "technical_failed"
    if reason is None and status != "admitted":
        reason = "; ".join(f"{k}: {v['reason']}" for k, v in run["failures"].items()) or "incomplete public readback"
    published = set(run["arms"]) if run else set()
    failures = run["failures"] if run else {}
    receipt = dict(
        start=start,
        status=status,
        reason=reason,
        interrupted=interrupted,
        report=report,
        arms=arms,
        failures=failures,
        unattempted=[name for name in ARMS if name not in published and name not in failures],
        unverified=[name for name in ARMS if name in published and name not in arms],
        files=files,
        bytes=sum(item["bytes"] for item in files.values()),
        **measure(),
    )
    verify(not (folder / "attempt.json").exists(), "attempt already sealed")
    write(folder / "attempt.json", receipt)
    return receipt


def interrupted_attempt(folder, expected):
    """Retain an interrupted attempt before another same-input execution."""
    start = read_json(folder / "start.json") if (folder / "start.json").exists() else None
    if start is not None:
        verify(start["header"] == expected, "interrupted attempt belongs to a different input")
    run = read_json(folder / "run.json") if (folder / "run.json").exists() else None
    # When the process died, its final timings are genuinely unavailable.
    # Retain the last persisted counters separately from the terminal cost.
    last = {k: run[k] for k in ("cpu_s", "wall_s", "peak_mib", "private_mib") if run and k in run}
    measured = dict(cpu_s=None, wall_s=None, peak_mib=None, private_mib=None, last_measured=last)
    return finalize_attempt(
        folder, start, run, interrupted=True, reason="interrupted before terminal receipt", measure=lambda: measured
    )


def process_attempt(output, root, contract, stamp, site, data, compiler, proc, ids, number):
    folder = output / "sites" / site / f"attempt-{number:04d}"
    folder.mkdir(parents=True, exist_ok=False)
    started = process_time(), perf_counter()
    start = dict(
        header=header(contract, stamp, site, number), identity=ids, environment=ENV, affinity=proc.cpu_affinity()
    )
    write(folder / "start.json", start)
    record = new_record(ids, contract, stamp, site, number)
    write(folder / "run.json", record)
    reason = None
    try:
        source = source_input(root, contract["inputs"][site], site)
        record.update(origin=source["origin"], input=source)
        write(folder / "run.json", record)
        run_arms(folder, record, data, site, source, compiler, proc, started)
    except Exception as exc:
        # This path also retains setup or publication failures outside the
        # per-arm scientific checks. No original model gate is altered.
        reason = f"{type(exc).__name__}: {exc}"
        record["technical_failure"] = reason
    record.update(**measurements(proc, started))
    write(folder / "run.json", record)
    receipt = finalize_attempt(
        folder, start, record, interrupted=False, reason=reason, measure=lambda: measurements(proc, started)
    )
    print(site, receipt["status"], f"attempt={number}", round(receipt["cpu_s"], 2), flush=True)
    return receipt


def validate_run(run, expected, contract, source, files):
    verify(
        run["format"] == 1
        and run["days"] == DAYS
        and run["directions"] == expected
        and run["runtime"] == contract["runtime"]
        and run["physics"] == contract["physics"]
        and run["source"] == scripts(PHYSICAL_SOURCE)
        and run["script"] == scripts(("daily_labels",))
        and run["caller"] == scripts(CALLER)
        and run["parameter_axes"] == list(PARAMS)
        and run["environment"] == ENV
        and run["affinity"] == [run["cpu"]]
        and run["backend"] == "cpu"
        and run["precision"] == "float64",
        "B18 public label manifest",
    )
    arms, failures, readbacks = (run[k] for k in ("arms", "failures", "readbacks"))
    for group in (arms, failures, readbacks):
        verify(list(group) == [name for name in ARMS if name in group], "registered arm order or unknown arm")
    verify(readbacks.keys() <= arms.keys(), "readback without published arm")
    if "input" not in run:
        verify(not (arms or failures or readbacks) and "origin" not in run, "missing verified source")
        return
    verify(
        run["input"] == source
        and run["origin"] == source["origin"]
        and source["origin"]["bundle"]["package"] == contract["runtime"]["source_sha256"],
        "B18 input identity",
    )

    for name, arm in arms.items():
        check_success(arm, source, name)
        verify(arm["sha"] == files[name + ".npz"]["sha"], (name, "published NPZ identity"))
    for name, failure in failures.items():
        check_parameters(failure, source, name)
        verify(
            failure["status"] in ("physical_failed", "technical_failed")
            and failure["reason"]
            and (failure["status"] != "physical_failed" or name not in arms),
            (name, "failed arm evidence"),
        )
    for name, proof in readbacks.items():
        arm = arms[name]
        fields = proof["fields"]
        verify(
            proof["sha"] == arm["sha"]
            and proof["parameters"] == arm["parameters"]
            and proof["exact"] is True
            and fields == sorted(set(fields))
            and set(arm["range"]) <= set(fields),
            (name, "public label readback"),
        )
        if name == "base":
            verify(
                set(arm["readout_control"]["fields"]) == set(fields) | {"zero_gpp_steps", "zero_gpp_days"},
                "base comparison includes every archived field",
            )
    if "zero_change_failure" in run:
        failure = run["zero_change_failure"]
        verify(failure["failed"] and failure["source"] == source["original"], "failed zero-change evidence")
        if "diagnostic_sha" in failure:
            verify(files["base-diagnostic.npz"]["sha"] == failure["diagnostic_sha"], "zero diagnostic bytes")


def inspect_attempt(folder, expected, contract, source, *, rehash=False):
    receipt = read_json(folder / "attempt.json")
    verify_inventory(folder, receipt["files"], rehash=rehash)
    files = receipt["files"]
    start = read_json(folder / "start.json", files["start.json"]["sha"]) if "start.json" in files else None
    verify(start == receipt["start"], "attempt start identity")
    if start is not None:
        identity = start["identity"]
        verify(
            start["header"] == expected
            and start["environment"] == ENV
            and start["affinity"] == [identity["cpu"]]
            and identity["physics"] == contract["physics"]
            and identity["backend"] == "cpu"
            and identity["precision"] == "float64",
            "B18 attempt input, role or runtime changed",
        )
    else:
        verify(receipt["interrupted"] and "run.json" not in files, "unstamped attempt")

    report = files.get("run.json", {}).get("sha")
    verify(receipt["report"] == report, "attempt manifest digest")
    if report is not None:
        run = read_json(folder / "run.json", report)
        validate_run(run, expected, contract, source, files)
        verify(run["cpu"] == start["identity"]["cpu"], "attempt CPU identity")
        arms = {name: run["arms"][name]["sha"] for name in run["readbacks"]}
        failures = run["failures"]
        published = set(run["arms"])
        status = outcome(run, receipt["interrupted"])
    else:
        run = None
        arms, failures, published = {}, {}, set()
        status = "technical_failed"
    verify(
        receipt["status"] == status
        and receipt["arms"] == arms
        and receipt["failures"] == failures
        and receipt["unattempted"] == [name for name in ARMS if name not in published and name not in failures]
        and receipt["unverified"] == [name for name in ARMS if name in published and name not in arms]
        and receipt["bytes"] == sum(f["bytes"] for f in files.values())
        and (status != "admitted" or tuple(arms) == tuple(ARMS))
        and (status == "admitted") == (receipt["reason"] is None),
        "terminal teacher evidence",
    )
    verify(
        all(
            v is None or np.isfinite(v) and v >= 0.0
            for v in (receipt[k] for k in ("cpu_s", "wall_s", "peak_mib", "private_mib"))
        ),
        "attempt costs",
    )
    return receipt, sha(folder / "attempt.json")


def site_summary(root, output, contract, stamp, site, *, rehash=False):
    source = source_input(root, contract["inputs"][site], site)
    folders = attempt_paths(output, site)
    verify(folders, (site, "teacher has not attempted this site"))
    history = []
    for i, folder in enumerate(folders, 1):
        attempt, digest = inspect_attempt(folder, header(contract, stamp, site, i), contract, source, rehash=rehash)
        verify(i == len(folders) or attempt["status"] == "technical_failed", "retry following terminal physical result")
        history.append(
            dict(
                number=i,
                receipt=digest,
                folder=relative(root, folder),
                status=attempt["status"],
                report=attempt["report"],
                arms=attempt["arms"],
                reason=attempt["reason"],
                bytes=attempt["bytes"] + (folder / "attempt.json").stat().st_size,
                cpu_s=attempt["cpu_s"],
                wall_s=attempt["wall_s"],
                peak_mib=attempt["peak_mib"],
                private_mib=attempt["private_mib"],
            )
        )
    latest = history[-1]
    return dict(site=site, role=role(contract, site), **latest, attempts=history)


def process_site(args, contract, stamp, site, data, compiler, proc, ids):
    folders = attempt_paths(args.output, site)
    if folders:
        for i, folder in enumerate(folders, 1):
            if not (folder / "attempt.json").exists():
                verify(i == len(folders), "earlier teacher attempt is unfinished")
                interrupted_attempt(folder, header(contract, stamp, site, i))
        prior = site_summary(args.root, args.output, contract, stamp, site)
        if prior["status"] != "technical_failed":
            print(site, prior["status"], "already terminal", flush=True)
            return prior
    return process_attempt(args.output, args.root, contract, stamp, site, data, compiler, proc, ids, len(folders) + 1)


def summarize_sites(rows):
    attempts = [r for row in rows.values() for r in row["attempts"]]
    return dict(
        counts={status: sum(row["status"] == status for row in rows.values()) for status in TERMINAL},
        roles={
            role: {
                status: sum(row["role"] == role and row["status"] == status for row in rows.values())
                for status in TERMINAL
            }
            for role in ("diagnostic", "fit")
        },
        attempted_sites=len(rows),
        attempts=len(attempts),
        label_arms=sum(len(row["arms"]) for row in rows.values()),
        admitted=sum(row["status"] == "admitted" for row in rows.values()),
        bytes=sum(r["bytes"] for r in attempts),
        worker_cpu_s=sum(r["cpu_s"] or 0.0 for r in attempts),
        worker_wall_s=sum(r["wall_s"] or 0.0 for r in attempts),
        unknown_cost_attempts=sum(r["cpu_s"] is None for r in attempts),
        peak_mib=max((r["peak_mib"] or 0.0 for r in attempts), default=0.0),
        private_mib=max((r["private_mib"] or 0.0 for r in attempts), default=0.0),
    )


def require_pilot(root, output, contract, stamp):
    row = site_summary(root, output, contract, stamp, contract["new"][0], rehash=True)
    verify(row["status"] == "admitted" and tuple(row["arms"]) == tuple(ARMS), "B18 pilot must be admitted")
    return row


def collect_worker(args, data, contract, stamp, proc, ids, started):
    """Account for the whole collection invocation, including overhead outside site attempts."""
    slot = "pilot" if args.phase == "pilot" else f"batch-{args.shard}"
    parent = args.output / "workers" / slot
    parent.mkdir(parents=True, exist_ok=True)
    sequence = len(list(parent.iterdir())) + 1
    folder = parent / f"attempt-{sequence:04d}"
    folder.mkdir(exist_ok=False)
    selected = roster(contract, args.phase, args.shard)
    report = dict(
        **ids,
        contract=stamp,
        runtime=contract["runtime"],
        source=contract["source"],
        environment=ENV,
        affinity=proc.cpu_affinity(),
        phase=args.phase,
        shard=args.shard,
        scheduled=selected,
        status="running",
        sites={},
        reason=None,
        **measurements(proc, started),
    )
    path = folder / "run.json"
    write(path, report)
    current = None
    try:
        if args.phase == "batch":
            require_pilot(args.root, args.output, contract, stamp)
        compiler = Compiler()
        for site in selected:
            current = site
            process_site(args, contract, stamp, site, data, compiler, proc, ids)
            attempt = attempt_paths(args.output, site)[-1]
            receipt = read_json(attempt / "attempt.json")
            report["sites"][site] = dict(
                folder=relative(args.root, attempt),
                receipt=sha(attempt / "attempt.json"),
                status=receipt["status"],
                report=receipt["report"],
            )
            report.update(**measurements(proc, started))
            write(path, report)
        current = None
        verify(
            frozen_contract(args.root, contract["runtime"], data)[1] == stamp and proc.cpu_affinity() == [args.cpu],
            "B18 source or CPU changed during collection",
        )
        if args.phase == "pilot":
            require_pilot(args.root, args.output, contract, stamp)
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="failed", reason=f"{type(exc).__name__}: {exc}", current=current)
        raise
    finally:
        report.update(**measurements(proc, started))
        write(path, report)


def worker_inventory(root, output, contract, stamp, rows):
    """Seal per-invocation costs together with the authoritative per-site attempts."""
    history = {}
    index = output / "workers"
    slots = {"pilot": ("pilot", None), **{f"batch-{i}": ("batch", i) for i in range(4)}}
    verify(index.is_dir() and {p.name for p in index.iterdir()} == set(slots), "five teacher worker slots")
    for slot, (phase, shard) in slots.items():
        attempts = sorted((index / slot).iterdir())
        verify(attempts, (slot, "missing worker invocation"))
        history[slot] = []
        for i, folder in enumerate(attempts, 1):
            verify(folder.is_dir() and folder.name == f"attempt-{i:04d}", "teacher worker sequence")
            verify(all(p.is_file() and p.name in ("run.json", "run.tmp") for p in folder.iterdir()), "worker files")
            files = file_inventory(folder)
            path = folder / "run.json"
            entry = dict(folder=relative(root, folder), files=files)
            if path.exists():
                report = read_json(path, files["run.json"]["sha"])
                selected = roster(contract, phase, shard)
                verify(
                    report["contract"] == stamp
                    and report["runtime"] == contract["runtime"]
                    and report["source"] == contract["source"]
                    and report["physics"] == contract["physics"]
                    and report["environment"] == ENV
                    and report["affinity"] == [report["cpu"]]
                    and report["phase"] == phase
                    and report["shard"] == shard
                    and report["scheduled"] == selected
                    and report["status"] in ("running", "complete", "failed")
                    and list(report["sites"]) == selected[: len(report["sites"])]
                    and (report["status"] != "complete" or list(report["sites"]) == selected)
                    and (report["status"] == "failed") == bool(report["reason"])
                    and all(0.0 <= report[k] < float("inf") for k in ("cpu_s", "wall_s", "peak_mib", "private_mib")),
                    (slot, "worker identity or roster"),
                )
                for site, proof in report["sites"].items():
                    verify(
                        any(
                            all(proof[k] == old[k] for k in ("folder", "receipt", "status", "report"))
                            for old in rows[site]["attempts"]
                        ),
                        (site, "worker attempt receipt changed"),
                    )
                entry.update(
                    status=report["status"],
                    cpu_s=report["cpu_s"],
                    wall_s=report["wall_s"],
                    peak_mib=report["peak_mib"],
                    private_mib=report["private_mib"],
                )
            else:
                entry.update(status="running", cpu_s=None, wall_s=None, peak_mib=None, private_mib=None)
            history[slot].append(entry)
    return history


def worker_costs(history):
    attempts = [row for slot in history.values() for row in slot]
    return dict(
        invocations=len(attempts),
        incomplete=sum(row["status"] == "running" for row in attempts),
        cpu_s=sum(row["cpu_s"] or 0.0 for row in attempts),
        worker_wall_s=sum(row["wall_s"] or 0.0 for row in attempts),
        peak_mib=max((row["peak_mib"] or 0.0 for row in attempts), default=0.0),
        private_mib=max((row["private_mib"] or 0.0 for row in attempts), default=0.0),
        bytes=sum(file["bytes"] for row in attempts for file in row["files"].values()),
    )


def complete_sites(root, output, contract, stamp, *, rehash=False):
    site_root = output / "sites"
    verify(
        site_root.is_dir() and set(p.name for p in site_root.iterdir()) == set(contract["new"]), "complete B18 sites"
    )
    return {site: site_summary(root, output, contract, stamp, site, rehash=rehash) for site in contract["new"]}


def sealed(root, ident, data):
    """Check the immutable full teacher receipt and all current inputs and attempt manifests.

    The independent verify phase also reads every successful label through the
    ordinary public training reader and rehashes every retained attempt file.
    """
    output = folder_of(root)
    contract, stamp = frozen_contract(root, ident, data)
    marker = read_json(output / "complete.json")
    record = read_json(output / "run.json", marker["run"])
    rows = complete_sites(root, output, contract, stamp)
    workers = worker_inventory(root, output, contract, stamp, rows)
    verify(
        marker == dict(run=marker["run"], sites=len(rows))
        and tuple(record["sites"]) == tuple(contract["new"])
        and record["sites"] == rows
        and record["summary"] == summarize_sites(rows)
        and record["workers"] == workers
        and record["collection_costs"] == worker_costs(workers)
        and record["contract"] == stamp
        and record["selection"] == contract["selection"]
        and record["protocol"] == PLAN_SHA
        and record["source"] == contract["source"]
        and record["runtime"] == ident
        and record["physics"] == PHYSICS
        and record["arms"] == list(ARMS)
        and record["pilot"] == rows[contract["new"][0]]["receipt"]
        and rows[contract["new"][0]]["status"] == "admitted",
        "B18 full teacher receipt",
    )
    return record, marker["run"]


def read(root, record, site, arm, case):
    """Public six-year label accessor for an admitted or partial successful site/arm."""
    row = record["sites"][site]
    verify(arm in row["arms"] and row["report"] is not None, "direction label did not complete")
    folder = Path(root) / row["folder"]
    manifest = read_json(folder / "run.json", row["report"])
    source = manifest["input"]
    check_case(case, source)
    check_parameters(manifest["arms"][arm], source, arm)
    fields, proof = labels(folder, case.origin, arm, case.days)
    verify(proof["report"] == row["report"] and proof["daily"] == row["arms"][arm], "B18 label changed")
    np.testing.assert_array_equal(proof["parameters"], manifest["arms"][arm]["parameters"])
    native.validate(fields, case.days.end_clock, case.state)
    return np.asarray(proof["parameters"], dtype=np.float64), fields


def verify_public(folder, manifest, case, arm, original):
    """Recompute native audits and the base comparison from independently read labels."""
    from types import SimpleNamespace

    m = manifest["arms"][arm]
    source = manifest["input"]
    check_parameters(m, source, arm)
    fields, proof = labels(folder, case.origin, arm, case.days)
    verify(proof["daily"] == m["sha"], "public digest")
    np.testing.assert_array_equal(proof["parameters"], m["parameters"])
    checks = native.validate(fields, case.days.end_clock, case.state)
    verify(all(checks[k] == m[k] for k in checks), "native readback summaries")
    for key in ("lai", "veget", "vcmax", "temp_growth"):
        np.testing.assert_array_equal(fields[key][0], getattr(case.state.plant, key), err_msg=key)
    final = SimpleNamespace(clock=fields["clock"][-1], plant=SimpleNamespace(carbon=fields["carbon"][-1]))
    metrics = audit(fields, case.state, final, 0, YEARS[0])
    verify(all(metrics[k] == m[k] for k in metrics), (arm, "readback physical audits"))
    check_success(m, source, arm)
    if arm == "base":
        expected = dict(source=source["original"], **directions.zero_readback(fields, original))
        verify(expected == m["readout_control"], "independent base comparison changed")
        check_zero(expected, source)
    if arm in manifest["readbacks"]:
        verify(sorted(fields) == manifest["readbacks"][arm]["fields"], "complete public reader schema")
    return dict(
        status="checked", sha=proof["daily"], report=proof["report"], fields=len(fields), last_clock=m["last_clock"]
    )


def verify_site(root, roster, stamp, data, site, row):
    source = source_input(root, roster["inputs"][site], site)
    details = []
    case = data.case(site, 6)
    check_case(case, source)
    original = original_target(data, site, case, source)
    for attempt in row["attempts"]:
        folder = Path(root) / attempt["folder"]
        expected = header(roster, stamp, site, attempt["number"])
        receipt, digest = inspect_attempt(folder, expected, roster, source, rehash=True)
        verify(attempt["receipt"] == digest, "verified attempt receipt changed")
        results = {}
        if receipt["report"] is not None:
            run = read_json(folder / "run.json", receipt["report"])
            for arm in run["arms"]:
                try:
                    results[arm] = verify_public(folder, run, case, arm, original)
                except Exception as exc:
                    if arm in receipt["arms"]:
                        raise
                    results[arm] = dict(status="previously_unverified", reason=f"{type(exc).__name__}: {exc}")
            if "base-diagnostic.npz" in receipt["files"] and "diagnostic_sha" in run.get("zero_change_failure", {}):
                diagnostic = package.read_npz(
                    folder / "base-diagnostic.npz", run["zero_change_failure"]["diagnostic_sha"]
                )
                actual = directions.zero_readback(diagnostic, original)
                verify(
                    all(run["zero_change_failure"][k] == v for k, v in actual.items()),
                    "failed zero-change diagnostic readback",
                )
                del diagnostic
        details.append(dict(attempt=attempt["number"], receipt=digest, status=receipt["status"], arms=results))
    return dict(role=row["role"], status=row["status"], attempts=details)


def finalize(args, ident, data, contract, stamp, proc, ids, started):
    if (args.output / "complete.json").exists():
        return sealed(args.root, ident, data)
    require_pilot(args.root, args.output, contract, stamp)
    rows = complete_sites(args.root, args.output, contract, stamp)
    workers = worker_inventory(args.root, args.output, contract, stamp, rows)
    record = dict(
        contract=stamp,
        selection=contract["selection"],
        protocol=PLAN_SHA,
        source=contract["source"],
        runtime=ident,
        physics=PHYSICS,
        arms=list(ARMS),
        pilot=rows[contract["new"][0]]["receipt"],
        sites=rows,
        summary=summarize_sites(rows),
        workers=workers,
        collection_costs=worker_costs(workers),
    )
    path = args.output / "run.json"
    if path.exists():
        # An interruption between writing the full report and its marker can
        # publish the same manifest without silently changing any site results.
        previous = read_json(path)
        verify(all(previous[k] == v for k, v in record.items()), "incomplete finalization changed")
    else:
        write(path, {**ids, **record, "finalization": measurements(proc, started)})
    write(args.output / "complete.json", dict(run=sha(path), sites=len(rows)))
    return sealed(args.root, ident, data)


def verification(args, ident, data, roster, stamp, proc, ids, started):
    record, digest = sealed(args.root, ident, data)
    output = args.output / "verification"
    output.mkdir(parents=True, exist_ok=True)
    number = len(list(output.iterdir())) + 1
    folder = output / f"attempt-{number:04d}"
    folder.mkdir(exist_ok=False)
    result = dict(
        **ids,
        teacher=digest,
        contract=stamp,
        runtime=ident,
        source=roster["source"],
        sites={},
    )
    current = None
    write(folder / "run.json", dict(**result, **measurements(proc, started)))
    try:
        for site, row in record["sites"].items():
            current = site
            c, t = process_time(), perf_counter()
            detail = verify_site(args.root, roster, stamp, data, site, row)
            detail.update(cpu_s=process_time() - c, wall_s=perf_counter() - t)
            result["sites"][site] = detail
            peak(proc)
            write(folder / "run.json", dict(**result, **measurements(proc, started)))
            print("verify", site, row["status"], flush=True)
        current = None
        verify(
            len(result["sites"]) == len(roster["new"])
            and sum(
                len(row["arms"])
                for detail in result["sites"].values()
                for row in detail["attempts"][-1:]
                if row["status"] == "admitted"
            )
            == record["summary"]["admitted"] * len(ARMS)
            and sealed(args.root, ident, data)[1] == digest
            and proc.cpu_affinity() == [args.cpu],
            "complete independent B18 label verification",
        )
        result.update(**measurements(proc, started))
        write(folder / "run.json", result)
        write(folder / "complete.json", dict(run=sha(folder / "run.json"), sites=len(result["sites"])))
        print("verified", digest, sha(folder / "run.json"), result["cpu_s"], flush=True)
    except Exception as exc:
        write(
            folder / "failure.json",
            {**result, **measurements(proc, started), "current": current, "reason": f"{type(exc).__name__}: {exc}"},
        )
        raise


def run(args):
    started = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == folder_of(args.root).resolve()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B18 original local runtime and output",
    )
    data = trace.inputs(args.root, ident)
    data.cache_size = 1
    contract, stamp = frozen_contract(args.root, ident, data, pilot=args.phase == "pilot")
    if args.phase in ("pilot", "batch"):
        verify(not (args.output / "complete.json").exists(), "full teacher archive already sealed")
        collect_worker(args, data, contract, stamp, proc, ids, started)
    elif args.phase == "finalize":
        record, digest = finalize(args, ident, data, contract, stamp, proc, ids, started)
        print("complete", digest, record["summary"], flush=True)
    else:
        verification(args, ident, data, contract, stamp, proc, ids, started)


if __name__ == "__main__":
    run(cli)
