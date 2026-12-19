"""Six-year native compact single-parameter and linked-Arjv interventions."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time, sleep
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import daily_labels as native
from .compact_run import PARAMS, audit, execute, interval, read_case
from .compact_sites import file_sha
from .daily_fit import labels
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .panel_labels import Compiler, admission, checked_input, commit_arm, peak, restore_pending, terminal

DAYS = 2190
SELECTION = "9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1"
DEVELOPMENT = ("109", "359")
ARMS = {
    "base": (1.0, 1.0, 1.0, 1.0),
    "resp_minus": (1.0, 0.85, 1.0, 1.0),
    "resp_plus": (1.0, 1.15, 1.0, 1.0),
    "alloc_minus": (1.0, 1.0, 0.9, 1.0),
    "alloc_plus": (1.0, 1.0, 1.1, 1.0),
    "residence_minus": (1.0, 1.0, 1.0, 0.9),
    "residence_plus": (1.0, 1.0, 1.0, 1.1),
    "linked_minus": (0.9, 1.0, 1.0, 1.0),
    "linked_plus": (1.1, 1.0, 1.0, 1.0),
}
LINKED = ("linked_minus", "linked_plus")


def intervene(site, params, name):
    """Change the two specified controls without taking or modifying a restart."""
    multipliers = ARMS[name]
    actual = np.asarray(params, dtype=np.float64) * np.asarray(multipliers, dtype=np.float64)
    arjv = 100.0 / actual[0] + 0.875 if name in LINKED else float(site.arjv)
    changed = site._replace(arjv=np.asarray(arjv, dtype=np.asarray(site.arjv).dtype))
    return changed, actual, dict(multipliers=list(multipliers), parameters=actual.tolist(), arjv=float(arjv))


def design(compact, output):
    source = compact / "panel/selection.json"
    verify(file_sha(source) == SELECTION, "frozen panel selection")
    train = json.loads(source.read_bytes())["groups"]["train"][:8]
    verify(len(train) == len(set(train)) == 8, "eight unique training sites")
    record = dict(
        format=1,
        panel_selection=SELECTION,
        sites=list(DEVELOPMENT) + train,
        development=list(DEVELOPMENT),
        train=train,
        days=DAYS,
        arms={k: list(v) for k, v in ARMS.items()},
        linked=list(LINKED),
        arjv_formula="100/new_VCMAX25+0.875",
        parameter_axes=list(PARAMS),
        source=scripts(package.SOURCES + ("compact_run",)),
        script=scripts(("daily_labels",)),
        caller=scripts(("panel_directions",)),
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "design.json"
    if path.exists():
        verify(json.loads(path.read_bytes()) == record, "intervention design changed")
    else:
        write(path, record)
    return record, file_sha(path)


def source_ready(compact, site):
    """Only development base or a terminal admitted train label is eligible."""
    if site in DEVELOPMENT:
        source = compact / "daily/long" / site
        if not (source / "run.json").is_file():
            return None
        record = json.loads((source / "run.json").read_bytes())
        if "base" not in record["arms"]:
            return None
        return dict(status="admitted", case=str(compact / "cases" / site), labels=str(source))
    panel = compact / "panel"
    receipt = panel / "label-receipts" / f"{site}.json"
    if not receipt.is_file():
        return None
    verify(terminal(panel, site, "train", SELECTION), "terminal training label receipt")
    r = json.loads(receipt.read_bytes())
    source = panel / "labels" / site
    verify(r["site"] == site and r["group"] == "train", "frozen training site")
    if r["status"] != "admitted":
        return dict(
            status=r["status"], reason=r.get("reason", "upstream label failed"), label_receipt=file_sha(receipt)
        )
    case, case_sha = admission(panel, site, "train", SELECTION)
    verify(case["status"] == "admitted" and case_sha == r["case_receipt_sha256"], "upstream case admission")
    return dict(
        status="admitted", case=case["case"], labels=str(source), label_receipt=file_sha(receipt), case_receipt=case_sha
    )


def zero_readback(actual, source):
    """Report the ordinary 1e-8 absolute gate on every physical label field."""
    verify(set(actual) == set(source), "base field keys")
    discrepancies = {}
    failures = []
    for k, a in actual.items():
        b = source[k]
        verify(a.shape == b.shape and a.dtype == b.dtype, "base field schema " + k)
        if a.dtype.kind == "f":
            maximum = float(np.max(np.abs(a - b)))
            discrepancies[k] = dict(max_abs=maximum, exact=bool(np.array_equal(a, b)))
            if maximum > 1e-8 or not np.isfinite(maximum):
                failures.append(k)
        else:
            count = int(np.count_nonzero(a != b))
            discrepancies[k] = dict(mismatches=count, exact=count == 0)
            if count:
                failures.append(k)
    for name, a, b in (
        ("zero_gpp_steps", actual["gpp"] == 0.0, source["gpp"] == 0.0),
        ("zero_gpp_days", actual["obs"][:, 0] == 0.0, source["obs"][:, 0] == 0.0),
    ):
        count = int(np.count_nonzero(a != b))
        discrepancies[name] = dict(mismatches=count, exact=count == 0)
        if count:
            failures.append(name)
    return dict(fields=discrepancies, failed=failures, exact=all(x["exact"] for x in discrepancies.values()))


def annual_delta(annual, base):
    verify(len(annual) == len(base) == 6, "six annual summaries")
    result = []
    for a, b in zip(annual, base, strict=True):
        verify(a["year"] == b["year"] and a["days"] == b["days"] == 365, "annual comparison year")
        result.append(
            dict(
                year=a["year"],
                sums={k: a["sums"][k] - b["sums"][k] for k in a["sums"]},
                endpoint={k: a["endpoint"][k] - b["endpoint"][k] for k in a["endpoint"]},
                means={k: a["means"][k] - b["means"][k] for k in a["means"]},
                zero_gpp=a["zero_gpp"] - b["zero_gpp"],
            )
        )
    return result


def metadata(record, design_sha, ready, role, source):
    record.update(
        format=1,
        days=DAYS,
        arms={},
        failures={},
        parameter_axes=PARAMS,
        script=scripts(("daily_labels",)),
        caller=scripts(("panel_directions",)),
        directions=dict(design=design_sha, role=role, upstream=ready, base=source),
    )
    return record


def resume(folder, expected, days):
    path = folder / "run.json"
    if not path.exists():
        write(path, expected)
        return expected
    old = json.loads(path.read_bytes())
    for key in ("format", "days", "origin", "source", "script", "caller", "directions"):
        verify(old[key] == expected[key], "resume contract " + key)
    verify(not (old["arms"].keys() & old["failures"].keys()), "overlapping arm receipts")
    verify((old["arms"].keys() | old["failures"].keys()) <= ARMS.keys(), "unexpected arm")
    for name in old["arms"]:
        labels(folder, old["origin"], name, days)
    return old


def run_site(args, ident, proc, compiler, site, ready, design_sha):
    import jax

    t, c = perf_counter(), process_time()
    folder = args.output / site
    folder.mkdir(parents=True, exist_ok=True)
    record = identity(args)
    run_args = SimpleNamespace(root=args.root, cache=args.cache, cpu=args.cpu, case=Path(ready["case"]), learned=False)
    inputs, met = read_case(run_args, ident, record)
    static, state, params, days, _, _ = inputs
    if site not in DEVELOPMENT:
        case, _ = admission(args.compact / "panel", site, "train", SELECTION)
        static, state, params, days = checked_input(inputs, record, case)
    else:
        days = interval(days, int(state.clock), 0, DAYS)
    verify(len(days.end_clock) == DAYS and len(met["years"]) >= 6, "six source years")
    source_dir = Path(ready["labels"])
    source_fields, source_receipt = labels(source_dir, record["origin"], "base", days)
    source_report = json.loads((source_dir / "run.json").read_bytes())
    verify(source_report["days"] == DAYS and source_report["origin"] == record["origin"], "source base contract")
    verify(source_report["arms"]["base"]["multipliers"] == [1.0] * 4, "source base multipliers")
    np.testing.assert_array_equal(params, source_receipt["parameters"])
    source_annual = source_report["arms"]["base"]["annual"]
    source_receipt.update(arjv=float(static.arjv), directory=str(source_dir))
    record = resume(
        folder,
        metadata(record, design_sha, ready, "development" if site in DEVELOPMENT else "train", source_receipt),
        days,
    )
    values = jax.block_until_ready(jax.device_put((static, state, params, days)))
    for name in ARMS:
        changed, actual, arm = intervene(static, params, name)
        if name in record["failures"]:
            continue
        restored = restore_pending(folder, record, name)
        if name in record["arms"]:
            if restored:
                labels(folder, record["origin"], name, days)
            continue
        t_arm, c_arm = perf_counter(), process_time()
        phase = "compile"
        try:
            exe, build = compiler.get(values)
            record["build"] = build
            phase = "physical transition"
            (end, (d, z)), timing = execute(exe, jax.device_put(changed), values[1], jax.device_put(actual), values[3])
            end, d, z = jax.device_get((end, d, z))
            fields = package.flatten(d)
            phase = "native audit"
            metrics = audit(fields, state, end, 0, met["years"][0]["year"])
            verify(not (fields.keys() & z.keys()), "label key collision")
            fields.update(z)
            checks = native.validate(fields, days.end_clock, state)
            for key in ("lai", "veget", "vcmax", "temp_growth"):
                np.testing.assert_array_equal(
                    fields[key][0], getattr(state.plant, key), err_msg="original entry " + key
                )
            checks["annual_delta_from_original_base"] = annual_delta(metrics["annual"], source_annual)
            if name == "base":
                phase = "zero change"
                readback = zero_readback(fields, source_fields)
                checks["readout_control"] = dict(source=source_receipt, **readback)
                if readback["failed"]:
                    record["zero_change_failure"] = checks["readout_control"]
                    record["zero_change_failure"]["diagnostic_sha"] = package.save_npz(
                        folder / "base-diagnostic.npz", fields
                    )
                    verify(False, ("zero change exceeds original tolerance", readback["failed"]))
            phase = "publication"
            arm.update(timing=timing, **metrics, **checks)
            record.update(peak_mib=peak(proc), cpu_s=process_time() - c, wall_s=perf_counter() - t)
            commit_arm(folder, record, name, fields, arm)
            phase = "public label readback"
            loaded, proof = labels(folder, record["origin"], name, days)
            verify(proof["daily"] == record["arms"][name]["sha"], "label readback digest")
            del end, d, z, fields, loaded
            print(site, name, "verified", record["peak_mib"], flush=True)
        except Exception as exc:
            # A published arm is already journalled and must not be reclassified.
            if name in record["arms"] or phase == "publication":
                raise
            failure = dict(
                **arm,
                phase=phase,
                reason=f"{type(exc).__name__}: {exc}",
                cpu_s=process_time() - c_arm,
                wall_s=perf_counter() - t_arm,
            )
            record["failures"][name] = failure
            record.update(peak_mib=peak(proc), cpu_s=process_time() - c, wall_s=perf_counter() - t)
            write(folder / "run.json", record)
            print(site, name, "failed", failure["reason"], flush=True)
        if name == "base":
            del source_fields
    verify((record["arms"].keys() | record["failures"].keys()) == ARMS.keys(), "complete intervention attempts")
    return dict(
        status="admitted" if not record["failures"] else "partial" if record["arms"] else "failed",
        run_sha256=file_sha(folder / "run.json"),
        arms={name: r["sha"] for name, r in record["arms"].items()},
        failed=record["failures"],
        peak_mib=peak(proc),
        wall_s=perf_counter() - t,
    )


def already_done(folder, design_sha):
    path = folder / "receipt.json"
    if not path.exists():
        return None
    r = json.loads(path.read_bytes())
    verify(r["design"] == design_sha, "completed design changed")
    if "run_sha256" in r:
        verify(file_sha(folder / "run.json") == r["run_sha256"], "completed manifest changed")
        for name, digest in r["arms"].items():
            verify(file_sha(folder / (name + ".npz")) == digest, "completed label changed")
    return r


def run(args):
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [6] and os.getenv("PJRT_NPROC") == "1", "CPU6 single process")
    verify(
        all(os.getenv(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single-thread BLAS",
    )
    verify(args.wait_seconds >= 1, "poll interval")
    frozen, digest = design(args.compact, args.output)
    compiler = Compiler()
    receipts = []
    for site in frozen["sites"]:
        folder = args.output / site
        complete = already_done(folder, digest)
        if complete is None:
            ready = source_ready(args.compact, site)
            while ready is None:
                print("waiting", site, flush=True)
                sleep(args.wait_seconds)
                ready = source_ready(args.compact, site)
            folder.mkdir(parents=True, exist_ok=True)
            r = dict(site=site, design=digest, role="development" if site in DEVELOPMENT else "train", upstream=ready)
            if ready["status"] != "admitted":
                r.update(status="upstream_" + ready["status"], reason=ready["reason"])
            else:
                try:
                    r.update(run_site(args, ident, proc, compiler, site, ready, digest))
                except Exception as exc:
                    r.update(status="failed", reason=f"{type(exc).__name__}: {exc}", peak_mib=peak(proc))
            write(folder / "receipt.json", r)
            print(site, r["status"], flush=True)
            complete = r
        receipts.append(complete)
        write(args.output / "inventory.json", dict(design=digest, sites=receipts, peak_mib=peak(proc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "compact", "output", "cache"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=6)
    p.add_argument("--wait-seconds", type=int, default=30)
    run(p.parse_args())
