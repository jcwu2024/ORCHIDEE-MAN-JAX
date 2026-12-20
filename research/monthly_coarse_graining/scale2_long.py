"""Validate and archive new 24-year labels using the unchanged checked Teacher."""

from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import compact_run, daily_fit, daily_labels, long_fit, long_labels, long_panel, panel_labels
from . import scale2_roster as roster
from .compact_audit import check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

DAYS = roster.LABEL_YEARS * 365
ARMS = daily_fit.FIT_ARMS
CLOCK = roster.CLOCK
SOURCE = package.SOURCES + ("compact_run",)


def case_input(folder, site, digest, ident, count):
    """As in long_fit.case_input, bind an admitted new site and exact training interval."""
    import jax

    from .shared_data import Case

    verify(count in (roster.DAYS, DAYS), "only the predeclared six- or 24-year training windows")
    path = folder / "cases" / site
    (static, state, params, days, p, norm), origin, weather = package.load(path, ident, long_panel.PHYSICS)
    verify(
        p is None and norm is None and origin["case"] == digest and int(state.clock) == CLOCK,
        "admitted new physical case",
    )
    verify([r["year"] for r in weather["years"]] == list(range(1963, 2011)), "48-year weather")
    part = compact_run.interval(days, int(state.clock), 0, count)
    part = jax.tree.map(lambda v: np.array(v, copy=True), part)
    return Case(static, state, params, part, origin)


def training_arm(folder, row, case, arm):
    """Use the original real long-training example function on the new receipt."""
    verify(arm in ARMS and arm in row["arms"], "admitted ordinary arm")
    values = long_fit.example(folder, row, case, arm)
    target = values[-1]
    n = len(case.days.end_clock)
    verify(
        target.obs.shape == (n, 6)
        and target.end.humrel.shape == (n, 48)
        and target.end.stempdiag.shape == (n, 48, 11)
        and target.moisture.shape == target.roots.shape == (n, 11),
        "true training target schema",
    )
    import jax

    verify(all(np.isfinite(x).all() for x in jax.tree.leaves(target)), "true training target finiteness")
    return values


def arm_status(stage, exc):
    from jax.experimental.checkify import JaxRuntimeError

    if stage == "simulation" and isinstance(exc, (JaxRuntimeError, FloatingPointError)):
        return "physical_failed"
    if stage == "audit" and isinstance(exc, (ValueError, AssertionError, FloatingPointError)):
        return "physical_failed"
    # A missing archive, provenance disagreement, memory failure or prefix regression
    # is distinct from an exercised physical model gate.
    return "technical_failed"


def label_site(args, row, attempt, case_receipt, physical_receipt):
    import jax

    t, c = perf_counter(), process_time()
    long_labels.wait_memory()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu], "CPU pin")
    site = row["site"]
    source_case = attempt / "cases" / site
    control = attempt / "control" / site
    old_folder = args.root / roster.OLD / "labels" / site
    old = read_json(old_folder / "run.json", row["label_run"])
    verify(
        old["origin"]["case"] == row["case"] and tuple(old["arms"]) == ARMS and old["days"] == roster.DAYS,
        "frozen ordinary source labels",
    )
    check_file(source_case / "case.json", case_receipt["case"])
    verify(physical_receipt["pass_all"] and physical_receipt["last_clock"] == 876000, "48-year base admission")
    base_meta = read_json(control / "run.json", physical_receipt["receipt"])

    run_args = SimpleNamespace(root=args.root, cache=args.cache, cpu=args.cpu, case=source_case, learned=False)
    record = identity(run_args)
    data, met = compact_run.read_case(run_args, ident, record)
    static, state, params, all_days, p, norm = data
    verify(
        p is None
        and norm is None
        and record["origin"]["bundle"] == old["origin"]["bundle"]
        and record["origin"]["case"] == case_receipt["case"],
        "fixed physical case",
    )
    expected_params = record["origin"]["bundle"]["start"]["parameter_readback"]
    np.testing.assert_array_equal(params, expected_params)
    part = compact_run.interval(all_days, int(state.clock), 0, DAYS)
    prefix = compact_run.interval(all_days, int(state.clock), 0, roster.DAYS)
    dest = attempt / "labels" / site
    dest.mkdir(parents=True, exist_ok=False)
    record.update(
        format=1,
        days=DAYS,
        arms={},
        arm_status={},
        parameter_axes=compact_run.PARAMS,
        script=scripts(("daily_labels",)),
        physical=physical_receipt["receipt"],
        old_labels=row["label_run"],
        method=scripts(("scale2_long",)),
        status="running",
    )
    values = jax.block_until_ready(jax.device_put((static, state, params, part)))
    exe, record["build"] = compact_run.compile_checked(daily_labels.simulate, *values)
    write(dest / "run.json", record)
    for name in ARMS:
        start, cpu = perf_counter(), process_time()
        free = long_labels.wait_memory()
        stage = "simulation"
        actual = params * np.asarray(daily_labels.ARMS[name])
        info = dict(multipliers=list(daily_labels.ARMS[name]), parameters=actual.tolist(), free_virtual_kib=free)
        try:
            (end, (daily, labels)), timing = compact_run.execute(exe, values[0], values[1], actual, values[3])
            end, daily, labels = jax.device_get((end, daily, labels))
            stage = "audit"
            fields = package.flatten(daily)
            metrics = compact_run.audit(fields, state, end, 0, met["years"][0]["year"])
            verify(not (fields.keys() & labels.keys()), "daily/label field collision")
            fields.update(labels)
            checks = daily_labels.validate(fields, part.end_clock, state)
            info.update(timing=timing, closure=metrics["closure"], zero_days=checks["zero_days"])
            stage = "prefix"
            ref, proof = daily_fit.labels(old_folder, old["origin"], name, prefix)
            verify(proof["daily"] == row["arms"][name] and proof["report"] == row["label_run"], "frozen arm receipt")
            np.testing.assert_array_equal(proof["parameters"], actual)
            compared = long_labels.compare_prefix(ref, fields)
            del ref
            compared.update(source=proof)
            info["prefix"] = compared
            verify(compared["pass_all"], "same-arm six-year prefix parity")
            extra = dict(prefix=compared)
            if name == "base":
                stage = "base-control"
                ref = package.read_npz(control / "daily.npz", base_meta["daily"])
                compared_control = long_labels.compare_control_prefix(ref, fields)
                del ref
                verify(compared_control["pass_all"], "complete 24-year base parity")
                extra.update(
                    base_control=compared_control, readout_control=daily_labels.compare_base(control, record, fields)
                )
            stage = "archive"
            # Original checked journal commit publishes only a complete compressed NPZ.
            panel_labels.commit_arm(
                dest,
                record,
                name,
                fields,
                dict(
                    multipliers=list(daily_labels.ARMS[name]),
                    parameters=actual.tolist(),
                    timing=timing,
                    **metrics,
                    **checks,
                    **extra,
                ),
            )
            stage = "public-reader"
            checked, proof = daily_fit.labels(dest, record["origin"], name, part)
            verify(
                set(checked) == set(fields)
                and all(
                    a.shape == checked[k].shape and a.dtype == checked[k].dtype and np.array_equal(a, checked[k])
                    for k, a in fields.items()
                ),
                "original daily_fit.labels exact readback",
            )
            del checked
            record["arms"][name]["readback"] = dict(fields=len(fields), all_exact=True, daily=proof["daily"])
            info.update(status="admitted", sha=proof["daily"])
            del end, daily, labels, fields
        except Exception as exc:
            record["arms"].pop(name, None)
            info.update(status=arm_status(stage, exc), stage=stage, reason=f"{type(exc).__name__}: {exc}")
        info.update(
            cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        record["arm_status"][name] = info
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t
        )
        write(dest / "run.json", record)
        print(site, name, info["status"], info.get("reason", ""), flush=True)
        if info["status"] == "technical_failed":
            # Preserve the technical attempt and let the supervisor repeat this same input.
            break
    status = (
        "admitted"
        if tuple(record["arms"]) == ARMS
        else (
            "technical_failed"
            if any(r["status"] == "technical_failed" for r in record["arm_status"].values())
            else "physical_failed"
        )
    )
    record.update(status=status)
    if status == "admitted":
        del exe, values, data, all_days, part, prefix
        # Exercise the actual long-fit training entry on every arm and both training lengths.
        for count in (roster.DAYS, DAYS):
            case = case_input(attempt, site, record["origin"]["case"], ident, count)
            row_input = dict(
                site=site,
                case=record["origin"]["case"],
                report=sha(dest / "run.json"),
                arms={k: v["sha"] for k, v in record["arms"].items()},
            )
            for name in ARMS:
                training_arm(attempt, row_input, case, name)
            del case
        record["training_readback"] = dict(days=[roster.DAYS, DAYS], arms=list(ARMS), exact_original_reader=True)
    record.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(dest / "run.json", record)
    return dict(
        status=status,
        reason=None
        if status == "admitted"
        else "; ".join(
            f"{arm}: {r.get('reason', '')}" for arm, r in record["arm_status"].items() if r["status"] != "admitted"
        ),
        run=sha(dest / "run.json"),
        arms={k: v["sha"] for k, v in record["arms"].items()},
        arm_status={k: v["status"] for k, v in record["arm_status"].items()},
        cpu_s=record["cpu_s"],
        wall_s=record["wall_s"],
        peak_mib=record["peak_mib"],
    )


def validate_labels(folder, row, case, physical, *, rehash=True):
    """Recheck artifact and source lineage for an independent later training consumer."""
    path = folder / "labels" / row["site"] / "run.json"
    record = read_json(path)
    info = dict(
        site=row["site"],
        case=case["case"],
        report=sha(path),
        arms={name: arm["sha"] for name, arm in record["arms"].items()},
    )
    verify(
        record["origin"]["case"] == case["case"]
        and record["old_labels"] == row["label_run"]
        and record["physical"] == physical["receipt"]
        and record["status"] == "admitted"
        and record["days"] == DAYS
        and tuple(info["arms"]) == ARMS
        and record["source"] == scripts(SOURCE)
        and record["script"] == scripts(("daily_labels",))
        and record["method"] == scripts(("scale2_long",)),
        "new long label lineage",
    )
    verify(
        record["training_readback"] == dict(days=[roster.DAYS, DAYS], arms=list(ARMS), exact_original_reader=True),
        "original long training reader",
    )
    for name, arm in record["arms"].items():
        verify(
            arm["prefix"]["pass_all"]
            and arm["prefix"]["source"]["daily"] == row["arms"][name]
            and arm["readback"]["all_exact"]
            and arm["last_clock"] == 455520
            and record["arm_status"][name]["status"] == "admitted",
            "ordinary long arm admission",
        )
        if rehash:
            check_file(path.parent / (name + ".npz"), arm["sha"])
    verify(record["arms"]["base"]["base_control"]["pass_all"], "24-year base parity")
    return info
