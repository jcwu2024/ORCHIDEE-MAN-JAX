"""B23a: paired, six-year native teacher labels with a controlled annual CO2 exposure."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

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
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--phase", required=True, choices=("pilot", "batch", "finalize", "verify"))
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
from . import bridge_direction_reference as old
from . import bridge_trace as trace
from . import compact_package as package
from . import daily_boundary
from . import daily_labels as native
from . import panel_directions as directions
from .compact_audit import array_sha, read_json, sha
from .compact_run import PARAMS, audit, execute
from .daily_fit import FIT_ARMS as ARMS
from .daily_fit import labels
from .delivery_capture import sha as digest
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .panel_labels import Compiler, commit_arm, peak

BASE = plan.BASE.parent / "enrich"
PLAN = Path(__file__).with_name("BRIDGE_ENRICH_PROTOCOL.md")
PLAN_SHA = "8102b1fcb59ff4dee5eefcdca68acc6e873963a18b6a1f93042d1ea141e37a5d"
SELECTION = "94f0dd993bf1ebf3a209e199ee5477faaf60851e8f23ea9f66632be2413e4416"
PILOTS = ("227.0-081.0", "309.0-089.0")
FACTORS = {"1.0": 1.0, "1.1": 1.1, "1.2": 1.2}
DAYS, CLOCK, YEARS, PHYSICS = old.DAYS, old.CLOCK, old.YEARS, old.PHYSICS
ATOL, CLOSURES = old.ATOL, old.CLOSURES
SOURCES = tuple(dict.fromkeys((*old.SOURCES, "daily_boundary", "bridge_enrich_reference")))
CALLER = ("bridge_enrich_reference", "bridge_direction_reference")
CONTROL = "c100-base"


def folder_of(root):
    return Path(root) / BASE / "teacher"


def factor_key(factor):
    verify(not isinstance(factor, (bool, np.bool_)) and float(factor) in FACTORS.values(), "B23 CO2 multiplier")
    return next(k for k, value in FACTORS.items() if float(factor) == value)


def arm_key(factor, arm):
    key = factor_key(factor)
    verify(arm in ARMS, "ordinary teacher arm")
    return "c" + str(round(float(key) * 100)) + "-" + arm


def expected_runs(role):
    verify(role in ("fit", "diagnostic"), "B23 site role")
    return ((1.0, "base"),) + (tuple((1.2, arm) for arm in ARMS) if role == "fit" else ((1.1, "base"), (1.2, "base")))


def expected_keys(role):
    return [arm_key(f, arm) for f, arm in expected_runs(role)]


def annual_co2(days):
    """Check the positive float64 source air array and noleap year/half-hour representation."""
    cc = np.asarray(days.air.ccanopy)
    n = len(days.end_clock)
    year = np.asarray(days.new_year)
    verify(
        n > 0
        and n % 365 == 0
        and cc.shape == (n, 48)
        and cc.dtype == np.float64
        and np.isfinite(cc).all()
        and (cc > 0).all()
        and year.dtype == np.bool_,
        "B23 CO2 array or complete years",
    )
    np.testing.assert_array_equal(year, np.arange(n) % 365 == 0)
    clock = np.asarray(days.end_clock)
    verify(clock.dtype.kind in "iu", "integer source clock")
    np.testing.assert_array_equal(clock, clock[0] + 48 * np.arange(n))
    annual = cc[::365, 0].copy()
    np.testing.assert_array_equal(cc.reshape(-1, 365 * 48), np.broadcast_to(annual[:, None], (len(annual), 365 * 48)))
    return annual


def changed_days(days, factor):
    """Host-side replacement of the one shared CO2 operand, preserving every other leaf."""
    value = FACTORS[factor_key(factor)]
    origin = annual_co2(days)
    co2 = np.asarray(days.air.ccanopy) * np.float64(value)
    changed = days._replace(air=days.air._replace(ccanopy=co2))
    np.testing.assert_array_equal(annual_co2(changed), origin * value)
    verify(
        changed.met is days.met
        and changed.new_year is days.new_year
        and changed.end_clock is days.end_clock
        and all(getattr(changed.air, k) is getattr(days.air, k) for k in days.air._fields if k != "ccanopy"),
        "B23 changed a non-CO2 operand",
    )
    if value == 1.0:
        np.testing.assert_array_equal(changed.air.ccanopy, days.air.ccanopy)
    return changed


def array_receipt(value):
    a = np.asarray(value)
    return dict(shape=list(a.shape), dtype=a.dtype.str, sha=array_sha(a))


def exposure(days, changed, factor, source, *, check_network=True):
    """Record actual six-year physical and derived neural CO2; optionally check all neural inputs."""
    value = FACTORS[factor_key(factor)]
    original = annual_co2(days)
    actual = annual_co2(changed)
    np.testing.assert_array_equal(original, source["co2"])
    np.testing.assert_array_equal(actual, original * value)
    np.testing.assert_array_equal(changed.air.ccanopy, np.asarray(days.air.ccanopy) * value)
    verify(
        changed.met is days.met
        and changed.new_year is days.new_year
        and changed.end_clock is days.end_clock
        and all(getattr(changed.air, k) is getattr(days.air, k) for k in days.air._fields if k != "ccanopy"),
        "B23 changed a non-CO2 operand",
    )
    if check_network:
        before = np.asarray(daily_boundary.atmosphere(days))
        after = np.asarray(daily_boundary.atmosphere(changed))
        np.testing.assert_array_equal(before[..., -1], days.air.ccanopy)
        np.testing.assert_array_equal(after[..., -1], changed.air.ccanopy)
        np.testing.assert_array_equal(before[..., :-1], after[..., :-1])
    return dict(
        factor=value,
        original=original.tolist(),
        actual=actual.tolist(),
        original_air=array_receipt(days.air.ccanopy),
        physical=array_receipt(changed.air.ccanopy),
        network=array_receipt(changed.air.ccanopy),
        other_operands_equal=True,
    )


def declared_input(root, data, site):
    item = old.declared_input(root, data, site)
    row = data.paths[(site, 6)][3]
    verify(set(row["arms"]) == set(ARMS), "original ordinary five arms")
    return dict(item, arms={name: row["arms"][name] for name in ARMS})


def selection(root, ident, data):
    record, stamp = plan.selection(root, ident, data)
    fit = list(record["fit"])
    long = list(record["extended"])
    diagnostic = sorted(set(data.rows) - set(fit))
    short = sorted(set(diagnostic) - set(long))
    verify(
        stamp == SELECTION
        and len(data.rows) == 58
        and len(fit) == len(set(fit)) == 38
        and len(diagnostic) == 20
        and len(long) == 8
        and len(short) == 12
        and set(long) <= set(diagnostic)
        and set(fit) <= set(data.rows)
        and PILOTS == (fit[0], record["diagnostic"][0])
        and PILOTS[1] in diagnostic
        and len(set(fit) & set(long)) == 0,
        "registered B23 B18 partitions",
    )
    return dict(
        fit=fit, diagnostic=diagnostic, long=long, short=short, sites=fit + diagnostic, pilots=list(PILOTS)
    ), stamp


def contract(root, ident, data):
    verify(
        sha(PLAN) == PLAN_SHA
        and ident["backend"] == "cpu"
        and ident["x64"]
        and not ident["disable_jit"]
        and DAYS == 2190,
        "B23 protocol or runtime",
    )
    groups, stamp = selection(root, ident, data)
    return dict(
        format=1,
        protocol=PLAN_SHA,
        selection=stamp,
        runtime=ident,
        physics=PHYSICS,
        source=scripts(SOURCES),
        original=data.evidence,
        **groups,
        days=DAYS,
        years=list(YEARS),
        initial_clock=CLOCK,
        arms=list(ARMS),
        multipliers={k: list(native.ARMS[k]) for k in ARMS},
        factors=FACTORS,
        parameter_axes=list(PARAMS),
        inputs={site: declared_input(root, data, site) for site in groups["sites"]},
    )


def frozen_contract(root, ident, data, pilot=False):
    expect = contract(root, ident, data)
    path = folder_of(root) / "contract.json"
    if pilot and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, expect)
    verify(read_json(path) == expect, "B23 frozen input contract changed")
    return expect, sha(path)


def role_of(spec, site):
    verify(site in spec["sites"], "unregistered B23 station")
    return "fit" if site in spec["fit"] else "diagnostic"


def group_of(spec, site):
    return "fit" if site in spec["fit"] else "long" if site in spec["long"] else "short"


def roster(spec, phase, shard=None):
    if phase == "pilot":
        verify(shard is None, "pilot has no shard")
        return spec["pilots"]
    if phase == "batch":
        verify(shard in range(4), "four B23 teacher shards")
        return [site for site in spec["sites"] if site not in spec["pilots"]][shard::4]
    verify(phase in ("finalize", "verify") and shard is None, "B23 complete roster")
    return spec["sites"]


def source_input(root, declared, site):
    source = old.source_input(root, declared, site)
    case_dir = Path(root) / declared["case_folder"] / "cases" / site
    label_dir = Path(root) / declared["label_folder"] / "labels" / site
    weather = read_json(case_dir / "weather/run.json", source["origin"]["weather"])
    annual = [y["co2"] for y in weather["years"]]
    verify(len(annual) == len(YEARS) and np.isfinite(annual).all(), "original annual CO2")
    np.testing.assert_allclose([min(annual), max(annual)], [318.57, 322.48], atol=1e-10, rtol=0)
    # This source branch has physiological CO2 fertilization but neither
    # direct Vcmax downregulation nor river-routing CO2 exchange. Bind the
    # effective original deck, not a new run.def.
    from jax_orchidee.driver.init import parse_run_def_bool
    from jax_orchidee.driver.run_def_materialization import read_run_def_values

    deck = Path(root) / declared["case_folder"] / "bundles" / site / "used_run.def"
    verify(sha(deck) == source["origin"]["bundle"]["deck"], "original effective deck")
    values = read_run_def_values(deck)
    flags = {k: parse_run_def_bool(values[k]) for k in ("DOWNREGULATION_CO2", "RIVER_ROUTING")}
    verify(not flags["DOWNREGULATION_CO2"], "B23 compact CO2 route requires disabled downregulation")
    # sechiba.f90::sechiba_main 1227-1249 needs both RIVER_ROUTING
    # and nbp_glo > 1. This driver advances exactly one restart column,
    # with a scalar ARJV and one (day,48) forcing field per run.
    bundle = source["origin"]["bundle"]
    verify(bundle["site_code"] == bundle["start"]["site"] == site, "B23 requires one station per physical column")
    flags["routing_active"] = False
    original = read_json(label_dir / "run.json", declared["report"])
    ordinary = {}
    for name in ARMS:
        arm = original["arms"][name]
        verify(arm["sha"] == declared["arms"][name], "original five-arm identity")
        check_parameters(dict(arm, arjv=source["arjv"]), source, name)
        ordinary[name] = dict(sha=arm["sha"], parameters=arm["parameters"], multipliers=arm["multipliers"])
    return dict(source, co2=annual, ordinary=ordinary, co2_flags=flags)


def check_parameters(arm, source, name):
    verify(name in ARMS and arm["multipliers"] == list(native.ARMS[name]), (name, "ordinary multipliers"))
    np.testing.assert_array_equal(arm["parameters"], np.asarray(source["parameters"]) * np.asarray(native.ARMS[name]))
    np.testing.assert_array_equal(arm["arjv"], source["arjv"])


def derived_origin(source, site, role):
    """Pin a derived-case key without copying its original atmosphere or restart."""
    factors = sorted({factor_key(f) for f, _ in expected_runs(role)})
    overlay = dict(
        protocol=PLAN_SHA,
        site=site,
        role=role,
        parent=source["origin"]["case"],
        forcing=source["origin"]["forcing"],
        annual=source["co2"],
        factors=factors,
    )
    key = digest(json.dumps(overlay, sort_keys=True, separators=(",", ":")).encode("utf8"))
    return dict(source["origin"], case=key, co2_overlay=overlay)


def header(spec, stamp, site, number):
    return dict(
        protocol=PLAN_SHA,
        contract=stamp,
        selection=spec["selection"],
        site=site,
        role=role_of(spec, site),
        group=group_of(spec, site),
        attempt=number,
        original=spec["inputs"][site],
    )


def check_case(case, source):
    old.check_case(case, source)
    np.testing.assert_array_equal(annual_co2(case.days), source["co2"])


def check_metrics(metrics, source, name):
    check_parameters(metrics, source, name)
    verify(
        metrics["last_clock"] == CLOCK + DAYS * 48
        and set(metrics["closure"]) == set(CLOSURES)
        and all(0 <= x < (1e-7 if k == "energy" else ATOL) for k, x in metrics["closure"].items())
        and np.isfinite(metrics["min_soil_K"]),
        "ordinary native physical gates",
    )
    old.check_years(metrics["annual"])
    verify(
        metrics["annual_delta_from_original_base"]
        == directions.annual_delta(metrics["annual"], source["original"]["annual"]),
        "annual paired response receipt",
    )


def expected_exposure(source, factor):
    key = factor_key(factor)
    annual = np.asarray(source["co2"], dtype=np.float64)
    original = np.repeat(annual, 365 * 48).reshape(-1, 48)
    actual = original * FACTORS[key]
    return dict(
        factor=FACTORS[key],
        original=annual.tolist(),
        actual=(annual * FACTORS[key]).tolist(),
        original_air=array_receipt(original),
        physical=array_receipt(actual),
        network=array_receipt(actual),
        other_operands_equal=True,
    )


def field_receipts(fields):
    return {name: array_receipt(x) for name, x in sorted(fields.items())}


def check_control(control, source, files):
    check_metrics(control["metrics"], source, "base")
    verify(
        control["metrics"]["factor"] == 1.0
        and control["comparison"]["source"] == source["original"]
        and set(control["original_fields"]) == set(control["actual_fields"])
        and set(control["comparison"]["fields"]) == set(control["actual_fields"]) | {"zero_gpp_steps", "zero_gpp_days"},
        "B23 zero-control receipt",
    )
    zero = control["comparison"]
    if zero["exact"]:
        verify(control["original_fields"] == control["actual_fields"], "exact zero-control fingerprints")
    if not zero["failed"]:
        old.check_zero(zero, source)
    if "diagnostic_sha" in control:
        verify(files["c100-base-diagnostic.npz"]["sha"] == control["diagnostic_sha"], "zero-control retained bytes")
    verify(
        not control["certified"] or (not zero["failed"] and (zero["exact"] or "diagnostic_sha" in control)),
        "uncertified zero control",
    )


def evaluate_fields(case, days, fields, end, source, arm):
    metrics = audit(fields, case.state, end, 0, YEARS[0])
    checks = native.validate(fields, days.end_clock, case.state)
    for key in ("lai", "veget", "vcmax", "temp_growth"):
        np.testing.assert_array_equal(fields[key][0], getattr(case.state.plant, key), err_msg=key)
    checks["annual_delta_from_original_base"] = directions.annual_delta(metrics["annual"], source["original"]["annual"])
    return dict(**arm, **metrics, **checks)


def zero_control(folder, record, metrics, fields, original, source):
    """Keep exact old-state equivalence as hashes; retain nonexact output when necessary."""
    zero = directions.zero_readback(fields, original)
    item = dict(
        metrics=metrics,
        comparison=dict(source=source["original"], **zero),
        actual_fields=field_receipts(fields),
        original_fields=field_receipts(original),
        certified=False,
    )
    record["control"] = item
    write(folder / "run.json", record)
    if not zero["exact"]:
        try:
            item["diagnostic_sha"] = package.save_npz(folder / "c100-base-diagnostic.npz", fields)
        except Exception as exc:
            item["diagnostic_error"] = repr(exc)
            if not zero["failed"]:
                raise
    verify(not zero["failed"], ("zero change exceeds original tolerance", zero["failed"]))
    old.check_zero(item["comparison"], source)
    prefix = folder / "c100-base-diagnostic.npz"
    if prefix.exists():
        loaded = package.read_npz(prefix, item["diagnostic_sha"])
        old.compare_readback(loaded, fields)
    else:
        verify(item["actual_fields"] == item["original_fields"], "exact zero-control label bytes")
    item["certified"] = True


def run_arms(folder, record, data, site, source, compiler, proc, started):
    import jax

    case = data.case(site, 6)
    check_case(case, source)
    original = old.original_target(data, site, case, source)
    record["source_fields"] = sorted(original)
    write(folder / "run.json", record)
    role = record["enrich"]["role"]
    current = None
    for factor, name in expected_runs(role):
        key = factor_key(factor)
        label = arm_key(factor, name)
        t, c = perf_counter(), process_time()
        actual = np.asarray(case.params, dtype=np.float64) * np.asarray(native.ARMS[name], dtype=np.float64)
        arm = dict(
            factor=factor,
            arm=name,
            parameters=actual.tolist(),
            multipliers=list(native.ARMS[name]),
            arjv=float(case.site.arjv),
        )
        check_parameters(arm, source, name)
        phase = "exposure"
        end = daily = z = fields = loaded = None
        try:
            if key != current:
                adjusted = changed_days(case.days, factor)
                proof = exposure(case.days, adjusted, factor, source)
                verify(proof == expected_exposure(source, factor), "registered actual CO2")
                values = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, adjusted)))
                np.testing.assert_array_equal(jax.device_get(values[3].air.ccanopy), adjusted.air.ccanopy)
                record["exposures"][key] = proof
                current = key
                write(folder / "run.json", record)
            arm["exposure"] = record["exposures"][key]["physical"]["sha"]
            phase = "compile"
            exe, build = compiler.get(values)
            phase = "physical transition"
            (end, (daily, z)), timing = execute(exe, values[0], values[1], jax.device_put(actual), values[3])
            end, daily, z = jax.device_get((end, daily, z))
            phase = "native audit"
            fields = package.flatten(daily)
            verify(not (fields.keys() & z.keys()), "physical label key collision")
            fields.update(z)
            verify(sorted(fields) == record["source_fields"], "full original native label schema")
            arm.update(build=build, timing=timing)
            metrics = evaluate_fields(case, adjusted, fields, end, source, arm)
            check_metrics(metrics, source, name)
            phase = "publication"
            peak(proc)
            if label == CONTROL:
                phase = "zero change"
                zero_control(folder, record, metrics, fields, original, source)
                record["control"].update(cpu_s=process_time() - c, wall_s=perf_counter() - t)
            else:
                phase = "publication"
                record.update(**old.measurements(proc, started))
                commit_arm(folder, record, label, fields, metrics)
                phase = "public label readback"
                loaded, proof = labels(folder, record["origin"], label, adjusted)
                verify(proof["daily"] == record["arms"][label]["sha"], "public B23 label SHA")
                np.testing.assert_array_equal(proof["parameters"], actual)
                native.validate(loaded, adjusted.end_clock, case.state)
                old.compare_readback(fields, loaded)
                peak(proc)
                record["readbacks"][label] = dict(
                    sha=proof["daily"],
                    parameters=proof["parameters"],
                    fields=sorted(loaded),
                    exposure=arm["exposure"],
                    exact=True,
                    cpu_s=process_time() - c,
                    wall_s=perf_counter() - t,
                )
            record.update(**old.measurements(proc, started))
            write(folder / "run.json", record)
            print(site, label, "verified", round(record["peak_mib"], 2), flush=True)
        except Exception as exc:
            status = old.error_kind(exc, phase)
            if phase == "zero change" and record["control"] and not record["control"]["comparison"]["failed"]:
                status = "technical_failed"
            record["failures"][label] = dict(
                **{k: arm[k] for k in ("factor", "arm", "parameters", "multipliers", "arjv")},
                status=status,
                phase=phase,
                reason=f"{type(exc).__name__}: {exc}",
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
            )
            record.update(**old.measurements(proc, started))
            write(folder / "run.json", record)
            print(site, label, status, record["failures"][label]["reason"], flush=True)
            if status == "technical_failed":
                break
        finally:
            if label == CONTROL:
                del original
            del end, daily, z, fields, loaded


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
        enrich=header(spec, stamp, site, number),
        parameter_axes=list(PARAMS),
        exposures={},
        control=None,
        arms={},
        failures={},
        readbacks={},
    )


def mapped_arms(run):
    answer = {}
    for f, arm in expected_runs(run["enrich"]["role"])[1:]:
        key = arm_key(f, arm)
        if key in run["readbacks"]:
            answer.setdefault(factor_key(f), {})[arm] = run["arms"][key]["sha"]
    return answer


def zero_passed(run):
    return bool(run["control"] and run["control"]["certified"] and CONTROL not in run["failures"])


def outcome(run, interrupted=False):
    if any(v["status"] == "physical_failed" for v in run["failures"].values()) or (
        run["control"] and run["control"]["comparison"]["failed"]
    ):
        return "physical_failed"
    expected = expected_keys(run["enrich"]["role"])[1:]
    if interrupted or run.get("technical_failure") or run["failures"] or not zero_passed(run):
        return "technical_failed"
    return "admitted" if list(run["readbacks"]) == expected else "technical_failed"


def unfinished(run):
    keys = expected_keys(run["enrich"]["role"])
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
    unattempted, unverified = unfinished(run) if run else (expected_keys(start["header"]["role"]), [])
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
    verify(not (folder / "attempt.json").exists(), "B23 attempt already sealed")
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
        source = source_input(args.root, spec["inputs"][site], site)
        record.update(original=source, origin=derived_origin(source, site, role_of(spec, site)))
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
        and run["enrich"] == expected
        and run["runtime"] == spec["runtime"]
        and run["physics"] == spec["physics"]
        and run["source"] == scripts(old.PHYSICAL_SOURCE)
        and run["script"] == scripts(("daily_labels",))
        and run["caller"] == scripts(CALLER)
        and run["parameter_axes"] == list(PARAMS)
        and run["environment"] == ENV
        and run["affinity"] == [run["cpu"]]
        and run["backend"] == "cpu"
        and run["precision"] == "float64",
        "B23 public label manifest",
    )
    jobs = expected_runs(expected["role"])
    keys = expected_keys(expected["role"])
    exposures = list(dict.fromkeys(factor_key(f) for f, _ in jobs))
    for group, valid in (
        (run["exposures"], exposures),
        (run["arms"], keys[1:]),
        (run["readbacks"], keys[1:]),
        (run["failures"], keys),
    ):
        verify(list(group) == [k for k in valid if k in group], "B23 registered trajectory order")
    verify(run["readbacks"].keys() <= run["arms"].keys(), "readback without published label")
    if "original" not in run:
        verify(
            not (run["exposures"] or run["control"] or run["arms"] or run["failures"] or run["readbacks"])
            and "origin" not in run,
            "unverified B23 original inputs",
        )
        return
    verify(
        run["original"] == source
        and run["origin"] == derived_origin(source, expected["site"], expected["role"])
        and source["origin"]["bundle"]["package"] == spec["runtime"]["source_sha256"],
        "B23 original or overlay identity",
    )
    if run["exposures"]:
        verify(
            run["source_fields"] == sorted(set(run["source_fields"])) and run["source_fields"], "source label schema"
        )
    for key, proof in run["exposures"].items():
        verify(proof == expected_exposure(source, FACTORS[key]), "B23 changed actual exposure")
    if run["control"] is not None:
        m = run["control"]["metrics"]
        verify(m["exposure"] == run["exposures"]["1.0"]["physical"]["sha"], "B23 base exposure")
        check_control(run["control"], source, files)
        verify(
            set(run["control"]["original_fields"]) == set(run["source_fields"]), "zero-control complete source schema"
        )
    for factor, arm in jobs:
        label = arm_key(factor, arm)
        if label in run["arms"]:
            m = run["arms"][label]
            check_metrics(m, source, arm)
            verify(
                m["factor"] == factor
                and m["arm"] == arm
                and m["exposure"] == run["exposures"][factor_key(factor)]["physical"]["sha"]
                and m["sha"] == files[label + ".npz"]["sha"],
                "published B23 arm identity",
            )
        if label in run["failures"]:
            fail = run["failures"][label]
            check_parameters(fail, source, arm)
            verify(
                fail["factor"] == factor
                and fail["arm"] == arm
                and fail["status"] in ("physical_failed", "technical_failed")
                and fail["reason"]
                and (fail["status"] != "physical_failed" or label not in run["arms"]),
                "B23 failed trajectory evidence",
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
                "B23 full public readback proof",
            )


def inspect_attempt(folder, expected, spec, source, *, rehash=False):
    receipt = read_json(folder / "attempt.json")
    old.verify_inventory(folder, receipt["files"], rehash=rehash)
    files = receipt["files"]
    start = receipt["start"]
    if "start.json" in files:
        verify(read_json(folder / "start.json", files["start.json"]["sha"]) == start, "B23 start bytes")
        verify(
            start["header"] == expected
            and start["identity"]["physics"] == spec["physics"]
            and start["identity"]["backend"] == "cpu"
            and start["identity"]["precision"] == "float64"
            and start["environment"] == ENV
            and start["affinity"] == [start["identity"]["cpu"]],
            "B23 start identity",
        )
    else:
        verify(
            start == dict(header=expected, identity=None) and receipt["interrupted"] and "run.json" not in files,
            "unstamped attempt",
        )
    report = files.get("run.json", {}).get("sha")
    verify(receipt["report"] == report, "B23 run digest")
    if report is None:
        run = None
        state, arms, failures, zero = "technical_failed", {}, {}, False
        missing, unverified = expected_keys(expected["role"]), []
    else:
        run = read_json(folder / "run.json", report)
        check_run(run, expected, spec, source, files)
        verify(run["cpu"] == start["identity"]["cpu"], "B23 attempt CPU identity")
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
        "B23 terminal attempt",
    )
    return receipt, sha(folder / "attempt.json")


def site_summary(root, output, spec, stamp, site, *, rehash=False):
    source = source_input(root, spec["inputs"][site], site)
    attempts = old.attempt_paths(output, site)
    verify(attempts, ("B23 missing station", site))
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
    return dict(site=site, role=role_of(spec, site), group=group_of(spec, site), **history[-1], attempts=history)


def process_site(args, spec, stamp, site, data, compiler, proc, ids):
    folders = old.attempt_paths(args.output, site)
    if folders:
        for i, folder in enumerate(folders, 1):
            if not (folder / "attempt.json").exists():
                verify(i == len(folders), "previous B23 attempt unfinished")
                recover_interruption(folder, header(spec, stamp, site, i))
        prior = site_summary(args.root, args.output, spec, stamp, site)
        if prior["status"] != "technical_failed":
            print(site, prior["status"], "already terminal", flush=True)
            return
    process_attempt(args, spec, stamp, site, data, compiler, proc, ids, len(folders) + 1)


def complete_sites(root, output, spec, stamp):
    index = output / "sites"
    verify(index.is_dir() and {p.name for p in index.iterdir()} == set(spec["sites"]), "complete B23 station roster")
    return {s: site_summary(root, output, spec, stamp, s) for s in spec["sites"]}


def pilots_ready(root, output, spec, stamp):
    for site in spec["pilots"]:
        row = site_summary(root, output, spec, stamp, site, rehash=True)
        verify(row["status"] == "admitted", ("B23 pilot must be admitted", site))


def read(root, row, case, factor, arm):
    """Read a successful public label after authenticating the original case and exact CO2 overlay."""
    key, name = factor_key(factor), arm_key(factor, arm)
    verify(key != "1.0" and arm in row["arms"].get(key, {}), "B23 new label did not complete")
    folder = Path(root) / row["folder"]
    verify(folder.resolve().is_relative_to(folder_of(root).resolve()), "B23 teacher label path")
    manifest = read_json(folder / "run.json", row["report"])
    source = manifest["original"]
    verify(
        manifest["enrich"]["site"] == row["site"]
        and manifest["enrich"]["role"] == row["role"]
        and manifest["enrich"]["group"] == row["group"]
        and manifest["enrich"]["protocol"] == PLAN_SHA
        and manifest["origin"] == derived_origin(source, row["site"], row["role"])
        and manifest["caller"] == scripts(CALLER),
        "B23 station, role or overlay",
    )
    check_case(case, source)
    adjusted = changed_days(case.days, factor)
    co2 = exposure(case.days, adjusted, factor, source, check_network=False)
    verify(manifest["exposures"][key] == co2, "B23 derived input concentration")
    m, receipt = manifest["arms"][name], manifest["readbacks"][name]
    check_metrics(m, source, arm)
    verify(
        m["factor"] == FACTORS[key]
        and m["arm"] == arm
        and m["exposure"] == receipt["exposure"] == co2["physical"]["sha"]
        and m["sha"] == receipt["sha"] == row["arms"][key][arm]
        and receipt["exact"]
        and row["zero_control"] == zero_passed(manifest),
        "B23 arm concentration or label proof",
    )
    fields, proof = labels(folder, manifest["origin"], name, adjusted)
    verify(proof["report"] == row["report"] and proof["daily"] == row["arms"][key][arm], "B23 label hash")
    np.testing.assert_array_equal(proof["parameters"], m["parameters"])
    native.validate(fields, adjusted.end_clock, case.state)
    verify(sorted(fields) == receipt["fields"] == manifest["source_fields"], "B23 full target fields")
    return np.asarray(proof["parameters"], dtype=np.float64), fields


def verify_saved_metrics(fields, case, days, metrics, source, arm):
    end = SimpleNamespace(clock=fields["clock"][-1], plant=SimpleNamespace(carbon=fields["carbon"][-1]))
    actual = evaluate_fields(case, days, fields, end, source, {})
    verify(all(metrics[k] == v for k, v in actual.items()), "independent B23 physical audit")
    check_metrics(metrics, source, arm)


def verify_control(folder, run, case, source, original):
    control = run["control"]
    if control is None:
        return dict(status="unattempted", certified=False)
    verify(control["original_fields"] == field_receipts(original), "original zero-control arrays changed")
    if "diagnostic_sha" in control:
        fields = package.read_npz(folder / "c100-base-diagnostic.npz", control["diagnostic_sha"])
    elif control["comparison"]["exact"]:
        fields = original
    else:
        verify(not control["certified"], "uncertified zero control has no retained bytes")
        return dict(
            status="failed_without_bytes", certified=False, reason=control.get("diagnostic_error", "interrupted")
        )
    verify(control["actual_fields"] == field_receipts(fields), "zero-control raw array hashes")
    comparison = dict(source=source["original"], **directions.zero_readback(fields, original))
    verify(comparison == control["comparison"], "independent zero-control comparison")
    verify_saved_metrics(fields, case, changed_days(case.days, 1.0), control["metrics"], source, "base")
    return dict(status="checked", certified=zero_passed(run), exact=comparison["exact"], failed=comparison["failed"])


def verify_site(root, spec, stamp, data, site, row):
    source = source_input(root, spec["inputs"][site], site)
    case = data.case(site, 6)
    check_case(case, source)
    original = old.original_target(data, site, case, source)
    details = []
    for attempt in row["attempts"]:
        folder = Path(root) / attempt["folder"]
        receipt, key = inspect_attempt(folder, header(spec, stamp, site, attempt["number"]), spec, source, rehash=True)
        verify(key == attempt["receipt"], "B23 verification attempt digest")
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
                adjusted = changed_days(case.days, FACTORS[f])
                verify(proof == exposure(case.days, adjusted, FACTORS[f], source), "independent B23 input exposure")
            if "source_fields" in run:
                verify(run["source_fields"] == sorted(original), "original full native schema")
            result["zero"] = verify_control(folder, run, case, source, original)
            for factor, arm in expected_runs(row["role"])[1:]:
                label = arm_key(factor, arm)
                if label not in run["arms"]:
                    continue
                f = factor_key(factor)
                adjusted = changed_days(case.days, factor)
                try:
                    fields, readback = labels(folder, run["origin"], label, adjusted)
                    metrics = run["arms"][label]
                    verify(
                        readback["daily"] == metrics["sha"] and sorted(fields) == sorted(original),
                        "independent B23 new label",
                    )
                    np.testing.assert_array_equal(readback["parameters"], metrics["parameters"])
                    verify_saved_metrics(fields, case, adjusted, metrics, source, arm)
                    if label in run["readbacks"]:
                        verify(sorted(fields) == run["readbacks"][label]["fields"], "B23 readback field names")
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
        groups={
            group: {
                status: sum(row["group"] == group and row["status"] == status for row in rows.values())
                for status in old.TERMINAL
            }
            for group in ("fit", "long", "short")
        },
        zero_controls=sum(row["zero_control"] for row in rows.values()),
        new_labels=sum(len(arms) for row in rows.values() for arms in row["arms"].values()),
        factor_labels={key: sum(len(row["arms"].get(key, {})) for row in rows.values()) for key in ("1.1", "1.2")},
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
    scheduled = roster(spec, args.phase, args.shard)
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
        compiler = Compiler()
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
            "B23 collection contract or CPU changed",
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
    slots = {"pilot": ("pilot", None), **{f"batch-{i}": ("batch", i) for i in range(4)}}
    verify(index.is_dir() and {p.name for p in index.iterdir()} == set(slots), "B23 five worker slots")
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
                scheduled = roster(spec, phase, shard)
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
                    "B23 worker receipt",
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
    verify(all(rows[s]["status"] == "admitted" for s in spec["pilots"]), "B23 pilot gates")
    workers = worker_inventory(root, output, spec, stamp, rows)
    return dict(
        contract=stamp,
        protocol=PLAN_SHA,
        selection=spec["selection"],
        source=spec["source"],
        runtime=spec["runtime"],
        physics=PHYSICS,
        pilots={s: rows[s]["receipt"] for s in spec["pilots"]},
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
        "B23 full teacher seal",
    )
    return record, marker["run"]


def finalize(args, spec, stamp, data, proc, ids, started):
    if (args.output / "complete.json").exists():
        return teacher_seal(args.root, spec["runtime"], data)
    record = teacher_record(args.root, args.output, spec, stamp)
    path = args.output / "run.json"
    if path.exists():
        previous = read_json(path)
        verify(all(previous[k] == v for k, v in record.items()), "B23 unfinished finalization changed")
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
            peak(proc)
            write(folder / "run.json", {**result, **old.measurements(proc, started)})
            print("verify", site, row["status"], flush=True)
        current = None
        verify(
            list(result["sites"]) == spec["sites"]
            and teacher_seal(args.root, spec["runtime"], data)[1] == key
            and proc.cpu_affinity() == [args.cpu],
            "full independent B23 readback",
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
    verify(paths, "B23 independent full-array verification required")
    marker = read_json(paths[0])
    check = read_json(paths[0].parent / "run.json", marker["run"])
    verify(
        marker == dict(run=marker["run"], sites=len(teacher["sites"]))
        and check["teacher"] == teacher_key
        and check["contract"] == teacher["contract"]
        and check["protocol"] == PLAN_SHA
        and check["selection"] == teacher["selection"]
        and check["source"] == teacher["source"]
        and check["runtime"] == teacher["runtime"]
        and list(check["sites"]) == list(teacher["sites"])
        and not (paths[0].parent / "failure.json").exists(),
        "B23 independent verification seal",
    )
    for site, row in teacher["sites"].items():
        proof = check["sites"][site]
        verify(
            (proof["role"], proof["group"], proof["status"]) == (row["role"], row["group"], row["status"])
            and len(proof["attempts"]) == len(row["attempts"]),
            "B23 verified station and attempts",
        )
        for a, q in zip(row["attempts"], proof["attempts"], strict=True):
            verify(
                (a["number"], a["receipt"], a["status"]) == (q["number"], q["receipt"], q["status"])
                and a["zero_control"] == q["zero"]["certified"],
                "B23 checked attempt/zero proof",
            )
            for f, arms in a["arms"].items():
                for name, sha_value in arms.items():
                    evidence = q["arms"][f][name]
                    verify(
                        evidence["status"] == "checked"
                        and evidence["sha"] == sha_value
                        and evidence["report"] == a["report"]
                        and evidence["fields"] > 0,
                        "B23 checked new label proof",
                    )
    return marker["run"]


def sealed(root, ident, data):
    """Return all fixed station records and compact teacher/verification evidence."""
    teacher, teacher_key = teacher_seal(root, ident, data)
    checked = verification_seal(root, teacher, teacher_key)
    return teacher["sites"], dict(
        selection=teacher["selection"],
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
    trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == folder_of(args.root).resolve()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B23 local runtime and output",
    )
    data = trace.inputs(args.root, ident)
    data.cache_size = 1
    spec, stamp = frozen_contract(args.root, ident, data, args.phase == "pilot")
    if args.phase in ("pilot", "batch"):
        verify(not (args.output / "complete.json").exists(), "B23 teacher already sealed")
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
