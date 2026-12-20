"""Reproduce the first rejected warm-column interval for training site 249. Diagnostics only."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import compact_run as run
from . import daily_labels
from . import scale2_teacher as teacher
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITE = "249.0-111.0"
ARM = "vc90"
ERROR = "new heat profile is outside warm branch"
SOURCES = teacher.SOURCES + ("scale2_heat_check",)


def crossing(minima, profiles, threshold):
    """First rejected interval in source order, ignoring values beyond that interval."""
    verify(minima.ndim == 1 and profiles.shape == (48, 1, 32, 2), "thermal trace shape")
    day = first_bad(minima, threshold)
    index = first_bad(np.min(profiles, axis=(1, 2, 3)), threshold)
    now = profiles[index, 0]
    hits = np.argwhere(now <= threshold)
    year, offset = divmod(day, 365)
    month = int(np.searchsorted(np.cumsum(teacher.roster.MONTHS), offset, side="right"))
    return dict(
        date=f"{teacher.START + year:04d}-{month + 1:02d}-{offset - int(sum(teacher.roster.MONTHS[:month])) + 1:02d}",
        day=day + 1,
        day_of_year=offset + 1,
        interval=index + 1,
        source_clock=teacher.CLOCK + day * 48 + index + 1,
        minimum_K=float(now.min()),
        threshold_K=float(threshold),
        margin_K=float(now.min() - threshold),
        affected=[dict(level=int(layer) + 1, pft=(1, 14)[slot], K=float(now[layer, slot])) for layer, slot in hits],
    )


def first_bad(temperatures, threshold):
    """A nonfinite entry cannot be interpreted as crossing a physical threshold."""
    for i, v in enumerate(temperatures):
        verify(np.isfinite(v), "nonfinite thermal trace")
        if v <= threshold:
            return i
    raise ValueError("no failed warm threshold")


def rejected(exe, *values):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    (error, diagnostics), timing = run.measured(lambda: jax.block_until_ready(exe(*values)))
    try:
        error.throw()
    except JaxRuntimeError as exc:
        verify(ERROR in str(exc), "unexpected physical rejection")
        return diagnostics, dict(error=str(exc), **timing)
    raise ValueError("missing physical rejection")


def compare_prefix(daily, fields, length):
    check = package.flatten(daily)
    verify(len(check) == 33 and length > 0, "daily schema")
    total = 0
    for key, value in check.items():
        a, b = value[:length], np.asarray(fields[key][:length])
        verify(len(a) == length and a.dtype == b.dtype, "prefix length or dtype")
        np.testing.assert_array_equal(a, b, err_msg=key)
        total += a.size
    return dict(days=length, fields=len(check), equal=total)


def load(args, ident):
    base = args.root / teacher.roster.OUTPUT
    _, selection, candidates = teacher.plan_contract(SimpleNamespace(output=base), False)
    row = candidates[-1]
    verify(row["site"] == SITE and row["rank"] == 6, "training diagnostic site")
    report, digest = teacher.validate_site(base, row, selection)
    summary, link = teacher.load_sealed(base, "long-ext")
    verify(
        summary["rows"][-1]["receipt_sha256"] == digest
        and report["arm_status"][ARM] == "physical_failed"
        and report["physical_verified"]
        and len(report["attempts"]) == 1,
        "frozen failure",
    )
    path = teacher.attempt_path(base, row, 1)
    labels = path / "labels" / SITE
    record = read_json(labels / "run.json")
    expected = record["arm_status"][ARM]
    verify(
        expected["stage"] == "simulation"
        and ERROR in expected["reason"]
        and ARM not in record["arms"]
        and not (labels / (ARM + ".npz")).exists(),
        "failed arm status",
    )
    site = teacher.labels.case_input(path, SITE, record["origin"]["case"], ident, teacher.labels.DAYS)
    actual = site.params * np.array(daily_labels.ARMS[ARM])
    np.testing.assert_array_equal(actual, expected["parameters"])
    np.testing.assert_array_equal(site.params, record["arm_status"]["base"]["parameters"])
    baseline = record["arms"]["base"]["sha"]
    prior = row["arms"][ARM]
    control = package.read_npz(labels / "base.npz", baseline)
    old = package.read_npz(args.root / teacher.roster.OLD / "labels" / SITE / (ARM + ".npz"), prior)
    inputs = dict(
        selection=selection,
        extension=link,
        site=digest,
        labels=sha(labels / "run.json"),
        case=record["origin"]["case"],
        previous=prior,
        control=baseline,
        original=site.params.tolist(),
        changed=actual.tolist(),
    )
    return site, actual, old, control, inputs


def diagnose(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from jax_orchidee.sechiba import thermosoil as th

    from . import compact_model as model

    source = scripts(SOURCES)
    ids = identity(args)
    verify(
        ids["physics"] == teacher.PHYSICS
        and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(),
        "physical model identity",
    )
    verify(
        not args.output.exists()
        and not args.output.resolve().is_relative_to((args.root / teacher.roster.OUTPUT).resolve()),
        "use a fresh, separate diagnostic output",
    )
    case, actual, old, control, inputs = load(args, ident)
    threshold = th.ZERO_CELSIUS + th.FR_DT / 2

    def arguments(p, days):
        return jax.block_until_ready(jax.device_put((case.site, case.state, p, days)))

    full = arguments(actual, case.days)
    exe, build = run.compile_checked(daily_labels.simulate, *full)
    (_, (diag, failed_labels)), failure = rejected(exe, *full)
    minima = np.asarray(diag.ledger.heat_min)
    n = first_bad(minima, threshold)
    verify(n >= teacher.roster.DAYS and len(minima) == teacher.labels.DAYS, "expected failure after six years")
    print("first rejected day", n + 1, failure, flush=True)
    prefix = run.interval(case.days, teacher.CLOCK, 0, n)
    day = jax.tree.map(lambda x: x[n], case.days)
    take = partial(model.advance, trace=True)
    head, headbuild = run.compile_checked(model.integrate, *arguments(actual, prefix))
    results = {}
    detail = {}
    for name, p in (("base", case.params), (ARM, actual)):
        (end, daily), cost = run.execute(head, *arguments(p, prefix))
        fields = package.flatten(daily)
        checks = run.audit(fields, case.state, end, 0, teacher.START)
        result = dict(
            closure=checks["closure"], last_clock=checks["last_clock"], min_soil_K=checks["min_soil_K"], cost=cost
        )
        verify(checks["min_soil_K"] > threshold and int(end.clock) == teacher.CLOCK + n * 48, "invalid prefix")
        inputs_day = jax.block_until_ready(jax.device_put((case.site, end, p, day)))
        if name == "base":
            result["prior"] = compare_prefix(daily, control, n)
            one, daybuild = run.compile_checked(take, *inputs_day)
            (_, (daily_base, trace)), result["single"] = run.execute(one, *inputs_day)
            for k, a in package.flatten(daily_base).items():
                np.testing.assert_array_equal(a, control[k][n], err_msg=k)
        else:
            result["prior"] = compare_prefix(daily, old, teacher.roster.DAYS)
            result["rejected_run"] = compare_prefix(daily, package.flatten(jax.tree.map(lambda x: x[:n], diag)), n)
            (_, (_, trace)), result["single"] = rejected(one, *inputs_day)
        results[name] = result
        detail[name] = (
            np.asarray(trace[4].next_state.ptn),
            np.asarray(trace[2].temp_sol),
            np.asarray(end.fast.thermal.ptn),
        )
        print(name, result, flush=True)
    event = crossing(minima, detail[ARM][0], threshold)
    i = event["interval"] - 1
    # Check the forcing of the heat solver through the offending step, never resume from it.
    for key, archived in (("base", control), (ARM, failed_labels)):
        np.testing.assert_array_equal(detail[key][1][: i + 1], np.asarray(archived["temp_sol"][n, : i + 1]))
        results[key]["verified_surface_intervals"] = i + 1
    event.update(air_K=float(day.air.temp_air[i]), new_year=bool(day.new_year))
    for name, (profile, surface, entry) in detail.items():
        before = entry if not i else profile[i - 1]
        if not i:
            verify(not bool(day.new_year), "annual reset needs its own entry trace")
        verify(np.all(before > threshold), "previous step already outside domain")
        results[name].update(
            previous_min_K=float(before.min()),
            surface_K=float(surface[i]),
            current_min_K=float(profile[i].min()),
            active_top_K=float(profile[i, 0, 0, 1]),
        )
    verify(results["base"]["current_min_K"] > threshold >= event["minimum_K"], "matched warm control")
    verify(scripts(SOURCES) == source, "source changed")
    output = dict(
        **ids,
        runtime=ident,
        site=SITE,
        arm=ARM,
        source=source,
        inputs=inputs,
        diagnostic_only=True,
        training_usable=False,
        threshold="ZERO_CELSIUS + FR_DT/2",
        failure=failure,
        event=event,
        results=results,
        build=[build, headbuild, daybuild],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output / "run.json", output)
    digest = sha(args.output / "run.json")
    write(args.output / "complete.json", dict(run=digest))
    print(event, digest, output["cpu_s"], output["wall_s"], output["peak_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=6)
    diagnose(parser.parse_args())
