"""C1 single-station strict forward and scalar parameter-adjoint timings."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    PJRT_NPROC="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)
NAMES = ("physics", "m48x20", "m96x20")
KINDS = ("forward", "vjp")
SEED = 43


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--name", choices=NAMES, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_runtime_core as core
from . import compact_model, compact_run, daily_run, rooted_model
from . import compact_package as package
from .compact_audit import array_sha, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
BASE = core.long.BASE / "bridge_644ca7bf/scale/runtime"


def location(root, name, kind):
    verify(name in NAMES and kind in KINDS, "C1 timing scope")
    return Path(root) / BASE / name / kind


def hot_repeats(name):
    verify(name in NAMES, "C1 timing model")
    return 2 if name == "physics" else 3


def kernel(name, kind):
    """Use the original public forward; checkpoint a full adjoint in annual blocks."""
    verify(name in NAMES and kind in KINDS, "C1 kernel registration")
    if kind == "forward":
        return compact_model.integrate if name == "physics" else rooted_model.integrate

    def physical(site, state, params, days, weights, norm, trace):
        if weights is not None or norm is not None or trace:
            raise ValueError("C1 physical adjoint inputs")
        end, daily = compact_model.integrate(site, state, params, days, remat=True)
        return end, daily, None

    def hybrid(site, state, params, days, weights, norm, trace):
        if trace:
            raise ValueError("C1 hybrid adjoint trace")
        code = rooted_model.encode(weights, norm, days)
        end, daily = rooted_model.scan(site, state, params, code, weights, norm, remat=True)
        return end, daily, None

    if name == "physics":
        return core.functions(physical, lambda _, column: column)["vjp"]
    return core.functions(hybrid, rooted_model.begin)["vjp"]


def sources(name):
    from . import bridge_scale_eval as scale

    hashes = scripts(
        tuple(
            dict.fromkeys(
                (
                    *package.SOURCES,
                    *core.long.SOURCES,
                    "compact_run",
                    "daily_inverse",
                    "daily_run",
                    "rooted_model",
                    "checked_fit",
                    "bridge_runtime_core",
                    "bridge_scale_eval",
                    "bridge_scale_runtime",
                )
            )
        )
    )
    if name != "physics":
        hashes |= scale.source_ids(name, "original")
        if name == "m48x20":
            hashes |= scripts(("bridge_expand_readback",))
    return hashes


def model_receipt(root, name, ident):
    from . import bridge_scale_eval as scale

    verify(name in NAMES[1:], "C1 hybrid forecast")
    if name == "m96x20":
        folder = scale.location(root, name, SEED, "original")
        record, digest = scale.sealed(root, name, SEED, "original", ident)
    else:
        from . import bridge_expand_assess as expand
        from . import bridge_expand_readback as readback

        folder = expand.forecast_path(root, "long", SEED)
        inputs = expand.verified_fit(root, SEED, "long")
        fit, meta, active, ck, _, admission = inputs
        scale.model_scope(meta, active, ck, name, SEED, ident, admission, None)
        record, digest = scale.weak_directions.complete_report(folder)
        readback.verify_receipt(record, digest, read_json(folder / "complete.json"), inputs, ident, expand.source_ids())
        roster = expand.capacity.original_roster(root, meta, active, "long")
        expand.evaluator.verify_long(record, meta, roster)
        verify(Path(record["fit_path"]).resolve() == fit.resolve() and record["fit"] == ck, "C1 reused B15 fit")
    verify(
        record["seed"] == SEED
        and core.SITE in record["training_windows"]
        and record["training_windows"][core.SITE] == 24
        and record["fit"]["step"] == scale.STEPS
        and sha(folder / "run.json") == digest,
        "C1 final model and forecast identity",
    )
    return folder, record, digest


def hybrid_data(root, name, ident, case, proof, physical):
    from . import rooted_boundary

    folder, record, digest = model_receipt(root, name, ident)
    entry = record["sites"][core.SITE]
    verify(entry["role"] == "main" and entry["physical"] == proof, "C1 identical physical case")
    np.testing.assert_array_equal(entry["parameters"], case.params)
    site = folder / core.SITE
    target = package.read_npz(site / "reference.npz", entry["reference"])
    verify(set(target) == {"clock", "obs", "carbon.valid"}, "C1 corresponding physical reference fields")
    for k, value in target.items():
        np.testing.assert_array_equal(value, physical[k], err_msg=k)
    old = entry["backends"]["strict"]
    attempt = read_json(site / "strict" / "attempt.json", old["attempt_receipt"])
    verify(all(old[k] == v for k, v in attempt.items()), "C1 strict attempt receipt")
    lineage = dict(
        fit=record["fit"],
        fit_path=record["fit_path"],
        training_protocol=record["training_protocol"],
        network=record["network"],
        parameters=record["parameters"],
        forecast=digest,
        seal=sha(folder / "complete.json"),
        reference=entry["reference"],
        attempt=old["attempt_receipt"],
        status=old["status"],
    )
    if old["status"] != "ok":
        verify(old["status"] == "failed" and old["reason"], "C1 recorded strict failure")
        return None, None, None, dict(lineage, reason=old["reason"])
    p, norm, loaded = rooted_boundary.load_fit(Path(record["fit_path"]), record["fit"]["step"])
    verify(loaded == record["fit"], "C1 authenticated final weights")
    daily = package.read_npz(site / "strict" / "base.npz", old["daily"])
    final = package.read_npz(site / "strict" / "base-end.npz", old["final"])
    return p, norm, (daily, final), dict(lineage, daily=old["daily"], final=old["final"])


def operands(root, name, ident, record):
    case, target, final, proof = core.physical_data(root, ident)
    sigma, cotangent = core.projection(target["obs"])
    p = norm = None
    reference = target, final
    record.update(
        case=case.origin["case"],
        restart=case.origin["initial"],
        weather=case.origin["weather"],
        physical=proof,
        arjv=float(case.site.arjv),
        params=np.asarray(case.params).tolist(),
        q=[1.0] * 4,
        sigma=array_sha(sigma),
        cotangent=array_sha(cotangent),
    )
    if name != "physics":
        p, norm, reference, record["model"] = hybrid_data(root, name, ident, case, proof, target)
    if reference is None:
        return None
    original = core.observation(reference[0]["obs"])
    verify(original.shape == (core.NOBS,), "C1 original trajectory observation")
    values = case.site, case.state, case.params, case.days, p, norm
    return case, reference, sigma, cotangent, original, jax.block_until_ready(jax.device_put(values))


def forward_result(name, case, result, reference):
    state, daily = result
    fields = package.flatten(daily)
    terminal = package.flatten(dict(column=state))
    if name == "physics":
        audit = compact_run.audit(fields, case.state, state, 0, 1963)
    else:
        audit = daily_run.audit(fields, case.state, state)
    verify(audit["last_clock"] == core.long.END_CLOCK, "C1 final clock")
    np.testing.assert_array_equal(fields["clock"], case.days.end_clock)
    np.testing.assert_array_equal(fields["obs"][:, 0] == 0, reference[0]["obs"][:, 0] == 0)
    checks = dict(
        closure=audit["closure"],
        last_clock=audit["last_clock"],
        daily_abs=core.compare_fields(fields, reference[0]),
        final_abs=core.compare_fields(terminal, reference[1]),
        daily_keys=len(fields),
        final_keys=len(terminal),
        same_zero_mask=True,
    )
    return dict(daily=fields, final=terminal), checks


def adjoint_result(result, original, cotangent):
    value, g = map(np.asarray, result)
    verify(
        value.shape == ()
        and g.shape == (4,)
        and value.dtype == g.dtype == np.dtype(np.float64)
        and original.shape == cotangent.shape == (core.NOBS,)
        and np.isfinite(value)
        and np.isfinite(g).all(),
        "C1 finite scalar and four multiplier derivatives",
    )
    error = float(abs(value - cotangent @ original))
    verify(error <= core.ATOL, ("C1 scalar projection difference", error))
    return dict(adjoint=dict(value=value, g=g)), dict(primal_abs=error)


def capture(path, record, arrays):
    for name, values in arrays.items():
        verify(name not in record["files"], "C1 immutable first sample")
        location = path / (name + ".npz")
        digest = package.save_npz(location, values)
        verify(core.compare_fields(values, package.read_npz(location, digest)) == 0, "C1 roundtrip")
        record["files"][name] = digest


def repeat_match(arrays, first):
    verify(set(arrays) == set(first), "C1 repeated output schema")
    for key, values in arrays.items():
        verify(core.compare_fields(values, first[key]) == 0.0, "C1 repeated values changed")


def hot_summary(samples, repeats):
    hot = [row for row in samples if row["hot"]]
    if len(hot) != repeats or any(row["status"] != "ok" for row in hot):
        return None
    result = {}
    for key in ("cpu_s", "wall_s"):
        values = [row[key] for row in hot]
        result[key] = dict(low=min(values), median=float(np.median(values)), high=max(values))
    return result


def execute_all(args, record, material, save):
    case, reference, sigma, cotangent, original, values = material
    capture(args.output, record, dict(projection=dict(sigma=sigma, cotangent=cotangent, original=original)))
    inputs = values if args.kind == "forward" else (np.ones(4, np.float64), cotangent, *values)
    record["stage"] = "compile"
    save()
    compiled, record["build"] = compact_run.compile_checked(kernel(args.name, args.kind), *inputs)
    record["stage"] = "execute"
    free = core.long.long_panel.free_virtual_kib() * 1024
    record["free_before_execution_bytes"] = free
    save()
    verify(record["build"]["temp_bytes"] < free - 384 * 2**20, ("C1 not enough commit headroom", free))
    first = None
    for i in range(1 + hot_repeats(args.name)):
        row = dict(repetition=i, hot=i > 0)
        start = process_time(), perf_counter()
        try:
            out, timing = compact_run.execute(compiled, *inputs)
            row.update(timing)
            result = jax.device_get(out)
            if args.kind == "forward":
                arrays, checks = forward_result(args.name, case, result, reference)
            else:
                arrays, checks = adjoint_result(result, original, cotangent)
            if first is None:
                capture(args.output, record, arrays)
                first = arrays
            else:
                repeat_match(arrays, first)
            row.update(status="ok", **checks)
            del result, out
        except Exception as exc:
            row.setdefault("cpu_s", process_time() - start[0])
            row.setdefault("wall_s", perf_counter() - start[1])
            row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        record["samples"].append(row)
        save()
        print(args.name, args.kind, i, row["status"], row["cpu_s"], record["peak_private_mib"], flush=True)
        if row["status"] != "ok":
            break
    record["hot"] = hot_summary(record["samples"], hot_repeats(args.name))
    record["status"] = "ok" if record["hot"] is not None else "failed"


def run(args):
    from . import bridge_scale_eval as scale

    started = process_time(), perf_counter()
    path = args.output
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.cpu == core.CPU
        and path.resolve() == location(args.root, args.name, args.kind).resolve()
        and not path.exists()
        and not args.cache.resolve().is_relative_to(path.resolve()),
        "C1 fresh registered output and CPU",
    )
    empty_cache = not args.cache.exists() or not any(args.cache.iterdir())
    proc, ident = runtime(args)
    record = dict(
        **identity(args),
        name=args.name,
        kind=args.kind,
        seed=None if args.name == "physics" else SEED,
        site=core.SITE,
        years=[1963, 2010],
        days=core.long.DAYS,
        start_clock=core.long.CLOCK,
        end_clock=core.long.END_CLOCK,
        parameter_names=compact_run.PARAMS,
        runtime=ident,
        environment=ENV,
        protocol=scale.protocol_digest(),
        source=sources(args.name),
        cache=str(args.cache.resolve()),
        cache_empty_at_start=empty_cache,
        stage="load",
        status="preparing",
        samples=[],
        files={},
    )
    verify(
        proc.cpu_affinity() == [core.CPU]
        and all(os.getenv(k) == v for k, v in ENV.items())
        and record["physics"] == core.long.long_panel.PHYSICS
        and record["backend"] == "cpu"
        and jax.config.jax_enable_x64,
        "C1 execution identity",
    )
    path.mkdir(parents=True, exist_ok=False)

    def save():
        mem = proc.memory_info()
        record.update(
            cpu_s=process_time() - started[0],
            wall_s=perf_counter() - started[1],
            peak_mib=mem.peak_wset / 2**20,
            peak_private_mib=mem.peak_pagefile / 2**20,
        )
        write(path / "run.json", record)

    save()
    try:
        material, record["load"] = compact_run.measured(operands, args.root, args.name, ident, record)
        save()
        if material is None:
            record.update(status="strict_unavailable", hot=None)
        else:
            execute_all(args, record, material, save)
        verify(
            proc.cpu_affinity() == [core.CPU]
            and record["source"] == sources(args.name)
            and record["protocol"] == scale.protocol_digest(),
            "C1 changed execution source",
        )
        record["stage"] = "complete"
        save()
        write(
            path / "complete.json",
            dict(run=sha(path / "run.json"), name=args.name, kind=args.kind, status=record["status"]),
        )
        print("complete", args.name, args.kind, record["status"], record["cpu_s"], flush=True)
        return record
    except Exception as exc:
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        save()
        write(path / "failure.json", dict(stage=record["stage"], reason=record["reason"], run=sha(path / "run.json")))
        raise


if __name__ == "__main__":
    run(cli)
