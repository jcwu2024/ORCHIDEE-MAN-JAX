"""B28: pinned full 48-year execution, AD and independent parameter perturbations."""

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


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--label", required=True)
    cli.add_argument("--kind", required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

# ruff: noqa: E402
import jax
import numpy as np
from jax.experimental import checkify

from . import bridge_runtime_core as core
from . import compact_package as package
from . import compact_run as ops
from .compact_audit import array_sha, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
REPEATS = 3


def location(root, label, kind):
    verify(label in core.LABELS and kind in core.KINDS, "B28 run registration")
    return root / core.BASE / label / kind


def sources():
    return scripts(
        tuple(
            dict.fromkeys(
                (
                    *package.SOURCES,
                    *core.long.SOURCES,
                    "daily_inverse",
                    "daily_run",
                    "compact_run",
                    "rooted_model",
                    "checked_fit",
                    "bridge_trial_assess",
                    "bridge_runtime_core",
                    "bridge_runtime",
                )
            )
        )
    )


def base_record(args, proc, ident):
    record = identity(args)
    verify(
        args.cpu == core.CPU
        and proc.cpu_affinity() == [core.CPU]
        and args.root.resolve() == ROOT.resolve()
        and all(os.getenv(k) == v for k, v in ENV.items())
        and record["physics"] == core.long.long_panel.PHYSICS
        and record["precision"] == "float64"
        and record["backend"] == "cpu"
        and sha(core.PLAN) == core.PLAN_SHA,
        "B28 version/affinity/CPU",
    )
    record.update(
        label=args.label,
        kind=args.kind,
        site=core.SITE,
        plan=core.PLAN_SHA,
        source=sources(),
        runtime=ident,
        years=[1963, 2010],
        start_clock=core.long.CLOCK,
        days=core.long.DAYS,
        parameter_names=ops.PARAMS,
        observation_names=ops.OBS,
        environment=ENV,
        steps=core.STEPS,
        samples=[],
        files={},
        status="preparing",
    )
    return record


def operands(root, label, ident, record):
    case, target, final, proof = core.physical_data(root, ident)
    sigma, c = core.projection(target["obs"])
    ref = target, final
    p = norm = None
    if label != "physics":
        p, norm, daily, terminal, model = core.hybrid_data(root, label, ident, case, proof, target)
        record["model"] = model
        ref = daily, terminal
    record.update(
        physical=proof,
        params=np.asarray(case.params).tolist(),
        arjv=float(case.site.arjv),
        restart=case.origin["initial"],
        weather=case.origin["weather"],
        case=case.origin["case"],
        sigma=array_sha(sigma),
        cotangent=array_sha(c),
    )
    if ref[0] is None:
        return None
    values = (case.site, case.state, case.params, case.days, p, norm)
    return case, ref, sigma, c, jax.block_until_ready(jax.device_put(values))


def sample(kind, result, case, ref, label, q, original, cotangent):
    # Daily and terminal arrays are only converted to NumPy after the synchronized timer has stopped.
    if kind in ("forward", "delta"):
        arrays, checks = core.audit_daily(label, case, result, ref if kind == "forward" else None)
        return dict(**arrays, q=q), checks
    if kind == "jvp":
        z, jac = map(np.asarray, result)
        verify(z.shape == (4, core.NOBS) and jac.shape == (core.NOBS, 4), "B28 derivative dimensions")
        same = np.broadcast_to(original, z.shape)
        error = float(np.max(abs(z - same)))
        arrays = dict(z=z, jac=jac, q=q)
    elif kind == "vjp":
        value, g = map(np.asarray, result)
        verify(value.shape == () and g.shape == (4,), "B28 scalar and gradient dimensions")
        error = float(abs(value - cotangent @ original))
        arrays = dict(value=value, g=g, q=q)
    else:
        raise ValueError("B28 computation kind")
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("B28 nonfinite " + kind)
    return arrays, dict(primal_abs=error, primal_ok=error <= core.ATOL)


def phase_inputs(kind, q, c, values):
    return (q, c, *values) if kind == "vjp" else (q, *values)


def capture(folder, record, name, arrays):
    verify(
        name not in record["files"] and all(np.isfinite(x).all() for x in arrays.values()), "B28 new finite artifact"
    )
    path = folder / (name + ".npz")
    digest = package.save_npz(path, arrays)
    saved = package.read_npz(path, digest)
    verify(core.compare_fields(arrays, saved) == 0.0, "B28 exact binary roundtrip")
    record["files"][name] = digest


def sequence(kind):
    if kind == "delta":
        for index, (a, h, sign, q) in enumerate(core.direction_table()):
            yield f"side{index:02}", q, dict(axis=a, step=h, sign=sign)
    else:
        for i in range(REPEATS):
            yield "base", np.ones(4, np.float64), dict(repetition=i, hot=i > 0)


def measurements(r, proc, start):
    m = proc.memory_info()
    r.update(
        cpu_s=process_time() - start[0],
        wall_s=perf_counter() - start[1],
        peak_mib=m.peak_wset / 2**20,
        peak_private_mib=m.peak_pagefile / 2**20,
    )


def execute_all(args, record, material, save):
    label, kind = args.label, args.kind
    case, ref, sigma, c, values = material
    original = core.observation(ref[0]["obs"])
    inputs = phase_inputs(kind, np.ones(4, np.float64), c, values)
    compiled, build = ops.compile_checked(core.models(label)[kind], *inputs)
    record.update(status="built", build=build)
    save()
    print(label, kind, build, flush=True)
    # A memory failure is a technical failure. Keep the original folder and receipt.
    free = core.long.long_panel.free_virtual_kib() * 1024
    record["free_before_execution"] = free
    verify(build["temp_bytes"] < free - 384 * 2**20, ("B28 not enough commit headroom", free))
    first = None
    for name, q, fields in sequence(kind):
        current = dict(**fields, name=name, q=q.tolist(), status="attempt")
        started = (process_time(), perf_counter())
        try:
            out, timing = ops.execute(compiled, *phase_inputs(kind, q, c, values))
            current.update(timing)
            result = jax.device_get(out)
            arrays, checks = sample(kind, result, case, ref, label, q, original, c)
            current.update(status="ok", **checks)
            if kind == "delta" or first is None:
                capture(args.output, record, name, arrays)
                if kind != "delta":
                    first = arrays
            else:
                verify(core.compare_fields(arrays, first) == 0.0, "B28 repeated outputs changed")
            del result, out
        except (checkify.JaxRuntimeError, FloatingPointError) as exc:
            current.setdefault("cpu_s", process_time() - started[0])
            current.setdefault("wall_s", perf_counter() - started[1])
            current.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        record["samples"].append(current)
        save()
        print(label, kind, fields, current["status"], current["cpu_s"], record["peak_private_mib"], flush=True)
    record["status"] = (
        "ok" if all(r["status"] == "ok" and r.get("primal_ok", True) for r in record["samples"]) else "failed"
    )
    if kind == "forward":
        capture(args.output, record, "scale", dict(sigma=sigma, cotangent=c))


def read_record(root, label, kind, ident):
    path = location(root, label, kind)
    seal = read_json(path / "complete.json")
    r = read_json(path / "run.json", seal["run"])
    verify(
        seal == dict(run=seal["run"], label=label, kind=kind, status=r["status"])
        and not (path / "failure.json").exists()
        and r["status"] in ("ok", "failed", "strict_unavailable")
        and r["label"] == label
        and r["kind"] == kind
        and r["site"] == core.SITE
        and r["plan"] == sha(core.PLAN) == core.PLAN_SHA
        and r["cpu"] == core.CPU
        and r["runtime"] == ident
        and r["physics"] == core.long.long_panel.PHYSICS
        and r["environment"] == ENV
        and r["source"] == sources()
        and r["parameter_names"] == list(ops.PARAMS)
        and r["days"] == core.long.DAYS
        and r["steps"] == list(core.STEPS)
        and r["years"] == [1963, 2010],
        "B28 receipt identity",
    )
    expected = set()
    if r["status"] == "strict_unavailable":
        verify(
            label != "physics" and r["model"]["status"] == "failed" and r["model"]["reason"] and not r["samples"],
            "B28 strict failure",
        )
    else:
        for row, (name, q, fields) in zip(r["samples"], sequence(kind), strict=True):
            verify(
                all(row[k] == v for k, v in fields.items())
                and row["name"] == name
                and row["q"] == q.tolist()
                and row["status"] in ("ok", "failed")
                and row["cpu_s"] >= 0.0
                and row["wall_s"] > 0.0,
                "B28 sample order, multipliers, time",
            )
            if row["status"] == "ok":
                expected.add(name)
            else:
                verify(row["reason"], "B28 recorded failure")
        all_ok = all(row["status"] == "ok" and row.get("primal_ok", True) for row in r["samples"])
        verify((r["status"] == "ok") == all_ok, "B28 completion status")
        if kind == "forward":
            expected.add("scale")
    verify(set(r["files"]) == expected, "B28 binding of all artifacts to attempts")
    arrays = {name: package.read_npz(path / (name + ".npz"), digest) for name, digest in r["files"].items()}
    return r, arrays, seal["run"]


def run(args):
    start = process_time(), perf_counter()
    path = args.output
    verify(
        path.resolve() == location(args.root, args.label, args.kind).resolve() and not path.exists(), "B28 fresh path"
    )
    proc, ident = runtime(args)
    r = base_record(args, proc, ident)
    path.mkdir(parents=True, exist_ok=False)

    def save():
        measurements(r, proc, start)
        write(path / "run.json", r)

    try:
        material, load = ops.measured(operands, args.root, args.label, ident, r)
        r["load"] = load
        save()
        if material is None:
            r["status"] = "strict_unavailable"
        else:
            execute_all(args, r, material, save)
        verify(
            proc.cpu_affinity() == [core.CPU] and sources() == r["source"] and sha(core.PLAN) == core.PLAN_SHA,
            "B28 sources changed",
        )
        save()
        write(
            path / "complete.json",
            dict(run=sha(path / "run.json"), label=args.label, kind=args.kind, status=r["status"]),
        )
        read_record(args.root, args.label, args.kind, ident)
        print("complete", args.label, args.kind, r["status"], r["cpu_s"], flush=True)
    except Exception as exc:
        failure = dict(reason=repr(exc), finished=len(r["samples"]))
        measurements(failure, proc, start)
        write(path / "failure.json", failure)
        raise


if __name__ == "__main__":
    run(args)
