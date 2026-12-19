"""Read-only training-label replay and CPU benchmark for root_replay.day."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

ATOL = 1e-10
LABELS = ("shumdiag", "roots", "humrel", "next_humrel", "growth", "us", "clock")
LONG_ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus", "mixed_lo", "mixed_hi")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def subset(path, digest, keys):
    if sha(path) != digest:
        raise ValueError(f"changed input: {path}")
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in keys}


def read_case(case, label_dir, arm):
    start_path = case / "case.json"
    record_path = label_dir / "run.json"
    meta = json.loads(start_path.read_text())
    label = json.loads(record_path.read_text())
    if label["origin"]["case"] != sha(start_path) or label["origin"]["initial"] != meta["initial"]:
        raise ValueError("label origin and initial package differ")
    initial = subset(case / "initial.npz", meta["initial"], ("site.initial_roots", "site.heat.njsc", "site.heat.veget_max"))
    np.testing.assert_array_equal(initial["site.heat.njsc"], [2])
    np.testing.assert_array_equal(initial["site.heat.veget_max"], [[0.0, 1.0]])
    roots = initial["site.initial_roots"]
    if roots.shape != (11,) or roots[0] != 0 or np.min(roots) < 0 or not np.isclose(roots.sum(), 1):
        raise ValueError("source initial root profile")
    digest = label["arms"][arm]["sha"]
    values = subset(label_dir / (arm + ".npz"), digest, LABELS)
    n = label["days"]
    for k, z in values.items():
        if not np.isfinite(z).all() or z.shape[0] != n:
            raise ValueError(f"non-finite or inconsistent label field {k}")
    if values["shumdiag"].shape != (n, 48, 11) or not np.logical_and(values["shumdiag"] >= 0, values["shumdiag"] <= 1).all():
        raise ValueError("source shumdiag range or shape")
    start = label["origin"]["bundle"]["start"]
    np.testing.assert_array_equal(values["clock"], start["initial_clock"] + 48 * np.arange(1, n + 1))
    # The label humrel is DIFFUCO's inlet. HYDROL's output reaches the next
    # half-hour inlet and is explicitly present in next_humrel at day's end.
    np.testing.assert_array_equal(values["humrel"][1:, 0], values["next_humrel"][:-1])
    values["post_humrel"] = np.concatenate((values["humrel"][:, 1:], values["next_humrel"][:, None]), axis=1)
    provenance = dict(case=sha(start_path), initial=meta["initial"], label_manifest=sha(record_path),
                      arm_sha=digest, start=start, parameter_readback=label["arms"][arm]["parameters"],
                      label_source=label["script"], physics=label["origin"]["bundle"]["physics"], days=n)
    return roots, values, provenance


def replay(initial_roots, profiles, annual_reset):
    import jax
    import jax.numpy as jnp

    from .root_replay import day

    def step(old, inputs):
        profile, reset = inputs
        entering = jnp.where(reset, initial_roots, old)
        new, humrel, growth = day(entering, profile)
        return new, (new, humrel, growth)

    return jax.lax.scan(step, initial_roots, (profiles, annual_reset))[1]


def conditional(entering, profiles):
    import jax

    from .root_replay import day

    return jax.vmap(day)(entering, profiles)


def location(index, clock, half_hour):
    index = tuple(int(i) for i in index)
    loc = dict(day=index[0] + 1, subindex=index[1:])
    if half_hour:
        loc.update(half_hour=index[1] + 1, clock=int(clock[index[0]] - 47 + index[1]))
    else:
        loc["clock"] = int(clock[index[0]])
    return loc


def difference(source, actual, clock, half_hour):
    a, b = np.asarray(source), np.asarray(actual)
    if a.shape != b.shape or not np.isfinite(b).all():
        raise ValueError("invalid replay result")
    err = np.abs(a - b)
    worst = np.unravel_index(np.argmax(err), err.shape)
    mask = err > ATOL
    first = None
    if mask.any():
        index = np.unravel_index(np.argmax(mask), mask.shape)
        first = {**location(index, clock, half_hour), "source": float(a[index]), "replay": float(b[index])}
    return dict(max_abs=float(err[worst]), rms=float(np.sqrt(np.mean(err ** 2))),
                exact_elements=int((err == 0).sum()), count=err.size, over_atol=int(mask.sum()), first=first,
                worst={**location(worst, clock, half_hour), "source": float(a[worst]), "replay": float(b[worst])})


def gate(source, actual, clock, half_hour):
    mask = source != actual
    first = None
    if mask.any():
        index = np.unravel_index(np.argmax(mask), mask.shape)
        first = {**location(index, clock, half_hour), "source": bool(source[index]), "replay": bool(actual[index])}
    return dict(changes=int(mask.sum()), elements=mask.size, first=first)


def evaluate(values, result, entering):
    from .root_replay import PCENT

    roots, humrel, growth = map(np.asarray, result)
    stress = np.clip(values["shumdiag"][:, -1] / PCENT, 0.0, 1.0)
    stress[:, 0] = 0
    us = roots * stress
    actual = dict(roots=roots, humrel=humrel, growth=growth, us=us)
    source = dict(roots=values["roots"], humrel=values["post_humrel"], growth=values["growth"], us=values["us"])
    clock = values["clock"]
    metric = {k: difference(source[k], v, clock, k in ("humrel", "growth")) for k, v in actual.items()}
    gates = {
        "root_support": gate(source["roots"] != 0, roots != 0, clock, False),
        "uptake_support": gate(source["us"] > 0, us > 0, clock, False),
        "humrel_zero": gate(source["humrel"] == 0, humrel == 0, clock, True),
        "humrel_available": gate(source["humrel"] > 1e-8, humrel > 1e-8, clock, True),
        "growth_zero": gate(source["growth"] == 0, growth == 0, clock, True),
    }
    # An all-zero observed day cannot recover hidden root updates. The
    # conditional comparison keeps this diagnostic tied to the true inlet.
    all_zero = np.all(values["shumdiag"] == 0.0, axis=(1, 2))
    changed = np.any(values["roots"] != entering, axis=1) & all_zero
    fully_masked = dict(days=int(all_zero.sum()), source_root_changes=int(changed.sum()),
                        source_root_change_over_atol=int((all_zero & (np.abs(values["roots"] - entering).max(1) > ATOL)).sum()))
    return dict(metrics=metric, gates=gates, fully_zero_days=fully_masked)


def hidden_profile_diagnostic(values):
    zero = np.all(values["shumdiag"] == 0.0, axis=2)
    positive_growth = zero & (values["growth"] > 0.0)
    positive_humrel = zero & (values["post_humrel"] > 0.0)
    first = None
    if positive_growth.any():
        index = np.unravel_index(np.argmax(positive_growth), zero.shape)
        first = {**location(index, values["clock"], True), "growth": float(values["growth"][index]),
                 "humrel": float(values["post_humrel"][index])}
    return dict(all_zero_rows=int(zero.sum()), zero_with_positive_growth=int(positive_growth.sum()),
                zero_with_positive_humrel=int(positive_humrel.sum()),
                max_hidden_growth=float(np.max(np.where(zero, values["growth"], 0.0))), first_hidden_growth=first)


def compiled(fn, *args):
    import jax

    t = perf_counter()
    exe = jax.jit(fn).lower(*args).compile()
    return exe, perf_counter() - t


def timed(executable, data, repeats=5):
    import jax

    result = []
    jax.block_until_ready(executable(*data))
    for _ in range(repeats):
        start, cpu = perf_counter(), process_time()
        jax.block_until_ready(executable(*data))
        result.append(dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu))
    return dict(samples=result, wall_median=statistics.median(x["wall_s"] for x in result),
                cpu_median=statistics.median(x["cpu_s"] for x in result))


def day_benchmark(roots, profiles):
    import jax

    from .root_replay import day

    args = jax.device_put((roots, profiles[0]))
    executable, compile_s = compiled(day, *args)
    jax.block_until_ready(executable(*args))
    samples = []
    for _ in range(5):
        start, cpu = perf_counter(), process_time()
        for _ in range(1000):
            jax.block_until_ready(executable(*args))
        samples.append(dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu))
    return dict(compile_s=compile_s, calls_per_repeat=1000, samples=samples,
                wall_us_per_day=statistics.median(v["wall_s"] for v in samples) * 1000,
                cpu_us_per_day=statistics.median(v["cpu_s"] for v in samples) * 1000)


def run(args):
    import jax
    import psutil

    import jax_orchidee

    proc = psutil.Process()
    if proc.cpu_affinity() != [20]:
        raise ValueError("expected CPU 20 affinity before JAX import")
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise ValueError("expected x64 CPU runtime")
    selection = args.base / "panel" / "selection.json"
    training = json.loads(selection.read_text())["groups"]["train"][:3]
    cases = [(code, args.base / "cases" / code, args.base / "daily" / "long" / code, LONG_ARMS) for code in ("109", "359")]
    cases.extend((code, args.base / "panel" / "cases" / code, args.base / "panel" / "labels" / code, ("base",)) for code in training)
    args.output.mkdir(exist_ok=False, parents=True)
    source = Path(__file__).resolve().parent
    result = dict(
        python=sys.executable, module=jax_orchidee.__file__, git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
        source={p.name: sha(p) for p in (source / "root_replay.py", source / "root_replay_check.py", Path(jax_orchidee.__file__).parent / "sechiba" / "hydrol.py")},
        jax=jax.__version__, numpy=np.__version__, affinity=proc.cpu_affinity(), atol=ATOL, selection_sha=sha(selection),
        panel_training_only=training, command=sys.argv, environment={k: os.getenv(k) for k in ("JAX_ENABLE_X64", "PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        cases={},
    )
    continuous_exe = conditional_exe = None
    for code, case, labels, arms in cases:
        result["cases"][code] = {}
        for arm in arms:
            roots, values, provenance = read_case(case, labels, arm)
            profile = values["shumdiag"]
            reset = np.arange(len(profile)) % 365 == 0
            entering = np.concatenate((roots[None], values["roots"][:-1]), axis=0)
            entering[reset] = roots
            args1 = jax.device_put((roots, profile, reset))
            args2 = jax.device_put((entering, profile))
            if continuous_exe is None:
                continuous_exe, continuous_compile = compiled(replay, *args1)
                conditional_exe, conditional_compile = compiled(conditional, *args2)
                result["compile_s"] = dict(continuous=continuous_compile, conditional=conditional_compile)
            output = jax.device_get(continuous_exe(*args1))
            anchored = jax.device_get(conditional_exe(*args2))
            report = dict(provenance=provenance, hidden_profile=hidden_profile_diagnostic(values),
                          continuous=evaluate(values, output, entering), conditional=evaluate(values, anchored, entering))
            result["cases"][code][arm] = report
            if code == "359" and arm == "base":
                result["benchmark"] = dict(continuous_2190_days=timed(continuous_exe, args1),
                                           jit_one_day=day_benchmark(roots, profile))
            print(code, arm, "hidden", report["hidden_profile"], "continuous maxima",
                  {k: v["max_abs"] for k, v in report["continuous"]["metrics"].items()}, "gates",
                  {k: v["changes"] for k, v in report["continuous"]["gates"].items()}, flush=True)
            result["peak_mib"] = proc.memory_info().peak_wset / 2**20
            (args.output / "run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    # Establish affinity before importing JAX or its physical helpers.
    import psutil

    psutil.Process().cpu_affinity([20])
    run(options)
