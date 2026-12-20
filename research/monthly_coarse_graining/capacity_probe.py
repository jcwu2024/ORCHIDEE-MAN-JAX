"""One six-year training case, two memory widths, and four checked CPU workloads.

Run each memory width in a fresh process. Every call uses the original random
initialization and original physical restart. Updated weights and Adam moments
live only until that timed call is checked.
"""

import argparse
import hashlib
import os
import traceback
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

SITE = "021.0-111.0"
ARM = "base"
YEARS = 6
DAYS = YEARS * 365
MEMORIES = (48, 96)
REPEATS = 3
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
ATOL = 1e-8
ENV = dict(
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    PJRT_NPROC="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
PROJECTION = (
    "last no-leap year's mean of the 12 monthly mean GPP values"
    " + 0.1 * mean of the 12 monthly mean autotrophic respiration (Ra) values"
    " + 0.01 * (year-end AGB + BGB); six years of continuous plant/decoder state"
)
PHASES = ("conditional", "joint", "forward", "parameter_reverse")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def network(memory):
    require(memory in MEMORIES, "only the fixed memory-width comparison")
    return dict(seed=17, width=24, memory=memory)


def measure(fn, *args):
    wall, cpu = perf_counter(), process_time()
    value = fn(*args)
    return value, dict(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu)


def peak(proc):
    return proc.memory_info().peak_wset / 2**20


def finite(tree):
    import jax
    import numpy as np

    return all(np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(tree)))


def fingerprint(tree):
    """Hash numeric values, types and shapes without serializing any weights."""
    import jax
    import numpy as np

    leaves, structure = jax.tree.flatten(jax.device_get(tree))
    digest = hashlib.sha256(str(structure).encode())
    for value in leaves:
        a = np.asarray(value)
        digest.update(f"{a.dtype.str}:{a.shape}:".encode())
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


def projection(obs):
    """One fixed observation functional; no target or network-dependent scaling."""
    from .daily_inverse import observe

    final = observe(obs).reshape((-1, 26))[-1]
    return final[:12].mean() + 0.1 * final[12:24].mean() + 0.01 * final[24:26].sum()


def trajectory(p, norm, site, column, params, days, *, remat):
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import signed_rooted

    end, daily = signed_rooted.integrate(site, column, params, days, p, norm, trace=False, remat=remat)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < ATOL),
        "invalid daily plant or live carbon",
    )
    return daily.obs, end


def forecast(p, norm, site, column, params, days):
    obs, end = trajectory(p, norm, site, column, params, days, remat=False)
    return obs, end, projection(obs)


def parameter_value(q, p, norm, site, column, params, days):
    """Full reverse derivative in multiplier coordinates, with fixed network."""
    if q.shape != (4,) or params.shape != (4,):
        raise ValueError("expected four ecological parameter multipliers")
    obs, _ = trajectory(p, norm, site, column, params * q, days, remat=True)
    return projection(obs)


def build_training(objective, rate, p, norm, inputs):
    """Compile the original checked gradient and original clip/Adam separately."""
    import jax

    from . import shared_fit
    from .compact_run import compile_checked, execute

    init, update = shared_fit.optimizer(rate)
    moments = init(p)
    gradient = jax.value_and_grad(objective, has_aux=True)
    exe, gradient_build = compile_checked(gradient, p, norm, *inputs)
    lowered, lower = measure(update.lower, p, moments, p)
    adam, compile_time = measure(lowered.compile)
    build = dict(
        gradient=gradient_build,
        adam=dict(lower=lower, compile=compile_time, temp_bytes=adam.memory_analysis().temp_size_in_bytes),
        rate=rate,
    )

    def call():
        # Adam is functional and receives the original weights and zeroth moments every time.
        (value, g), gradient_time = execute(exe, p, norm, *inputs)
        require(finite((value, g)), "nonfinite loss, diagnostics or network gradient")
        new, adam_time = measure(lambda: jax.block_until_ready(adam(p, moments, g)))
        return (value, g, new), dict(gradient=gradient_time, adam=adam_time)

    return call, build


def build_forward(p, norm, inputs):
    from .compact_run import compile_checked, execute

    exe, build = compile_checked(forecast, p, norm, *inputs)
    return lambda: execute(exe, p, norm, *inputs), build


def build_reverse(p, norm, inputs):
    import jax
    import jax.numpy as jnp

    from .checked_fit import preserve_checks
    from .compact_run import compile_checked, execute

    q = jnp.ones(4, dtype=jnp.float64)
    fn = jax.value_and_grad(preserve_checks(parameter_value), argnums=0)
    exe, build = compile_checked(fn, q, p, norm, *inputs)
    return lambda: execute(exe, q, p, norm, *inputs), build


def training_values(output, *, conditional, n_param):
    import jax
    import numpy as np

    (loss, (parts, stats)), gradient, (updated, moments, gn, dn) = jax.device_get(output)
    require(finite(output), "nonfinite training result or optimizer")
    require(
        sum(x.size for x in jax.tree.leaves(gradient)) == n_param
        and sum(x.size for x in jax.tree.leaves(updated)) == n_param
        and np.asarray(gn).shape == np.asarray(dn).shape == ()
        and float(gn) >= 0
        and float(dn) >= 0,
        "network gradient or update size",
    )
    record = dict(
        loss=float(loss),
        parts=parts.tolist(),
        stats=stats.tolist(),
        gradient_norm=float(gn),
        update_norm=float(dn),
        gradient_parameters=n_param,
    )
    if conditional:
        require(
            parts.shape == (10,)
            and stats.shape == (2,)
            and (parts >= 0).all()
            and (stats >= 0).all()
            and np.array_equal(stats, np.floor(stats))
            and np.isclose(loss, parts.mean(), atol=1e-12, rtol=1e-12),
            "conditional diagnostics",
        )
    else:
        from . import window_fit

        window_fit.valid_example(dict(**record, key=[SITE, ARM], years=YEARS), (SITE, ARM), YEARS)
    return record


def forward_values(output, initial_clock, n_days):
    import jax
    import numpy as np

    obs, end, value = jax.device_get(output)
    require(finite(output), "nonfinite autonomous trajectory")
    require(obs.shape == (n_days, 6) and int(end.clock) == initial_clock + 48 * n_days, "forecast clock or shape")
    return dict(
        value=float(value),
        daily_shape=list(obs.shape),
        clock=int(end.clock),
        flux_sums=obs[:, [0, 1, 4, 5]].sum(axis=0).tolist(),
        final_stocks=obs[-1, 2:4].tolist(),
        zero_gpp_days=int(np.sum(obs[:, 0] == 0)),
        negative_gpp_days=int(np.sum(obs[:, 0] < 0)),
    )


def reverse_values(output, expected_value):
    import jax
    import numpy as np

    value, gradient = jax.device_get(output)
    require(
        finite(output) and np.asarray(value).shape == () and gradient.shape == (4,),
        "nonfinite or malformed reverse result",
    )
    return dict(
        value=float(value),
        multiplier_gradient=gradient.tolist(),
        forward_value=expected_value,
        forward_abs_difference=None if expected_value is None else abs(float(value) - expected_value),
    )


def benchmark(build, summarize, proc, *, compare_forward=False):
    """Compile once, warm up once, measure three identical independent calls."""
    result = dict(status="running", samples=[])
    stage = "build"
    start, work = perf_counter(), process_time()
    try:
        (call, result["build"]), result["build_timing"] = measure(build)
        result["peak_after_build_mib"] = peak(proc)
        reference = None
        for i in range(REPEATS + 1):
            stage = "warmup" if i == 0 else f"repeat_{i}"
            start, work = perf_counter(), process_time()
            (output, detail), timing = measure(call)
            values = summarize(output)
            digest = fingerprint(output)
            entry = dict(timing=timing, detail=detail, peak_mib=peak(proc), values=values, output_sha256=digest)
            if i == 0:
                result["warmup"] = entry
                reference = digest
            else:
                result["samples"].append(entry)
            require(digest == reference, "identical-input result changed across repetitions")
            del output
        import numpy as np

        result["median_wall_s"] = float(np.median([x["timing"]["wall_s"] for x in result["samples"]]))
        result["median_cpu_s"] = float(np.median([x["timing"]["cpu_s"] for x in result["samples"]]))
        if compare_forward:
            stage = "forward_value_comparison"
            start, work = perf_counter(), process_time()
            differences = [
                entry["values"]["forward_abs_difference"] for entry in [result["warmup"], *result["samples"]]
            ]
            require(
                all(d is not None and d <= ATOL for d in differences),
                "reverse and autonomous forward projections differ or forward unavailable",
            )
        result["status"] = "ok"
    except Exception as exc:
        result.update(
            status="failed",
            stage=stage,
            reason=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            failure_timing=dict(wall_s=perf_counter() - start, cpu_s=process_time() - work),
        )
    result["process_peak_mib"] = peak(proc)
    return result


def initial_parameters(args, spec):
    """Load only the old step-zero normalization, verifying 48's initialization."""
    import jax
    import numpy as np

    from . import rooted_boundary, training_replay, window_fit
    from .delivery_capture import sha
    from .fit_water import scripts
    from .rooted_fit import SOURCES as CONDITIONAL_SOURCES

    relative, expected = training_replay.ARCHIVES["conditional"]
    folder = args.root / window_fit.BASE / relative
    raw = (folder / "run.json").read_bytes()
    old = training_replay.read(folder / "run.json")
    require(
        sha(raw) == expected == spec["contract"]["starting"]["report"]
        and training_replay.read(folder / "complete.json") == dict(run=expected, updates=1460)
        and old["network"] == network(48)
        and old["source"] == scripts(CONDITIONAL_SOURCES)
        and old["days"] == DAYS
        and old["kind"] == "rooted_conditional"
        and old["starting"] is None
        and old["roster"] == spec["roster"],
        "old normalization provenance",
    )
    archived, norm, ck = rooted_boundary.load_fit(folder, 0)
    require(
        ck == dict(report=expected, step=0, weights=old["checkpoints"]["0"]["sha"], network=network(48)),
        "original step zero identity",
    )
    p = rooted_boundary.initialize(**network(args.memory))
    for key in ("stem", "temporal", "attention"):
        jax.tree.map(np.testing.assert_array_equal, archived[key], p[key])
    if args.memory == 48:
        jax.tree.map(np.testing.assert_array_equal, archived, p)
    n_param = sum(x.size for x in jax.tree.leaves(p))
    original_count = sum(x.size for x in jax.tree.leaves(archived))
    require(
        original_count == old["parameters"] == 34512
        and n_param == 3 * args.memory**2 + 422 * args.memory + 7344
        and finite((p, norm))
        and all(x.dtype == np.float64 for x in jax.tree.leaves((p, norm))),
        "initial network or precision",
    )
    return (
        p,
        norm,
        dict(
            checkpoint=ck,
            initialized_equal_to_archive=True if args.memory == 48 else None,
            parameters=n_param,
            old_parameters=original_count,
            learning_rate=old["rate"],
            weights_sha256=fingerprint(p),
            encoder_sha256=fingerprint(tuple(p[k] for k in ("stem", "temporal", "attention"))),
            normalizer_sha256=fingerprint(norm),
        ),
    )


def input_case(args, ident):
    """Only the registered six-year base arm is opened as an array."""
    import numpy as np

    from . import training_catalog, window_fit
    from .daily_joint import Target

    spec, _, inputs, original = window_fit.checked_inputs(args.root, "short")
    data = training_catalog.TrainingWindows("core29", inputs, ident, cache_size=1)
    require(
        SITE in data.rows and len(data.rows) == 29 and spec["contract"]["years"][SITE] == YEARS, "fixed training site"
    )
    c = data.case(SITE, YEARS)
    params, sample, obs = data.read(SITE, ARM, YEARS)
    np.testing.assert_array_equal(params, c.params)
    require(
        int(c.state.clock) == 35040
        and len(c.days.end_clock) == DAYS
        and int(c.days.end_clock[-1]) == 35040 + DAYS * 48
        and np.all(c.site.heat.njsc == 2)
        and c.site.initial_roots.shape == (11,)
        and c.site.initial_roots[0] == 0
        and np.all(c.site.initial_roots >= 0)
        and abs(c.site.initial_roots.sum() - 1) < 1e-10,
        "original six-year warm-root domain",
    )
    conditional = (sample, c.site.initial_roots, c.state.fast.humrel, c.days.new_year)
    autonomous = (c.site, c.state, params, c.days)
    target = Target(obs, sample.target, sample.moisture, sample.roots)
    joint = (*autonomous, target)
    kind, case_folder, label_folder, row = data.paths[(SITE, YEARS)]
    provenance = dict(
        site=SITE,
        arm=ARM,
        years=YEARS,
        days=DAYS,
        initial_clock=int(c.state.clock),
        last_clock=int(c.days.end_clock[-1]),
        physical_parameters=params.tolist(),
        case_kind=kind,
        case_folder=str(case_folder),
        label_folder=str(label_folder),
        case=row["case"],
        report=row["report"],
        label=row["arms"][ARM],
        catalog=spec["contract"]["catalog"],
        protocol=spec["contract"]["protocol"],
        training=inputs[2],
        conditional_sha256=fingerprint(conditional),
        joint_sha256=fingerprint(joint),
        autonomous_sha256=fingerprint(autonomous),
    )
    return spec, original["rate"], conditional, joint, autonomous, provenance


def run(args):
    # Apply affinity and the numerical environment before importing JAX modules.
    import psutil

    os.environ.update(ENV)
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    from .memory_inputs import runtime

    wall, cpu = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "run.json"
    plan = Path(__file__).with_name("CAPACITY_PROTOCOL.md")
    from .long_panel import save_json

    record = dict(
        status="running",
        network=network(args.memory),
        site=SITE,
        arm=ARM,
        days=DAYS,
        repeats=REPEATS,
        projection=PROJECTION,
        plan=hashlib.sha256(plan.read_bytes()).hexdigest(),
        phases={},
        environment={k: os.getenv(k) for k in (*ENV, "XLA_FLAGS")},
        peak_note="Windows cumulative process peak working set, MiB",
    )
    save_json(output, record)
    try:
        proc, ident = runtime(args)
        import jax

        from . import checked_fit, rooted_fit, training_probe, window_fit
        from .compact_run import PARAMS
        from .fit_water import identity, scripts

        source_names = tuple(
            dict.fromkeys(window_fit.SOURCES + rooted_fit.SOURCES + ("capacity_probe", "daily_inverse"))
        )
        record.update(identity=identity(args), runtime=ident, source=scripts(source_names), parameter_axes=list(PARAMS))
        require(
            record["identity"]["physics"] == PHYSICS
            and Path(record["identity"]["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
            and proc.cpu_affinity() == [args.cpu]
            and all(os.environ.get(k) == v for k, v in ENV.items())
            and jax.default_backend() == "cpu"
            and jax.config.x64_enabled,
            "checkout or CPU float64 runtime",
        )
        (spec, rate, conditional, joint, auto, record["input"]), record["input_timing"] = measure(
            input_case, args, ident
        )
        (p, norm, record["initial"]), record["initial_timing"] = measure(initial_parameters, args, spec)
        p, norm, conditional, joint, auto = jax.block_until_ready(jax.device_put((p, norm, conditional, joint, auto)))
        n_param = record["initial"]["parameters"]
        start_hash = fingerprint((p, norm, conditional, joint, auto))
        record["inputs_and_weights_sha256"] = start_hash
        save_json(output, record)
        tasks = [
            (
                "conditional",
                partial(
                    build_training, rooted_fit.conditional, record["initial"]["learning_rate"], p, norm, conditional
                ),
                partial(training_values, conditional=True, n_param=n_param),
            ),
            (
                "joint",
                partial(
                    build_training,
                    checked_fit.preserve_checks(partial(training_probe.objective, block=0)),
                    rate,
                    p,
                    norm,
                    joint,
                ),
                partial(training_values, conditional=False, n_param=n_param),
            ),
            (
                "forward",
                partial(build_forward, p, norm, auto),
                partial(forward_values, initial_clock=record["input"]["initial_clock"], n_days=DAYS),
            ),
        ]
        for name, build, summarize in tasks:
            record["phases"][name] = benchmark(build, summarize, proc)
            save_json(output, record)
            print(name, record["phases"][name]["status"], flush=True)
        forward = record["phases"]["forward"]
        expected = forward["warmup"]["values"]["value"] if forward["status"] == "ok" else None
        record["phases"]["parameter_reverse"] = benchmark(
            partial(build_reverse, p, norm, auto),
            partial(reverse_values, expected_value=expected),
            proc,
            compare_forward=True,
        )
        print("parameter_reverse", record["phases"]["parameter_reverse"]["status"], flush=True)
        require(start_hash == fingerprint((p, norm, conditional, joint, auto)), "original weights or inputs changed")
        require(
            record["source"] == scripts(source_names)
            and proc.cpu_affinity() == [args.cpu]
            and record["plan"] == hashlib.sha256(plan.read_bytes()).hexdigest(),
            "source, plan or CPU changed",
        )
        record["status"] = "ok" if all(record["phases"][k]["status"] == "ok" for k in PHASES) else "failed"
    except Exception as exc:
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        record.update(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu, peak_mib=peak(proc))
        save_json(output, record)
        name = "complete.json" if record["status"] == "ok" else "failure.json"
        save_json(args.output / name, dict(run=hashlib.sha256(output.read_bytes()).hexdigest()))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--memory", type=int, choices=MEMORIES, required=True)
    args = parser.parse_args()
    record = run(args)
    print(args.memory, record["status"], record["peak_mib"], flush=True)
    if record["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
