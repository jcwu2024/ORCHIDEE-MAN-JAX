"""Matched single-station cost and original-control checks for three architectures."""

import argparse
import hashlib
import json
import os
import traceback
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

from . import capacity_probe as capacity

VARIANTS = ("control", "attention", "timescale")
PARAMETERS = {"control": 34512, "attention": 34680, "timescale": 34512}
PLAN = Path(__file__).with_name("ARCHITECTURE_PROTOCOL.md")
CAPACITY_REFERENCE = Path("outputs/research/monthly_coarse_graining/capacity_8d512934/probe/m48")
PHASES = capacity.PHASES
ATOL = capacity.ATOL
require = capacity.require


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entries(phase):
    require(phase["status"] == "ok" and len(phase["samples"]) == capacity.REPEATS, "incomplete benchmark")
    result = [phase["warmup"], *phase["samples"]]
    hashes = [entry["output_sha256"] for entry in result]
    require(
        all(isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in hashes)
        and len(set(hashes)) == 1,
        "invalid or changing whole-output fingerprint",
    )
    return result


def reference_sources():
    from . import rooted_fit, window_fit

    return tuple(dict.fromkeys(window_fit.SOURCES + rooted_fit.SOURCES + ("capacity_probe", "daily_inverse")))


def load_reference(root):
    """Read and bind the successful, sealed 48-memory cost comparison."""
    from .fit_water import scripts

    folder = root / CAPACITY_REFERENCE
    raw = (folder / "run.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    record = json.loads(raw)
    require(
        json.loads((folder / "complete.json").read_bytes()) == {"run": sha}
        and not (folder / "failure.json").exists()
        and record["status"] == "ok"
        and record["network"] == capacity.network(48)
        and record["initial"]["parameters"] == PARAMETERS["control"]
        and record["initial"]["initialized_equal_to_archive"] is True
        and record["identity"]["physics"] == capacity.PHYSICS
        and record["identity"]["precision"] == "float64"
        and record["identity"]["backend"] == "cpu"
        and record["site"] == capacity.SITE
        and record["arm"] == capacity.ARM
        and record["days"] == capacity.DAYS
        and record["repeats"] == capacity.REPEATS
        and record["projection"] == capacity.PROJECTION
        and record["source"] == scripts(reference_sources())
        and record["plan"] == digest(PLAN.with_name("CAPACITY_PROTOCOL.md"))
        and set(record["phases"]) == set(PHASES),
        "unmatched capacity control receipt",
    )
    for name in PHASES:
        entries(record["phases"][name])
    return record, sha


def initial_parameters(args, spec):
    import jax
    import numpy as np

    from . import architecture_network

    old, norm, info = capacity.initial_parameters(SimpleNamespace(root=args.root, memory=48), spec)
    p = architecture_network.initialize(args.variant, **capacity.network(48))
    n = sum(x.size for x in jax.tree.leaves(p))
    require(
        n == PARAMETERS[args.variant]
        and capacity.finite((p, norm))
        and all(x.dtype == np.float64 for x in jax.tree.leaves((p, norm))),
        "architecture parameter count or precision",
    )
    if args.variant == "control":
        jax.tree.map(np.testing.assert_array_equal, old, p)
        require(capacity.fingerprint(p) == info["weights_sha256"], "control initialization changed")
    info = dict(
        checkpoint=info["checkpoint"],
        initialized_equal_to_archive=True if args.variant == "control" else None,
        original_parameters=info["parameters"],
        original_weights_sha256=info["weights_sha256"],
        normalizer_sha256=info["normalizer_sha256"],
        weights_sha256=capacity.fingerprint(p),
        parameters=n,
        learning_rate=info["learning_rate"],
    )
    return p, norm, info


def trajectory(p, norm, site, column, params, days, *, integrate, variant, remat):
    import jax.numpy as jnp
    from jax.experimental import checkify

    end, d = integrate(site, column, params, days, p, norm, variant=variant, signed=True, trace=False, remat=remat)
    checkify.check(
        jnp.all(d.carbon.valid) & jnp.all(jnp.abs(d.carbon.balance) < ATOL),
        "invalid daily plant or live carbon",
    )
    return d.obs, end


def forecast(p, norm, site, column, params, days, *, integrate, variant):
    obs, end = trajectory(p, norm, site, column, params, days, integrate=integrate, variant=variant, remat=False)
    return obs, end, capacity.projection(obs)


def parameter_value(q, p, norm, site, column, params, days, *, integrate, variant):
    require(q.shape == params.shape == (4,), "expected four ecological parameter multipliers")
    obs, _ = trajectory(p, norm, site, column, params * q, days, integrate=integrate, variant=variant, remat=True)
    return capacity.projection(obs)


def build_forward(p, norm, inputs, *, integrate, variant):
    from .compact_run import compile_checked, execute

    fn = partial(forecast, integrate=integrate, variant=variant)
    exe, build = compile_checked(fn, p, norm, *inputs)
    return lambda: execute(exe, p, norm, *inputs), build


def build_reverse(p, norm, inputs, *, integrate, variant):
    import jax
    import jax.numpy as jnp

    from .checked_fit import preserve_checks
    from .compact_run import compile_checked, execute

    q = jnp.ones(4, dtype=jnp.float64)
    fn = jax.value_and_grad(preserve_checks(partial(parameter_value, integrate=integrate, variant=variant)), argnums=0)
    exe, build = compile_checked(fn, q, p, norm, *inputs)
    return lambda: execute(exe, q, p, norm, *inputs), build


def compare_discrete(reference, actual, name):
    """Explicit counters and gate signs, including those stored as floats."""
    import numpy as np

    from .training_replay import compare_arrays

    if name in ("conditional", "joint"):
        ix = [0, 1] if name == "conditional" else [4, 5, 6, 8]
        return {
            "diagnostic_counts": compare_arrays(
                np.asarray(reference[0][1][1])[ix], np.asarray(actual[0][1][1])[ix], exact=True
            )
        }
    if name == "forward":
        a, b = (np.asarray(x[0])[:, [0, 1, 4, 5]] for x in (reference, actual))
        left, right = reference[1], actual[1]
        return {
            "flux_signs": compare_arrays(np.sign(a), np.sign(b), exact=True),
            "terminal_root_support": compare_arrays(
                np.asarray(left.roots) > 0, np.asarray(right.roots) > 0, exact=True
            ),
            "terminal_supply_gate": compare_arrays(
                np.asarray(left.humrel) > 1e-8, np.asarray(right.humrel) > 1e-8, exact=True
            ),
        }
    return {}


def compare_values(reference, actual, name):
    """Compare compact archived numeric summaries, also when full trees need replay."""
    import numpy as np

    from .training_replay import compare_arrays, summarize

    require(set(reference) == set(actual), "changed numerical summary fields")
    fields = {}
    for key, value in reference.items():
        other = actual[key]
        if value is None or other is None:
            require(value is None and other is None, "changed missing summary value")
        else:
            fields[key] = compare_arrays(value, other)
    if name in ("conditional", "joint"):
        ix = [0, 1] if name == "conditional" else [4, 5, 6, 8]
        fields["exact_counts"] = compare_arrays(
            np.asarray(reference["stats"])[ix], np.asarray(actual["stats"])[ix], exact=True
        )
    return dict(fields=fields, **summarize(list(fields.values())))


def control_check(name, old_phase, new_phase, capture, build_legacy, summarize, proc):
    """Use the archived whole-output hash first, then an untimed exact-source replay."""
    import jax
    import numpy as np

    from .training_replay import compare_tree
    from .training_replay import summarize as combine

    check = dict(status="running")
    try:
        old, new = entries(old_phase), entries(new_phase)
        require(capture is not None and capacity.finite(capture), "missing control output for comparison")
        check["archive_hashes"] = [e["output_sha256"] for e in old]
        check["control_hashes"] = [e["output_sha256"] for e in new]
        check["archive_hash_match"] = check["archive_hashes"] == check["control_hashes"]
        require(capacity.fingerprint(capture) == check["control_hashes"][0], "captured result changed")
        leaves = jax.tree.leaves(capture)
        check.update(leaves=len(leaves), elements=sum(np.asarray(x).size for x in leaves))
        values = [compare_values(a["values"], b["values"], name) for a, b in zip(old, new, strict=True)]
        check["archived_values"] = combine(values)
        if not check["archive_hash_match"]:
            (call, check["legacy_build"]), check["legacy_build_timing"] = capacity.measure(build_legacy)
            (reference, check["legacy_detail"]), check["legacy_call_timing"] = capacity.measure(call)
            ref_values = summarize(reference)
            reference = jax.device_get(reference)
            require(capacity.finite(reference), "nonfinite original rerun")
            check["legacy_output_sha256"] = capacity.fingerprint(reference)
            check["legacy_archive_hash_match"] = check["legacy_output_sha256"] == check["archive_hashes"][0]
            check["legacy_archived_values"] = compare_values(old[0]["values"], ref_values, name)
            check["tree"] = compare_tree(reference, capture)
            discrete = compare_discrete(reference, capture, name)
            check["discrete"] = dict(fields=discrete, **combine(list(discrete.values())))
            require(
                check["tree"]["pass_all"]
                and check["discrete"]["pass_all"]
                and check["legacy_archived_values"]["pass_all"],
                "original replay or discrete parity",
            )
        require(check["archived_values"]["pass_all"], "capacity archived summary parity")
        check["status"] = "ok"
    except Exception as exc:
        check.update(status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    check["process_peak_mib"] = capacity.peak(proc)
    return check


def captured_summary(summarize, captures, name):
    """Retain only the checked warm-up in memory, outside the timed call."""
    import jax

    def wrapped(output):
        record = summarize(output)
        if name not in captures:
            captures[name] = jax.device_get(output)
        return record

    return wrapped


def workloads(variant, p, norm, conditional, joint, auto, initial, rate, n_param, *, original):
    from . import architecture_model, checked_fit, rooted_fit, training_probe

    summary = {
        "conditional": partial(capacity.training_values, conditional=True, n_param=n_param),
        "joint": partial(capacity.training_values, conditional=False, n_param=n_param),
        "forward": partial(capacity.forward_values, initial_clock=initial, n_days=capacity.DAYS),
    }
    if original:
        conditional_objective = rooted_fit.conditional
        joint_objective = checked_fit.preserve_checks(partial(training_probe.objective, block=0))
        forward_builder = partial(capacity.build_forward, p, norm, auto)
        reverse_builder = partial(capacity.build_reverse, p, norm, auto)
    else:
        conditional_objective = partial(architecture_model.conditional, variant=variant)
        joint_objective = checked_fit.preserve_checks(partial(architecture_model.objective, variant=variant))
        forward_builder = partial(build_forward, p, norm, auto, integrate=architecture_model.integrate, variant=variant)
        reverse_builder = partial(build_reverse, p, norm, auto, integrate=architecture_model.integrate, variant=variant)
    build = {
        "conditional": partial(capacity.build_training, conditional_objective, 0.002, p, norm, conditional),
        "joint": partial(capacity.build_training, joint_objective, rate, p, norm, joint),
        "forward": forward_builder,
        "parameter_reverse": reverse_builder,
    }
    return build, summary


def run(args):
    import psutil

    os.environ.update(capacity.ENV)
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    wall, cpu = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "run.json"

    from .long_panel import save_json

    record = dict(
        status="running",
        variant=args.variant,
        network=capacity.network(48),
        site=capacity.SITE,
        arm=capacity.ARM,
        days=capacity.DAYS,
        repeats=capacity.REPEATS,
        projection=capacity.PROJECTION,
        parameter_multipliers=[1.0] * 4,
        phases={},
        environment={k: os.getenv(k) for k in (*capacity.ENV, "XLA_FLAGS")},
        peak_note="Windows cumulative process peak working set, MiB",
    )
    save_json(output, record)
    try:
        from .memory_inputs import runtime

        proc, ident = runtime(args)
        import jax

        from .compact_run import PARAMS
        from .fit_water import identity, scripts

        names = (*reference_sources(), "architecture_probe", "architecture_model", "architecture_network")
        record.update(
            identity=identity(args),
            runtime=ident,
            plan=digest(PLAN),
            source=scripts(names),
            parameter_axes=list(PARAMS),
        )
        require(
            record["identity"]["physics"] == capacity.PHYSICS
            and Path(record["identity"]["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
            and proc.cpu_affinity() == [args.cpu]
            and jax.default_backend() == "cpu"
            and jax.config.x64_enabled
            and all(os.environ.get(k) == v for k, v in capacity.ENV.items()),
            "checkout or CPU float64 runtime",
        )
        (spec, rate, conditional, joint, auto, record["input"]), record["input_timing"] = capacity.measure(
            capacity.input_case, args, ident
        )
        (p, norm, record["initial"]), record["initial_timing"] = capacity.measure(initial_parameters, args, spec)
        p, norm, conditional, joint, auto = jax.block_until_ready(jax.device_put((p, norm, conditional, joint, auto)))
        start_hash = capacity.fingerprint((p, norm, conditional, joint, auto))
        record["inputs_and_weights_sha256"] = start_hash
        reference = None
        if args.variant == "control":
            reference, record["capacity_reference"] = load_reference(args.root)
            require(
                reference["input"] == record["input"]
                and reference["initial"]["checkpoint"] == record["initial"]["checkpoint"]
                and reference["initial"]["weights_sha256"] == record["initial"]["weights_sha256"]
                and reference["initial"]["normalizer_sha256"] == record["initial"]["normalizer_sha256"]
                and reference["inputs_and_weights_sha256"] == start_hash,
                "control inputs or initial weights/normalizer differ from capacity reference",
            )
        require(record["initial"]["learning_rate"] == 0.002, "original conditional rate")
        workload_args = (
            args.variant,
            p,
            norm,
            conditional,
            joint,
            auto,
            record["input"]["initial_clock"],
            rate,
            record["initial"]["parameters"],
        )
        builds, summaries = workloads(*workload_args, original=False)
        captures = {}
        controls = {}
        for name in PHASES:
            if name == "parameter_reverse":
                forward = record["phases"]["forward"]
                expected = forward["warmup"]["values"]["value"] if forward["status"] == "ok" else None
                summaries[name] = partial(capacity.reverse_values, expected_value=expected)
            summarize = summaries[name]
            if reference is not None:
                summarize = captured_summary(summarize, captures, name)
            record["phases"][name] = capacity.benchmark(
                builds[name], summarize, proc, compare_forward=name == "parameter_reverse"
            )
            save_json(output, record)
            print(args.variant, name, record["phases"][name]["status"], flush=True)
        record["measurement"] = dict(
            wall_s=perf_counter() - wall, cpu_s=process_time() - cpu, peak_mib=capacity.peak(proc)
        )
        save_json(output, record)
        if reference is not None:
            legacy, legacy_summaries = workloads(*workload_args, original=True)
            legacy_summaries["parameter_reverse"] = partial(
                capacity.reverse_values, expected_value=reference["phases"]["forward"]["warmup"]["values"]["value"]
            )
            # Archive replay, if needed, takes place after all timed measurements.
            for name in PHASES:
                controls[name] = control_check(
                    name,
                    reference["phases"][name],
                    record["phases"][name],
                    captures.pop(name, None),
                    legacy[name],
                    legacy_summaries[name],
                    proc,
                )
                record["control"] = controls
                save_json(output, record)
                print(args.variant, name, "control", controls[name]["status"], flush=True)
            require(load_reference(args.root)[1] == record["capacity_reference"], "capacity reference changed")
        require(
            start_hash == capacity.fingerprint((p, norm, conditional, joint, auto)),
            "original weights or inputs changed",
        )
        require(
            record["source"] == scripts(names) and record["plan"] == digest(PLAN) and proc.cpu_affinity() == [args.cpu],
            "source, plan or CPU changed",
        )
        record["status"] = (
            "ok"
            if (
                all(record["phases"][k]["status"] == "ok" for k in PHASES)
                and all(c["status"] == "ok" for c in controls.values())
            )
            else "failed"
        )
    except Exception as exc:
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        record.update(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu, peak_mib=capacity.peak(proc))
        save_json(output, record)
        marker = "complete.json" if record["status"] == "ok" else "failure.json"
        save_json(args.output / marker, dict(run=digest(output)))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    result = run(args)
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
