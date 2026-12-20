"""Discardable 6 + 24 year optimizer step with an independent joint AD comparison."""

import argparse
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import checked_fit
from . import training_data as data
from . import training_probe as core
from . import training_review as review
from . import training_timing as bench
from .compact_run import compile_checked, execute, measured
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .training_replay import compare_tree

SOURCES = bench.SOURCES + ("training_replay", "training_review", "training_mixed")
NOTE = Path(__file__).with_name("SCALE2_MIXED.md")


def pair_loss(p, norm, short, long):
    losses = [core.objective(p, norm, *item, block=0)[0] for item in (short, long)]
    return (losses[0] + losses[1]) / 2


def apply_pair(initial, moments, update, kernels, items):
    """The optimizer sees both gradients only after both checked executions succeeded."""
    outputs = tuple(execute(fn, *initial, *item)[0] for fn, item in zip(kernels, items, strict=True))
    verify(len(outputs) == 2, "pair length")
    return update(initial[0], moments, outputs)


def row_view(arrays, i):
    return {
        k: a[i : i + 1]
        for k, a in arrays.items()
        if k in ("loss", "parts", "stats", "gradient", "obs") or k.startswith("terminal_")
    }


def controls(args, year, info):
    name = "legacy6b2" if year == 6 else "serial24b2"
    orig, digest = review.sealed(args.root / "timings" / name)
    binding = dict(
        years=year, batch=2, inputs=info, plan=sha(data.PLAN.read_bytes()), physical=review.PHYSICS, rate=core.RATE
    )
    key = f"y{year}-b2"
    _, tag, _ = review.reference(
        key, {name: (orig, digest)}, scripts(bench.SOURCES), args.scratch / "vectors", binding, True
    )
    review.comparison(orig, name, tag)
    with np.load(args.scratch / "vectors" / key / "vectors.npz", allow_pickle=False) as f:
        return dict(f), dict(run=digest, control=tag)


def independent(initial, moments, batch, actual):
    import jax

    p = initial[0]
    pair = jax.value_and_grad(checked_fit.preserve_checks(pair_loss))
    fn, build = compile_checked(pair, *initial, *batch)
    (loss, g), cost = execute(fn, *initial, *batch)
    _, step = core.shared_fit.optimizer(core.RATE)
    new, adam, _, _ = jax.block_until_ready(step(p, moments, g))
    (ls, _, _), _, avg, candidate, observed = actual
    checks = dict(
        loss=compare_tree(loss, ls.mean()),
        gradient=compare_tree(g, avg),
        weights=compare_tree(new, candidate),
        adam=compare_tree(adam, observed),
    )
    verify(all(v["pass_all"] and v["max_abs"] <= core.ATOL for v in checks.values()), "mixed derivative")
    verify([t["count"] for t in checks.values()] == [1, core.N_PARAM, core.N_PARAM, 69025], "incomplete optimizer")
    return dict(build=build, execute=cost, checks=checks)


def trial(args, result, save):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    verify(
        result["physics"] == review.PHYSICS
        and result["backend"] == "cpu"
        and jax.config.jax_enable_x64
        and Path(result["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(),
        "physical tree or runtime",
    )
    steps, forecasts, items, refs = {}, {}, {}, {}
    initial = None
    save("prepare")
    for year in [6, 24]:
        (state, x, info), read = measured(data.load, args.scratch / f"y{year}", year, 2)
        ref, receipt = controls(args, year, info)
        refs[year] = ref
        if initial is None:
            initial = state
        else:
            verify(compare_tree(initial, state)["max_abs"] == 0, "initial weights changed")
        items[year], transfer = measured(core.batch_layout, x, False)
        del x
        methods = {}
        for gradient, kernels in [(False, forecasts), (True, steps)]:
            function = core.kernel(gradient=gradient, legacy=False, block=0, vector=False)
            sample = items[year][0] if gradient else items[year][0][:4]
            kernels[year], methods["step" if gradient else "forecast"] = compile_checked(function, *initial, *sample)
        result[str(year)] = dict(inputs=info, control=receipt, read=read, transfer=transfer, build=methods)
    init, step = core.optimizer()
    moments = jax.block_until_ready(init(initial[0]))

    def evaluate(lengths):
        batch = tuple(items[y][i] for i, y in enumerate(lengths))
        fn = tuple(steps[y] for y in lengths)
        series = tuple(execute(forecasts[y], *initial, *item[:4])[0] for y, item in zip(lengths, batch, strict=True))

        def once():
            return apply_pair(initial, moments, step, fn, batch)

        actual, first = measured(once)
        warm = []
        for _ in range(args.repeat):
            actual, cost = measured(once)
            warm.append(cost)
        out = dict(first=first, warm=warm, stats=bench.describe(warm, sum(lengths) / 2, 2))
        if lengths == (6, 6):
            out["control"] = core.compare(refs[6], core.snapshot(actual, series))
            verify(out["control"]["passed"], "zero change")
            return out
        out["rows"] = []
        diagnostics, grads, *reduced = actual
        for i, year in enumerate(lengths):
            one = (tuple(a[i : i + 1] for a in diagnostics), (grads[i],), *reduced)
            snap = core.snapshot(one, (series[i],))
            test = core.compare(row_view(refs[year], i), row_view(snap, 0))
            verify(test["passed"], "individual gradient")
            out["rows"].append(test)
        out["independent"] = independent(initial, moments, batch, actual)
        out["rejected"] = {}
        for i, reason in enumerate(["USDA2", "non-consecutive source clock"]):
            broken = list(batch)
            (broken[i],) = core.corrupt((batch[i],), False, late=bool(i))
            try:
                apply_pair(initial, moments, step, fn, broken)
            except JaxRuntimeError as err:
                verify(reason in str(err), "wrong rejection")
                out["rejected"][reason] = str(err)
            else:
                raise ValueError("invalid pair admitted")
        return out

    save("zero")
    result["zero"] = evaluate((6, 6))
    save("mixed")
    result["mixed"] = evaluate((6, 24))
    verify(result["source"] == scripts(SOURCES) and result["extension"] == sha(NOTE.read_bytes()), "source changed")


def run(args):
    start, cpu = perf_counter(), process_time()
    process = psutil.Process()
    args.cpu = 10
    process.cpu_affinity([args.cpu])
    verify(
        process.cpu_affinity() == [args.cpu] and args.repeat >= 3 and "tmp" in args.scratch.resolve().parts,
        "trial settings",
    )
    result = dict(
        **identity(args),
        purpose=data.PURPOSE,
        source=scripts(SOURCES),
        plan=sha(data.PLAN.read_bytes()),
        extension=sha(NOTE.read_bytes()),
        repeat=args.repeat,
    )
    out = args.root / "mixed"
    out.mkdir(exist_ok=False)

    def save(status):
        result.update(
            status=status,
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=bench.memory(process)["peak_mib"],
        )
        write(out / "run.json", result)
        print(status, result["cpu_s"], result["wall_s"], flush=True)

    try:
        trial(args, result, save)
    except Exception:
        result["failure"] = traceback.format_exc()
        save("failed")
        raise
    save("passed")
    write(out / "complete.json", dict(run=sha((out / "run.json").read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--scratch", type=Path, required=True)
    cli.add_argument("--repeat", type=int, default=3)
    run(cli.parse_args())
