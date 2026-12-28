"""Synchronized, disposable D10 Adam updates on the same first-window station batches."""

import gc
import json
import traceback
from time import perf_counter, process_time

import numpy as np

from . import forge_pool as spec
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write


def snapshot(values):
    import jax

    return {
        f"{name}_{i}": np.asarray(x)
        for name, tree in values.items()
        for i, x in enumerate(jax.device_get(jax.tree.leaves(tree)))
    }


def compare(left, right):
    verify(left.keys() == right.keys(), "incomparable fields")
    diff = {}
    for name, x in left.items():
        y = right[name]
        verify(x.dtype == y.dtype and x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), name)
        key = name.split("_")[0]
        if x.dtype.kind in "biu":
            delta = float(np.any(x != y))
        else:
            delta = float(np.max(np.abs(x - y), initial=0))
        diff[key] = max(diff.get(key, 0.0), delta)
    return dict(max_abs=diff, pass_1e8=max(diff.values()) <= 1e-8)


def build(fn, args):
    t = perf_counter()
    low = fn.lower(*args)
    lowered = perf_counter()
    exe = low.compile()
    m = exe.memory_analysis()
    return exe, dict(
        lower_s=lowered - t,
        compile_s=perf_counter() - lowered,
        temp=m.temp_size_in_bytes,
        argument=m.argument_size_in_bytes,
        output=m.output_size_in_bytes,
    )


def trial(a, info, data, proc, device, dest, n, r):
    import jax
    import jax.numpy as jnp

    from . import forge_start
    from . import forge_steps as steps
    from . import joint_common as jc
    from .training_timing import memory

    stage = a.stage
    days = spec.STAGES[stage][1]
    sites = sum(spec.groups(stage)[1], [])[:n]
    base = dict(
        arm=a.arm,
        init=spec.INIT,
        stage=stage,
        sites=sites,
        offset=0,
        days=days,
        accumulate=1,
        batch=n,
        dataset=info["dataset"],
        protocol=spec.PROTOCOL,
        source=info["source"],
        rate=spec.STAGES[stage][4],
    )
    r["binding"] = base
    t = perf_counter()
    rows = [steps.item(spec.read(a.root, s, data), stage) for s in sites]
    r["read_s"] = perf_counter() - t
    t = perf_counter()
    inputs = steps.window(rows, stage, 0, days, None)
    r["pack_s"] = perf_counter() - t
    del rows
    (p, opt, norm), r["initial"] = forge_start.exact(a, data, a.initial)
    base["initial_receipt"] = r["initial"]["receipt"]
    acc = jax.tree.map(jnp.zeros_like, p)
    base.update(input_digest=jc.fingerprint(inputs), initial_digest=jc.fingerprint((p, opt, norm)))
    if a.control:
        parent = dest.parents[1] / a.control / dest.name
        oracle, pin = store.sealed(parent)
        verify(oracle["binding"] == base and oracle["runtime"]["backend"] == "cpu", "unmatched control")
    r["parameter_count"] = sum(x.size for x in jax.tree.leaves(p))
    r["bytes"] = sum(x.nbytes for x in jax.tree.leaves(inputs))
    t = perf_counter()
    p, norm, opt, acc, inputs = jax.block_until_ready(jax.device_put((p, norm, opt, acc, inputs)))
    r["transfer_s"] = perf_counter() - t
    r["loaded"] = memory(proc, device)
    f, r["grad_build"] = build(steps.segment(stage, stage != "P"), (p, norm, inputs, acc))
    update, r["adam_build"] = build(steps.apply(stage), (p, opt, acc, 1))
    r["compiled"] = memory(proc, device)
    m = r["compiled"]["device"]
    if a.platform == "gpu":
        needed = m["bytes_in_use"] + r["grad_build"]["temp"] + r["grad_build"]["output"]
        verify(needed < m["bytes_limit"] * 0.93, "compiled estimate exceeds local VRAM budget")

    def step():
        start = perf_counter()
        loss, state, terms, stats, g = steps.checked(f(p, norm, inputs, acc))
        ok, new, moments, gn, dn = jax.block_until_ready(update(p, opt, g, 1))
        verify(bool(ok) and float(gn) > 0 and float(dn) > 0, "invalid Adam step")
        return perf_counter() - start, dict(
            loss=loss,
            terms=terms,
            stats=stats,
            carry=state,
            grad=g,
            weights=new,
            adam=moments,
            norms=(gn, dn),
        )

    r["first_s"], first = step()
    ref = snapshot(first)
    del first
    r["warm_s"], r["repeat_delta"] = [], []
    for _ in range(a.repeat):
        elapsed, out = step()
        r["warm_s"].append(elapsed)
        r["repeat_delta"].append(compare(ref, snapshot(out)))
        del out
    r["hot"] = memory(proc, device)
    r.update(
        median_s=float(np.median(r["warm_s"])),
        loss=ref["loss_0"].tolist(),
        grad_norm=float(ref["norms_0"]),
        step_norm=float(ref["norms_1"]),
        stable=all(z["pass_1e8"] for z in r["repeat_delta"]),
    )
    r["site_days_per_s"] = n * days / r["median_s"]
    r["vectors"] = store.saved(dest / "vectors.npz", ref)
    if a.control:
        other = store.pkg.read_npz(parent / "vectors.npz", oracle["vectors"])
        r["parity"] = dict(control=pin, **compare(other, ref))


def run(a):
    verify(
        a.repeat >= 3 and a.batches == sorted(set(a.batches)) and 1 <= a.batches[0] <= a.batches[-1] <= 64,
        "ordered batches and three hot repetitions required",
    )
    verify(a.name.replace("-", "").isalnum() and (not a.control or a.control.replace("-", "").isalnum()), "run id")
    proc, dev, data, info = runtime.start(a, "forge_bench", "training_timing", "forge_start")
    home = a.root / spec.OUT / "bench" / a.name
    home.mkdir(parents=True, exist_ok=False)
    write(home / "inputs.json", info)
    for n in a.batches:
        dest = home / f"b{n:02}"
        dest.mkdir()
        start = perf_counter(), process_time()
        r = dict(runtime=info.copy())
        try:
            trial(a, info, data, proc, dev, dest, n, r)
            runtime.finish(r["runtime"])
            r.update(**store.elapsed(start))
            pin = store.seal(dest, r)
            print(a.name, n, pin[:12], r["median_s"], r["site_days_per_s"], r.get("parity"), flush=True)
            gc.collect()
        except BaseException as exc:
            r.update(reason=str(exc), error=traceback.format_exc(), **store.elapsed(start))
            write(dest / "failure.json", r)
            print(json.dumps(dict(batch=n, reason=str(exc)), ensure_ascii=True), flush=True)
            raise


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--arm", choices=spec.ARMS, default="m96")
    parser.add_argument("--stage", choices=("P", "J"), required=True)
    parser.add_argument("--batches", type=int, nargs="+", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--control")
    parser.add_argument("--initial", required=True, help="SHA256 of the shared initial receipt")
    parser.add_argument("--repeat", type=int, default=3)
    run(parser.parse_args())
