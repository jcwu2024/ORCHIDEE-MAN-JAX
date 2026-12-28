"""A disposable M96 P update in full and network-only single precision. Fixed CPU origin."""

from time import perf_counter, process_time

import numpy as np

from . import forge_bench as bench
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import forge_start, forge_validate, teacher50_store
from .delivery_capture import verify
from .fit_horizon import write


def differences(ref, other):
    """Non-equivalence report for mixed precision. Do not relax the double precision acceptance gate."""
    verify(ref.keys() == other.keys(), "mismatched arrays")
    out = {}
    for k, x in ref.items():
        y = other[k]
        verify(np.isfinite(y).all() and x.shape == y.shape and x.dtype == y.dtype, "invalid result")
        label = k.split("_")[0]
        a = out.setdefault(label, dict(max_abs=0.0, diff_sq=0.0, norm_sq=0.0, changed=0))
        d = x.astype(np.float64) - y
        a["changed"] += int(np.count_nonzero(d))
        a["max_abs"] = max(a["max_abs"], float(np.max(np.abs(d), initial=0)))
        a["diff_sq"] += float(np.sum(d * d))
        a["norm_sq"] += float(np.sum(x.astype(np.float64) ** 2))
    for a in out.values():
        a["rel_l2"] = (a["diff_sq"] / a["norm_sq"]) ** 0.5 if a["norm_sq"] > 0 else None
    return out


def trial(a, proc, device, data, info, folder):
    import jax
    import jax.numpy as jnp

    from . import forge_precision as fp
    from . import forge_steps as steps
    from . import joint_common as jc
    from .training_timing import memory

    source = a.root / spec.OUT / "bench" / a.control / f"b{a.batch:02}"
    control, token = teacher50_store.sealed(source)
    original = teacher50_store.pkg.read_npz(source / "vectors.npz", control["vectors"])
    b = control["binding"]
    verify(
        b["stage"] == "P"
        and b["batch"] == a.batch
        and b["arm"] == a.arm
        and b["dataset"] == info["dataset"]
        and control["runtime"]["backend"] == info["backend"]
        and b["sites"] == sum(spec.groups("P")[1], [])[: a.batch]
        and (a.platform == "cpu" or control["parity"]["pass_1e8"]),
        "unmatched double run",
    )
    (p, opt, norm), origin = forge_start.exact(a, data, a.initial)
    t = perf_counter()
    batch = [steps.item(spec.read(a.root, s, data), "P") for s in b["sites"]]
    inputs = steps.window(batch, "P", 0, 73, None)
    del batch
    r = dict(
        runtime=info,
        batch=a.batch,
        control=token,
        binding=b,
        initial=origin,
        read_pack_s=perf_counter() - t,
        note=forge_validate.note(),
        numeric={},
        precision="highest",
    )
    verify(
        jc.fingerprint(inputs) == b["input_digest"] and jc.fingerprint((p, opt, norm)) == b["initial_digest"],
        "unmatched training input",
    )
    t = perf_counter()
    p, opt, norm, inputs = jax.block_until_ready(jax.device_put((p, opt, norm, inputs)))
    r["transfer_s"] = perf_counter() - t
    acc = jax.tree.map(jnp.zeros_like, p)
    update, r["adam_build"] = bench.build(steps.apply("P"), (p, opt, acc, 1))
    for label, dtype in (("double", jnp.float64), ("network32", jnp.float32)):
        result = r["numeric"][label] = {}
        fn, result["build"] = bench.build(fp.segment(dtype), (p, norm, inputs, acc))
        result["memory"] = memory(proc, device)
        m = result["memory"]["device"]
        if a.platform == "gpu":
            verify(m["bytes_in_use"] + result["build"]["temp"] < m["bytes_limit"] * 0.93, "GPU budget")

        def step():
            t0 = perf_counter()
            losses, carry, parts, stats, g = steps.checked(fn(p, norm, inputs, acc))
            ok, new, moments, gn, dn = jax.block_until_ready(update(p, opt, g, 1))
            verify(bool(ok) and float(gn) > 0 and float(dn) > 0, "update")
            elapsed = perf_counter() - t0
            values = bench.snapshot(
                dict(
                    loss=losses,
                    carry=carry,
                    terms=parts,
                    stats=stats,
                    grad=g,
                    weights=new,
                    adam=moments,
                    norms=(gn, dn),
                )
            )
            return elapsed, values

        first_s, values = step()
        result.update(first_s=first_s, hot_s=[], repeats=[])
        for _ in range(3):
            hot, x = step()
            result["hot_s"].append(hot)
            result["repeats"].append(bench.compare(values, x))
        result["median_s"] = float(np.median(result["hot_s"]))
        result["after"] = memory(proc, device)
        result["vectors"] = teacher50_store.saved(folder / (label + ".npz"), values)
        if label == "double":
            result["identity"] = bench.compare(original, values)
            verify(result["identity"]["pass_1e8"], "double mirror not equivalent")
            ref = values
        else:
            result["difference"] = differences(ref, values)
        print(
            a.platform,
            a.batch,
            label,
            result["median_s"],
            result.get("identity", result.get("difference", {}).get("grad")),
            flush=True,
        )
    return r


def run(a):
    verify(a.name.replace("-", "").isalnum() and a.control.replace("-", "").isalnum(), "run identifier")
    start = perf_counter(), process_time()
    proc, device, data, info = runtime.start(
        a, "forge_precision", "forge_start", "forge_bench", "forge_precision_bench", "forge_validate", "training_timing"
    )
    import jax

    a.arm, a.stage = "m96", "P"
    folder = a.root / spec.OUT / "precision" / a.name
    folder.mkdir(parents=True)
    write(folder / "inputs.json", info)
    with jax.default_matmul_precision("highest"):
        result = trial(a, proc, device, data, info, folder)
    runtime.finish(info)
    result.update(**teacher50_store.elapsed(start))
    print(teacher50_store.seal(folder, result), flush=True)


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--batch", type=int, choices=(8, 32), required=True)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--name", required=True)
    run(parser.parse_args())
