"""D16 B, one binary64 two-window GPU replay. No training loop or paid path."""

import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from ..delivery_capture import verify
from ..forge_pool import digest
from . import archive, readback

CPU = "d28ac08087fa4903ba495e427e0b20e8ef069410bf836a3af27d675ea9aeef0c"


def reference(directory):
    """Only access the sealed r02 CPU sample in the same D16 namespace."""
    complete = directory / "complete.json"
    verify(digest(complete) == CPU, "wrong control")
    files = archive.read(complete)
    for name in ("probe.json", "probe-only.npz", "inputs.json", "restart.json"):
        verify(digest(directory / name) == files[name], "CPU " + name)
    row = archive.read(directory / "probe.json")
    verify(row["binding"]["source"] == archive.SAMPLE and row["updates"] == 1, "wrong input")
    return row


def compare(cpu, home):
    """Can run on a local recovered copy without importing JAX."""
    baseline = reference(cpu)
    trial = archive.read(home / "device.json")
    diff = {}
    for key in ("order", "source", "weights"):
        verify(baseline["binding"][key] == trial["binding"][key], key)
    verify(trial["cpu"] == CPU and trial["updates"] == 1 and trial["accepted"] == trial["attempted"] == 2, "not a pair")
    for k in ("events", "target", "weights", "names"):
        np.testing.assert_array_equal(baseline[k], trial[k])
    np.testing.assert_array_equal(trial["clock"], archive.read(cpu / "restart.json")["last"])
    for k in ("prediction", "terms", "loss"):
        x, y = np.asarray(baseline[k]), np.asarray(trial[k])
        verify(x.shape == y.shape and np.isfinite(y).all(), k)
        diff[k] = float(np.max(np.abs(x - y)))
    left, right = (readback.unpack((d / "probe-only.npz").read_bytes()) for d in (cpu, home))
    verify(left.keys() == right.keys(), "checkpoint layout")
    for k, x in left.items():
        y = right[k]
        verify(x.shape == y.shape and x.dtype == y.dtype and np.isfinite(y).all(), k)
        group = k.split(".", 1)[0]
        diff[group] = max(diff.get(group, 0.0), float(np.max(np.abs(x - y), initial=0.0)))
    verify(
        diff["initial"] == 0 and trial["max_closure"] < 1e-8 and max(diff.values()) <= 1e-8, "CPU vs GPU " + str(diff)
    )
    verify(readback.checkpoint((home / "probe-only.npz").read_bytes(), trial["update"]) == 61352, "checkpoint")
    return diff


def run(source, home):
    start = perf_counter()
    host = platform.node().split(".")[0]
    verify(
        host in ("ibc13b02n04", "gln01")
        and not os.getenv("SLURM_JOB_ID")
        and os.getenv("CUDA_VISIBLE_DEVICES") in ("0", "1")
        and len(os.sched_getaffinity(0)) == 1
        and os.getenv("XLA_PYTHON_CLIENT_PREALLOCATE") == "false"
        and os.getenv("XLA_CLIENT_MEM_FRACTION") == "0.20",
        "free gln01 only",
    )
    verify(home.parent.name == readback.TAG and home.name != "r02" and digest(source) == archive.SAMPLE, "scope")
    cpu = home.parent / "r02"
    baseline = reference(cpu)
    import jax

    if not hasattr(jax, "enable_x64"):
        jax.enable_x64 = jax.experimental.enable_x64
    import jaxlib
    import optax

    from .. import forge_bench, forge_steps
    from . import exchange, model, objective, probe, restart

    versions = [jax.__version__, jaxlib.__version__, optax.__version__]
    verify(
        jax.default_backend() == "gpu"
        and jax.config.jax_enable_x64
        and not jax.config.jax_disable_jit
        and len(jax.devices()) == 1
        and versions == ["0.4.38", "0.4.38", "0.2.5"],
        "stack",
    )
    gpu = jax.devices()[0]
    verify("V100" in gpu.device_kind, "expected test device")
    home.mkdir(exist_ok=False)
    now = perf_counter()
    examples, norm, metadata = probe.read(source)
    read_s = perf_counter() - now
    verify(metadata["pins"] == archive.read(cpu / "inputs.json")["pins"], "source pins")
    p = exchange.initialize()
    identity = dict(
        implementation=os.environ["ORCHIDEE_BENCH_GIT"],
        order=metadata["order"],
        weights=restart.fingerprint(forge_bench.snapshot(p)),
        source=archive.SAMPLE,
    )
    verify(
        identity["weights"] == baseline["binding"]["weights"]
        and list(map(list, identity["order"])) == baseline["binding"]["order"],
        "weights or windows",
    )
    now = perf_counter()
    batch = forge_steps.stack(*(x._replace(initial=model.begin(x.initial)) for x in examples))
    args = jax.block_until_ready(jax.device_put((p, norm, batch, np.asarray(objective.WEIGHT))))
    transfer = perf_counter() - now
    exe, build = forge_bench.build(jax.jit(objective.derivatives), args)
    print("joint build", build)
    stamp = perf_counter()
    actual = jax.block_until_ready(exe(*args))
    grad_s = perf_counter() - stamp
    stamp = perf_counter()
    loss, gradient, initial, (err, terms, aux) = jax.device_get(actual)
    err.throw()
    end, stocks, truth, budgets, counts = aux
    verify(
        np.isfinite(loss)
        and np.max(budgets) < 1e-8
        and all(np.isfinite(a).all() for a in jax.tree.leaves((terms, aux, initial, gradient))),
        "nonfinite or closure",
    )
    readback_s = perf_counter() - stamp
    opt_args = (p, objective.OPTIMIZER.init(p), actual[1])
    adam, opt_build = forge_bench.build(jax.jit(objective.propose), opt_args)
    (new, moments), adam_s = probe.timed(adam, opt_args)
    proof = probe.verify_update(home / "probe-only.npz", p, new, moments, gradient)
    data = dict(
        binding=identity,
        cpu=CPU,
        stack=versions,
        numpy=np.__version__,
        host=host,
        device=gpu.device_kind,
        argv=sys.argv,
        python=sys.executable,
        affinity=sorted(os.sched_getaffinity(0)),
        read_s=read_s,
        transfer_s=transfer,
        build=build,
        adam_build=opt_build,
        gradient_s=grad_s,
        gradient_readback_s=readback_s,
        adam_s=adam_s,
        execution_s=grad_s + readback_s + adam_s,
        elapsed_s=perf_counter() - start,
        memory=gpu.memory_stats() or {},
        update=proof,
        loss=float(loss),
        names=objective.NAMES,
        weights=objective.WEIGHT,
        terms=terms.tolist(),
        clock=end.clock.tolist(),
        max_closure=float(np.max(budgets)),
        events=counts.tolist(),
        prediction=stocks.tolist(),
        target=truth.tolist(),
        attempted=2,
        accepted=2,
        updates=1,
    )
    probe.write(home / "device.json", data)
    diff = compare(cpu, home)
    probe.write(home / "compare.json", diff)
    probe.write(home / "complete.json", {p.name: digest(p) for p in sorted(home.iterdir())})
    print("passed", data["execution_s"], data["memory"].get("peak_bytes"), diff)


if __name__ == "__main__":
    if sys.argv[1] == "--verify":
        print(json.dumps(compare(Path(sys.argv[2]), Path(sys.argv[3])), indent=2))
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]))
