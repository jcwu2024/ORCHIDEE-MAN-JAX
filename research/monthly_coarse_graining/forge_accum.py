"""Time the actual P or J update interval, including packing, carry, transfer and one Adam step."""

from time import perf_counter, process_time

import numpy as np

from . import forge_bench as bench
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import forge_start
from . import joint_common as jc
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write

BATCHES = {"P": (3, 8, 32), "J": (3, 4)}


def measure(a, info, proc, device, catalog, n, folder):
    import jax

    from . import forge_steps as steps
    from .training_timing import memory

    a.arm = "m96"
    (p, opt, norm), initial = forge_start.exact(a, catalog, a.initial)
    years, window, count, _, rate = spec.STAGES[a.stage]
    sites = sum(spec.groups(a.stage)[1], [])[:n]
    t = perf_counter()
    rows = [steps.item(spec.read(a.root, s, catalog), a.stage) for s in sites]
    read_s = perf_counter() - t
    binding = dict(
        dataset=info["dataset"],
        initial=a.initial,
        origin=jc.fingerprint((p, opt, norm)),
        source=info["source"],
        arm=a.arm,
        stage=a.stage,
        batch=n,
        input=jc.fingerprint(rows),
        sites=sites,
        n_days=window * count,
        segment=window,
        count=count,
        rate=rate,
        years_in_stage=years,
    )
    if a.control:
        path = folder.parents[1] / a.control / folder.name
        base, pin = store.sealed(path)
        verify(base["binding"] == binding and base["runtime"]["backend"] == "cpu", "unmatched accumulator")
    r = dict(runtime=info.copy(), binding=binding, initial=initial, read_s=read_s, warm=[], stability=[])
    p, opt, norm = jax.block_until_ready(jax.device_put((p, opt, norm)))

    def step():
        start = perf_counter()
        new, moments, state, details = steps.accumulate(p, opt, norm, rows, a.stage, None, 0)
        timing = {k: v for k, v in details.items() if k.endswith("_s")}
        timing["wall_s"] = perf_counter() - start
        verify(int(moments[1][0].count) == 1 and details["end"] == window * count, "update interval")
        snap = bench.snapshot(
            dict(
                weights=new,
                adam=moments,
                carry=state,
                loss=np.asarray(details["loss"]),
                stats=np.asarray(details["diagnostics"]),
                terms=np.asarray(details["parts"]),
                norms=np.asarray([details["grad_norm"], details["step_norm"]]),
            )
        )
        return timing, snap

    r["first"], first = step()
    for _ in range(3):
        t, v = step()
        r["warm"].append(t)
        r["stability"].append(bench.compare(first, v))
    r["median_s"] = float(np.median([x["wall_s"] for x in r["warm"]]))
    r["site_days_per_s"] = n * count * window / r["median_s"]
    r["hot"] = memory(proc, device)
    r["vectors"] = store.saved(folder / "vectors.npz", first)
    if a.control:
        oracle = store.pkg.read_npz(path / "vectors.npz", base["vectors"])
        r["parity"] = dict(control=pin, **bench.compare(oracle, first))
    runtime.finish(r["runtime"])
    return r


def run(a):
    verify(a.name.replace("-", "").isalnum() and (not a.control or a.control.replace("-", "").isalnum()), "id")
    proc, dev, catalog, info = runtime.start(a, "forge_accum", "forge_start", "forge_bench", "training_timing")
    base = a.root / spec.OUT / "interval" / a.name
    base.mkdir(parents=True)
    write(base / "inputs.json", info)
    for n in BATCHES[a.stage]:
        start = perf_counter(), process_time()
        d = base / f"b{n:02}"
        d.mkdir()
        r = measure(a, info, proc, dev, catalog, n, d)
        r.update(**store.elapsed(start))
        print(a.stage, n, r["median_s"], r["site_days_per_s"], r.get("parity"), store.seal(d, r), flush=True)


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--stage", required=True, choices=BATCHES)
    parser.add_argument("--name", required=True)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--control")
    run(parser.parse_args())
