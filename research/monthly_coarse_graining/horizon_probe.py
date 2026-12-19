"""Fresh-process cost and memory check of a complete 84+7 day weight update."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import verify
from .fit_water import identity, scripts
from .paired_cost import pin

SOURCES = (
    "horizon_water",
    "horizon_probe",
    "fit_water",
    "decoder_learning",
    "decoder_weather",
    "water_decoder",
    "water_ledger",
    "network_cost",
    "causal_water",
    "flux_replay",
    "stage_replay",
    "paired_cost",
)


def run(args):
    tic = perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .decoder_learning import load_site
    from .horizon_water import connections, optimizer, prepare
    from .water_decoder import init

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    verify(args.repeats >= 2, "at least two updates")
    args.output.mkdir(parents=True, exist_ok=False)
    records = [load_site(args.source, site) for site in ("109", "359")]
    _, norm, dz, blocks = prepare(records)
    opt, update = optimizer(args.rate, remat=args.remat)
    p = init(17, args.arm == "feedback")
    inputs = jax.device_put((norm, dz, blocks.samples, connections(blocks, "C")))
    params, state = jax.device_put((p, opt.init(p)))
    jax.block_until_ready((params, state, inputs))
    start = perf_counter()
    executable = update.lower(params, state, *inputs).compile()
    compiled = perf_counter() - start
    memory = executable.memory_analysis()
    start = perf_counter()
    warm = jax.block_until_ready(executable(params, state, *inputs))
    warm_s = perf_counter() - start
    rows = []
    for _ in range(args.repeats):
        start, work = perf_counter(), process_time()
        params, state, stats = jax.block_until_ready(executable(params, state, *inputs))
        wall, cpu = perf_counter() - start, process_time() - work
        rows.append(dict(wall_s=wall, cpu_s=cpu, stats=np.asarray(stats).tolist()))
        verify(np.isfinite(stats).all() and stats[1] > 0 and stats[5] < 1e-8 and stats[6] == 0, stats)
    np.testing.assert_array_equal(warm[2], rows[0]["stats"])
    report = dict(
        **identity(args),
        scripts=scripts(SOURCES),
        arm=args.arm,
        remat=args.remat,
        inputs=[r[3] for r in records],
        median_s=float(np.median([r["wall_s"] for r in rows])),
        rows=rows,
        compiled_s=compiled,
        warm_s=warm_s,
        temp_bytes=memory.temp_size_in_bytes,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        total_wall_s=perf_counter() - tic,
        total_cpu_s=process_time(),
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print({k: v for k, v in report.items() if k not in ("inputs", "command", "scripts")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--arm", choices=["direct", "feedback"], default="feedback")
    parser.add_argument("--rate", type=float, default=5e-4)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--remat", action="store_true")
    run(parser.parse_args())
