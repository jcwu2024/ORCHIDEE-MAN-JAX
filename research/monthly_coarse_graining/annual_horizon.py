"""One-year conditional training cost on a real water trajectory.

This development-only 365-day run includes the earlier rewet event. Neither
the normalization nor any weights from this run enter the 84/17 comparison.
It is not an annual deployment of the coupled model.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .fit_horizon import valid, write
from .fit_water import identity, scripts
from .horizon_probe import SOURCES
from .paired_cost import pin


def verify_year(folder, source):
    """Extend the verified prefix to 365 days without weakening its archive gate."""
    import numpy as np

    from .stage_replay import load

    path = folder / "run.json"
    info = json.loads(path.read_bytes())
    old, ref = load(source / "109-boundary", "109")
    for field in (
        "site",
        "year",
        "initial_clock",
        "checkpoint_sha256",
        "forcing_sha256",
        "physics",
        "deck_sha256",
        "ledger",
        "old_frames",
        "matched_fields",
        "parameters",
        "arjv",
    ):
        verify(info[field] == ref[field], "annual identity " + field)
    verify(info["days"] == 365 and not info["readout_differences"], "complete verified year")
    for name, key in (("used_run.def", "deck_sha256"), ("stages.npz", "frames"), ("days.jsonl", "daily")):
        verify(sha((folder / name).read_bytes()) == info[key], key)
    lines = (folder / "days.jsonl").read_bytes().splitlines()
    verify(len(lines) == 365, "annual daily table")
    archive = (Path(info["control"]) / "days.jsonl").read_bytes()
    verify(sha(archive) == info["ledger"], "annual physics ledger")
    with np.load(folder / "stages.npz", allow_pickle=False) as z:
        f = dict(z)
    verify(f.keys() == old.keys(), "frame keys")
    for key, x in f.items():
        verify(x.shape[:2] == (365, 48) and np.isfinite(x).all(), key)
        np.testing.assert_array_equal(x[:101], old[key], err_msg=key)
    np.testing.assert_array_equal(f["istp"].ravel(), info["initial_clock"] + np.arange(1, 365 * 48 + 1))
    mask = (f["roots"][:, -1] > 0) @ (2 ** np.arange(11))
    for day, (line, prior) in enumerate(zip(lines, archive.splitlines(), strict=True)):
        verify(dict(json.loads(line), mask=int(mask[day])) == json.loads(prior), f"annual row {day + 1}")
    return f, dict(
        capture=sha(path.read_bytes()),
        frames=info["frames"],
        reference=info["ledger"],
        daily=info["daily"],
        prefix=ref["frames"],
        forcing=info["forcing_sha256"],
        initial_clock=info["initial_clock"],
        restart=info["checkpoint_sha256"],
        deck=info["deck_sha256"],
    )


def prepared(f):
    import jax
    import numpy as np

    from .causal_water import Soil
    from .decoder_learning import Sample, Truth
    from .decoder_weather import weather
    from .stage_replay import coverage, labels, validate
    from .water_decoder import Dawn, Day
    from .water_ledger import settle

    net, checks = validate(f)
    dz = f["dz"][0, 0]
    label = labels(dz, net, f)
    verify(np.isfinite(label.proposal).all() and f["ok_freeze_cwrr"].all(), "annual label domain")
    summary = coverage(f, label, np.ones(len(net), dtype=bool))
    summary["saturation_runoff_steps"] = int(np.sum(f["over_runoff"] > 1e-12))
    dawn = Dawn(Soil(*(f[k][:, 0] for k in ("inlet_mc", "inlet_roots", "inlet_us"))), f["limit"][:, 0])
    days = Day(weather(f), net, f["transpir"], f["potential"], f["frac_bare"], f["vegtot"])
    mask = np.ones_like(label.proposal, dtype=bool)
    mask[..., 0], mask[..., 12] = label.alpha_mask, label.b_mask
    truth = Truth(label.proposal, mask, f["final_mc"], f["end_humrel"], f["limit_out"], f["runoff"], f["drain"])

    def replay(soil, row):
        out = settle(dz, soil, *row, exact_floor=True, ok_freeze_cwrr=True)
        return out.soil, (
            out.soil.mc,
            out.soil.roots,
            out.soil.us,
            out.limit,
            out.balance,
            out.feasible,
            out.runoff,
            out.drain,
        )

    initial = jax.tree.map(lambda a: a[0], dawn.soil)
    series = (net, days.demand, label.proposal, days.potential, days.bare, days.area)
    series = jax.tree.map(lambda a: a.reshape(-1, *a.shape[2:]), series)
    result = jax.jit(lambda s, x: jax.lax.scan(replay, s, x)[1])(initial, series)
    mc, roots, us, limit, balance, feasible, runoff, drain = jax.device_get(result)
    verify(np.all(feasible) and np.max(abs(balance)) < 1e-8, "annual teacher ledger")
    gaps = {
        k: float(np.max(abs(v.reshape(f[k].shape) - f[k])))
        for k, v in (
            ("final_mc", mc),
            ("roots", roots),
            ("uptake", us),
            ("limit_out", limit),
            ("runoff", runoff),
            ("drain", drain),
        )
    }
    gaps["root_steps"] = int(np.any((roots > 0) != (f["roots"].reshape(-1, 11) > 0), axis=-1).sum())
    gaps["supply_steps"] = int(((us.sum(-1) > 1e-8) != (f["end_humrel"].ravel() > 1e-8)).sum())
    gaps["balance_mm"] = float(np.max(abs(balance)))
    return (Sample(dawn, days, truth), f, label), dict(checks=checks, coverage=summary, replay=gaps)


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .horizon_water import connections, optimizer, prepare
    from .water_decoder import init

    verify(args.repeats >= 2 and jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU schedule")
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    if args.paired_prefix:
        from .decoder_learning import load_site

        records = [load_site(args.source, site) for site in ("109", "359")]
        audit = None
        provenance = [r[3] for r in records]
        lengths, span = (84, 7), 7
    else:
        verify(args.capture is not None, "supply a verified annual archive")
        f, provenance = verify_year(args.capture, args.source)
        record, audit = prepared(f)
        records = [record]
        lengths, span = (365,), 5
    report = dict(
        **identity(args),
        environment={
            k: os.getenv(k)
            for k in (
                "PJRT_NPROC",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "XLA_FLAGS",
                "JAX_PLATFORMS",
                "JAX_CPU_ENABLE_ASYNC_DISPATCH",
            )
        },
        scripts=scripts((*SOURCES, "annual_horizon", "stage_capture")),
        inputs=provenance,
        audit=audit,
        arm=args.arm,
        remat=args.remat,
        days=sum(lengths),
        lengths=lengths,
        block_days=span,
        repeats=args.repeats,
        fit="seasonal cost diagnostic only",
        seed=17,
    )
    dest = args.output / "run.json"
    write(dest, report)
    if audit:
        print("replay", audit["replay"], flush=True)
    _, norm, dz, blocks = prepare(records, lengths=lengths, span=span)
    opt, update = optimizer(5e-4, remat=args.remat)
    p = init(17, args.arm == "feedback")
    p, moments, inputs = jax.block_until_ready(
        jax.device_put((p, opt.init(p), (norm, dz, blocks.samples, connections(blocks, "C"))))
    )
    t = perf_counter()
    compiled = update.lower(p, moments, *inputs).compile()
    report.update(compile_s=perf_counter() - t, temp_bytes=compiled.memory_analysis().temp_size_in_bytes)
    t = perf_counter()
    warm = jax.block_until_ready(compiled(p, moments, *inputs))
    verify(valid(warm[2]), "annual warm-up stats")
    report["warm_s"] = perf_counter() - t
    report["rows"] = []
    for i in range(args.repeats):
        t, c = perf_counter(), process_time()
        p, moments, stats = jax.block_until_ready(compiled(p, moments, *inputs))
        wall, cpu = perf_counter() - t, process_time() - c
        verify(valid(stats), ("annual update", i, stats))
        if i == 0:
            jax.tree.map(np.testing.assert_array_equal, warm, (p, moments, stats))
        report["rows"].append(dict(wall_s=wall, cpu_s=cpu, stats=stats.tolist()))
        print("update", sum(lengths), i + 1, wall, cpu, stats.tolist(), flush=True)
    verify(all(np.isfinite(v).all() for v in jax.tree.leaves(p)), "weights")
    # Preserve final arrays only for direct-vs-rematerialized comparison, never as selected model weights.
    np.savez_compressed(args.output / "step_check.npz", *jax.tree.leaves((p, moments)))
    report.update(
        step_sha=sha((args.output / "step_check.npz").read_bytes()),
        median_s=float(np.median([r["wall_s"] for r in report["rows"]])),
        mean_cpu_s=float(np.mean([r["cpu_s"] for r in report["rows"]])),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - start,
        cpu_s=process_time(),
    )
    write(dest, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    track = parser.add_mutually_exclusive_group(required=True)
    track.add_argument("--capture", type=Path)
    track.add_argument("--paired-prefix", action="store_true", help="Same 84+7 training cases as horizon_probe")
    parser.add_argument("--arm", choices=("feedback", "direct"), default="feedback")
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--remat", action="store_true")
    run(parser.parse_args())
