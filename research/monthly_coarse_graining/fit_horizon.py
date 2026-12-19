"""Fit matched A/B/C trials. No validation trajectory is run while choosing weights."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .fit_water import draw, identity, make_update, save, scripts
from .horizon_probe import SOURCES
from .paired_cost import pin

COLUMNS = ["loss", "grad_norm", "flux", "cumulative", "state", "balance_mm", "infeasible", "wall_s", "cpu_s"]


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def valid(stats):
    import numpy as np

    return bool(np.isfinite(stats).all() and stats[5] < 1e-8 and stats[6] == 0)


def pretrain(seed, feedback, train, norm, dz, init_opt, count):
    """Shared fresh daily curriculum, only on the fit period. No optimizer carry-over."""
    import jax
    import numpy as np

    from .decoder_learning import windows
    from .water_decoder import init

    p = jax.device_put(init(seed, feedback))
    opt, update = init_opt
    state = opt.init(p)
    starts = draw(seed, [84, 7], 1, 16, count)
    before, work = perf_counter(), process_time()
    stats = np.empty((count, 7))
    for i, row in enumerate(starts):
        p, state, checks, _ = update(p, state, norm, dz, windows(train, row, 1))
        stats[i] = checks
        verify(valid(stats[i]), ("daily warm start", seed, i, stats[i]))
    meta = dict(schedule=sha(starts.tobytes()), wall_s=perf_counter() - before, cpu_s=process_time() - work)
    if count:
        meta.update(first=stats[0].tolist(), last=stats[-1].tolist(), max_balance_mm=float(stats[:, 5].max()))
    return p, meta


def fit(args, p0, norm, dz, samples, links, opt, update, name):
    """Synchronized CPU time. Save the latest iterate at or below the fixed budget."""
    import jax
    import numpy as np

    p, state = p0, opt.init(p0)
    args_dev = jax.device_put((norm, dz, samples, links))
    jax.block_until_ready((p, state, args_dev))
    t = perf_counter()
    _, _, warm = jax.block_until_ready(update(p, state, *args_dev))
    warm_s = perf_counter() - t
    verify(valid(warm), ("initial update", name, warm))
    rows = np.empty((args.updates, len(COLUMNS)))
    t, c = perf_counter(), process_time()
    budget, failure = None, None
    for i in range(args.updates):
        previous = p
        p, state, stats = jax.block_until_ready(update(p, state, *args_dev))
        rows[i, :7] = stats
        rows[i, 7:] = perf_counter() - t, process_time() - c
        if not valid(rows[i]):
            failure = i + 1
            rows = rows[:failure]
            break
        if budget is None and rows[i, 8] > args.budget:
            budget = (previous, i)
    if not failure:
        verify(all(np.isfinite(a).all() for a in jax.tree.leaves(jax.device_get(p))), "final weights")
    out = args.output
    path = out / f"{name}_trace.npy"
    np.save(path, rows)
    entry = dict(
        trace=sha(path.read_bytes()),
        failed_at=failure,
        updates=len(rows),
        wall_s=float(rows[-1, 7]),
        cpu_s=float(rows[-1, 8]),
        warm_s=warm_s,
        median_s=float(np.median(np.diff(np.r_[0, rows[:, 7]]))),
    )
    if not failure:
        entry.update(
            first=rows[0, :7].tolist(),
            last=rows[-1, :7].tolist(),
            peak_grad=float(rows[:, 1].max()),
            max_balance_mm=float(rows[:, 5].max()),
            final=save(out / (name + ".npz"), p, norm.network),
        )
    if budget is not None and budget[1] > 0:
        p_budget, i = budget
        entry.update(
            budget=save(out / (name + "_budget.npz"), p_budget, norm.network),
            budget_updates=i,
            budget_cpu_s=float(rows[i - 1, 8]),
            next_cpu_s=float(rows[i, 8]),
        )
    return entry


def run(args):
    start = perf_counter()
    proc = pin(args.cpu)
    import jax

    from .decoder_learning import load_site
    from .horizon_audit import at_start, functions
    from .horizon_water import connections, optimizer, prepare

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    verify(len(set(args.seeds)) == len(args.seeds) and args.daily >= 0 and args.updates > 0, "schedule")
    verify(args.rate > 0 and args.budget > 0, "budget")
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    records = [load_site(args.source, s) for s in ("109", "359")]
    train, norm, dz, blocks = prepare(records)
    report = dict(
        **identity(args),
        scripts=scripts((*SOURCES, "horizon_audit", "fit_horizon")),
        inputs=[r[3] for r in records],
        arm=args.arm,
        seeds=args.seeds,
        fit_days=[84, 7],
        block_days=7,
        columns=COLUMNS,
        rate=args.rate,
        daily=args.daily,
        daily_rate=0.002,
        remat=args.remat,
        updates=args.updates,
        budget_cpu_s=args.budget,
        masks=train.target.mask.sum(axis=(0, 1)).tolist(),
        starts={},
        trials={},
    )
    write(out / "run.json", report)
    initial_opt = make_update(0.002, paper_ledger=True)
    opt, update = optimizer(args.rate, remat=args.remat)
    checks = functions()
    for j, seed in enumerate(args.seeds):
        print("Preparing", args.arm, seed, flush=True)
        p0, base = pretrain(seed, args.arm == "feedback", train, norm, dz, initial_opt, args.daily)
        key = f"{args.arm}_{seed}"
        base["checkpoint"] = save(out / (key + "_start.npz"), p0, norm.network)
        base["order"] = "ABC"[j % 3 :] + "ABC"[: j % 3]
        report["starts"][key] = base
        audit = at_start(p0, norm, dz, blocks, *checks)
        base["audit"] = audit
        write(out / "run.json", report)
        print("start checks", audit["cosines"], {s: audit[s]["best_gap"] for s in "ABC"}, flush=True)
        verify(all(audit[s]["best_gap"] < 1e-3 for s in "ABC"), "inspect starting derivative and physical switches")
        for group in base["order"]:
            name = key + "_" + group
            trial = fit(args, p0, norm, dz, blocks.samples, connections(blocks, group), opt, update, name)
            report["trials"][name] = dict(seed=seed, group=group, **trial)
            report.update(
                wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
            )
            write(out / "run.json", report)
            print(
                name,
                trial.get("last"),
                "s",
                round(trial["wall_s"], 2),
                "budget steps",
                trial.get("budget_updates"),
                "failure",
                trial["failed_at"],
                flush=True,
            )
    verify(all(not r["failed_at"] for r in report["trials"].values()), "failed trajectories recorded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 41, 83])
    parser.add_argument("--arm", choices=("feedback", "direct"), default="feedback")
    parser.add_argument("--daily", type=int, default=400)
    parser.add_argument("--updates", type=int, default=360)
    parser.add_argument("--rate", type=float, default=5e-4)
    parser.add_argument("--budget", type=float, default=20.0)
    parser.add_argument("--remat", action="store_true")
    run(parser.parse_args())
