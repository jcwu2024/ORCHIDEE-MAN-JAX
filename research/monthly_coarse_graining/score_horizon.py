"""Replay saved horizon checkpoints without state resets under prescribed exchange."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, restore, scripts
from .horizon_probe import SOURCES
from .paired_cost import pin


def checkpoints(path, info):
    import numpy as np

    for seed in info["seeds"]:
        start = f"{info['arm']}_{seed}"
        yield start + "_start", info["starts"][start]["checkpoint"], seed, "start", "shared"
        for group in "ABC":
            key = start + "_" + group
            trial = info["trials"][key]
            trace = path / (key + "_trace.npy")
            verify(trial["seed"] == seed and trial["group"] == group and sha(trace.read_bytes()) == trial["trace"], key)
            data = np.load(trace, allow_pickle=False)
            verify(data.shape == (trial["updates"], len(info["columns"])), key)
            if "budget" in trial:
                i = trial["budget_updates"]
                times = data[:, info["columns"].index("cpu_s")]
                verify(0 < i < len(times) and times[i - 1] <= info["budget_cpu_s"] < times[i], "CPU cutoff")
                verify(np.all(np.diff(times) >= 0) and times[i - 1] == trial["budget_cpu_s"], "CPU trace")
                yield key + "_budget", trial["budget"], seed, "budget", group
            if not trial["failed_at"]:
                verify(trial["updates"] == info["updates"], "incomplete training")
                np.testing.assert_array_equal(data[0, :7], trial["first"])
                np.testing.assert_array_equal(data[-1, :7], trial["last"])
                yield key, trial["final"], seed, "final", group


def score(run, params, norm, dz, record, dest):
    import jax
    import numpy as np

    from .horizon_metrics import daily, summarize

    sample, fields, labels, _ = record
    initial = jax.tree.map(lambda x: x[0], sample.dawn)
    end, (q, out) = jax.device_get(run(params, norm, dz, initial, sample.days))
    verify(all(np.isfinite(x).all() for x in jax.tree.leaves((end, q, out))), "nonfinite forward")
    result = summarize(fields, labels, q, out)
    series = daily(fields, labels, q, out)
    total = result["full"]
    verify(int(series["light_gate_steps"].sum()) == total["light_gate_steps"], "light clock")
    np.testing.assert_allclose(series["unmet_demand_mm"].sum(), total["unmet_demand_mm"], atol=1e-12)
    # Save the actual trajectory, not only the scalar ranking criteria.
    np.savez_compressed(
        dest,
        **series,
        istp=fields["istp"],
        proposal=q,
        mc=out.soil.mc,
        roots=out.soil.roots,
        us=out.soil.us,
        limit=out.limit,
        sink=out.sink,
        runoff=out.runoff,
        drain=out.drain,
        feasible=out.feasible,
        balance=out.balance,
    )
    return dict(periods=result, trajectory=sha(dest.read_bytes()))


def run(args):
    start = perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .decoder_learning import load_site
    from .horizon_water import prepare
    from .water_decoder import rollout

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu" and proc.cpu_affinity() == [args.cpu], "CPU x64")
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    sites = ("109", "359")
    records = [load_site(args.source, s) for s in sites]
    _, norm, dz, blocks = prepare(records)
    report = dict(
        **identity(args),
        scripts=scripts((*SOURCES, "horizon_metrics", "horizon_audit", "fit_horizon", "score_horizon")),
        inputs=[r[3] for r in records],
        fits={},
        scores={},
        failures={},
    )
    forward = jax.jit(lambda *args: rollout(*args, paper_ledger=True))
    for folder in args.fits:
        raw = (folder / "run.json").read_bytes()
        info = json.loads(raw)
        arm = info["arm"]
        verify(arm in ("feedback", "direct") and arm not in report["fits"], "arm")
        verify(info["physics"] == report["physics"] and info["inputs"] == report["inputs"], "source mismatch")
        verify(info["fit_days"] == [84, 7] and info["block_days"] == 7, "fit periods")
        verify(info["masks"] == blocks.samples.target.mask.sum(axis=(0, 1, 2)).tolist(), "masks")
        for script, digest in info["scripts"].items():
            verify(digest == report["scripts"][script], script)
        report["fits"][arm] = sha(raw)
        for key, trial in info["trials"].items():
            if trial["failed_at"]:
                report["failures"][key] = dict(train=trial["failed_at"])
        for key, digest, seed, stage, group in checkpoints(folder, info):
            p, saved = restore(folder / (key + ".npz"), digest, seed, arm == "feedback", norm.network)
            jax.tree.map(np.testing.assert_array_equal, saved, norm.network)
            verify(all(np.isfinite(a).all() for a in jax.tree.leaves(p)), "checkpoint")
            row = dict(arm=arm, group=group, seed=seed, stage=stage, checkpoint=digest)
            for site, record in zip(sites, records, strict=True):
                row[site] = score(forward, p, saved, dz, record, dest / f"{key}_{site}.npz")
                full = row[site]["periods"]["full"]
                if full["infeasible_steps"] or full["max_balance_mm"] >= 1e-8:
                    report["failures"][key + "_" + site] = dict(forward=full)
            report["scores"][key] = row
            full = row["109"]["periods"]["full"]
            print(key, *(full[k] for k in ("mc_rmse", "root_days", "light_gate_steps", "unmet_demand_mm")), flush=True)
        report.update(
            wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(dest / "run.json", report)
    verify(not report["failures"], "failures recorded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--fits", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    run(parser.parse_args())
