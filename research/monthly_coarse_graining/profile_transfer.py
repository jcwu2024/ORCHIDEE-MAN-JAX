"""Check sensitivity of a full 360-step training trajectory to CPU scheduling.

This independent rerun neither replaces nor selects any matched checkpoint.
Evaluate both trained parameter sets in the same single-worker executable.
"""

import argparse
import json
import os
from pathlib import Path

from .active_profile import compare_arrays, read_arrays, tree_arrays
from .delivery_capture import sha, verify
from .fit_water import identity, restore, scripts
from .horizon_probe import SOURCES
from .paired_cost import pin


def divergence(a, b):
    import numpy as np

    verify(a.shape == b.shape == (360, 7) and np.isfinite(a).all() and np.isfinite(b).all(), "360-step statistics")
    verify(
        np.all(a[:, 5] < 1e-8) and np.all(b[:, 5] < 1e-8) and not np.any(a[:, 6]) and not np.any(b[:, 6]), "feasible"
    )
    gap = abs(a - b)

    def first(threshold):
        pos = np.flatnonzero(gap[:, 0] > threshold)
        return int(pos[0] + 1) if len(pos) else None

    return dict(
        loss_gap_over={str(t): first(t) for t in (1e-10, 1e-6, 1e-3)},
        last_default=a[-1].tolist(),
        last_one=b[-1].tolist(),
        maxima=gap.max(axis=0).tolist(),
        first12=gap[:12].max(axis=0).tolist(),
    )


def run(args):
    proc = pin(args.cpu)
    os.environ["PJRT_NPROC"] = "1"
    import jax
    import numpy as np

    from .decoder_learning import load_site
    from .horizon_water import prepare
    from .score_horizon import score
    from .water_decoder import rollout

    model = "feedback_17_C"
    fit_blob = (args.fit / "run.json").read_bytes()
    fit = json.loads(fit_blob)
    trial = fit["trials"][model]
    verify(trial["updates"] == 360 and not trial["failed_at"] and trial["seed"] == 17 and trial["group"] == "C", "fit")
    blob = (args.profile / "run.json").read_bytes()
    alt = json.loads(blob)
    for key in ("physics", "inputs", "jax", "optax", "numpy", "precision", "arm", "remat"):
        verify(fit[key] == alt[key], key)
    verify(
        fit["arm"] == "feedback" and fit["rate"] == 5e-4 and fit["fit_days"] == [84, 7] and fit["block_days"] == 7,
        "fit schedule",
    )
    verify(alt["chain"] and alt["weights_sha"] == fit["starts"]["feedback_17"]["checkpoint"], "shared start")
    verify(alt["flags"]["PJRT_NPROC"] == "1" and not alt["flags"]["XLA_FLAGS"], "one worker")
    verify(
        alt["scripts"] == scripts((*SOURCES, "active_profile")) and fit["scripts"] == scripts(tuple(fit["scripts"])),
        "source",
    )
    # Command-line defaults in this version are part of the schedule.
    if "--rate" in alt["command"]:
        verify(float(alt["command"][alt["command"].index("--rate") + 1]) == fit["rate"], "rate")
    trace = args.fit / (model + "_trace.npy")
    result = args.profile / "result.npz"
    verify(sha(trace.read_bytes()) == trial["trace"] and sha(result.read_bytes()) == alt["result"], "artifacts")
    a = np.load(trace, allow_pickle=False)[:, :7]
    b = np.array([r["stats"] for r in alt["rows"]])
    delta = divergence(a, b)
    records = [load_site(args.source, site) for site in ("109", "359")]
    verify([r[3] for r in records] == fit["inputs"], "labels")
    _, norm, dz, _ = prepare(records)
    p, s = restore(args.fit / (model + ".npz"), trial["final"], 17, True, norm.network)
    jax.tree.map(np.testing.assert_array_equal, s, norm.network)
    n = jax.tree.structure(p).num_leaves
    arrays = read_arrays(result)
    verify(alt["result_leaves"] == 3 * n + 2 and int(arrays[n]) == 360, "Adam count and layout")
    np.testing.assert_array_equal(arrays[3 * n + 1], b[-1])
    gap = compare_arrays(tree_arrays(p), arrays[:n])
    args.output.mkdir(parents=True, exist_ok=False)
    forward = jax.jit(lambda *xs: rollout(*xs, paper_ledger=True))
    scored = {}
    for tag, params in (("default", p), ("one", jax.tree.unflatten(jax.tree.structure(p), arrays[:n]))):
        scored[tag] = {
            site: score(forward, params, s, dz, r, args.output / f"{tag}_{site}.npz")
            for site, r in zip(("109", "359"), records, strict=True)
        }
    report = dict(
        **identity(args),
        scripts=scripts(("profile_transfer", "score_horizon", "horizon_metrics")),
        fit=sha(fit_blob),
        profile=sha(blob),
        final_default=trial["final"],
        final_one=alt["result"],
        start=alt["weights_sha"],
        changes=delta,
        weights=gap,
        scored=scored,
        workers=os.environ["PJRT_NPROC"],
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    with (args.output / "run.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(delta, gap, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "fit", "profile", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=12)
    run(parser.parse_args())
