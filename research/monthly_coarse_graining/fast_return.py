"""Pilot two physical evaluations per target with one shared PFT14 reference run."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .delivery_capture import digest_state, prepare, read_inputs, row_for, sha, transition, verify
from .fast_assim import DAYS, FIELDS, check, kernels, load, observations, solve
from .paired_cost import pin


def proposal(scale, base, candidate, target, sigma, radius=0.15):
    """Scalar least-squares correction along a *physical* secant, with limited extrapolation."""
    import numpy as np

    v = (candidate - base) / sigma
    norm2 = v @ v
    if norm2 <= 1e-16 or scale == 1:
        return 1.0
    ratio = v @ ((target - base) / sigma) / norm2
    step = (scale - 1) * np.clip(ratio, 0, 1.5)
    return float(1 + np.clip(step, -radius, radius))


def aggregate(rows):
    """Three complete months, stocks averaged and fluxes accumulated."""
    import numpy as np

    verify([r["day"] for r in rows] == list(range(1, 91)), "90 consecutive days")
    x = np.array([[r[k] for k in FIELDS[:4]] for r in rows], dtype=float)
    out = np.add.reduceat(x, [0, 31, 59], axis=0)
    out[:, :2] /= np.array(DAYS[:3])[:, None]
    verify(np.isfinite(out).all(), "physical values")
    return out.ravel()


def integrate(args, source, state0, receipt, deck, label, scale):
    import jax
    import numpy as np

    start = time.perf_counter()
    t = time.process_time()
    dest = args.output / label
    dest.mkdir()
    config, ctx, info = prepare(args.root, dest, receipt, deck, scale)
    state = state0
    daily = []
    file = dest / "daily.jsonl"
    with file.open("x", encoding="utf8") as stream:
        for day in range(1, 91):
            result = transition(config, ctx, state, receipt["year"], day)
            verify(result.ready_for_day_end_state, "incomplete day")
            if day == 1:
                ctx = result.prepared_context
            jax.block_until_ready(result.day_end_state.fields_by_component)
            row = row_for(day, result, state)
            state = result.day_end_state
            verify(row["clock"] == receipt["initial_clock"] + 48 * day, "clock")
            if label == "control":
                ref = source[day - 1]
                verify(row["state_sha256"] == ref["state_sha256"], "zero control state")
                np.testing.assert_array_equal([row[k] for k in FIELDS[:4]], [ref[k] for k in FIELDS[:4]])
            daily.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if day in (1, 31, 59, 90):
                print(label, scale, day, round(time.perf_counter() - start, 3), flush=True)
    y = aggregate(daily)
    info.update(
        label=label,
        scale=scale,
        outputs=y.tolist(),
        daily=sha(file.read_bytes()),
        cpu_s=time.process_time() - t,
        seconds=time.perf_counter() - start,
    )
    save(dest, info)
    return y, info


def save(path, data):
    with (path / "run.json").open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def run(args):
    start = time.perf_counter()
    proc = pin(args.cpu)
    os.environ.update(ORCHIDEE_REPO_ROOT=str(args.root.resolve()), JAX_COMPILATION_CACHE_DIR=str(args.cache.resolve()))
    args.cache.mkdir(exist_ok=True, parents=True)
    import csv

    import numpy as np

    from jax_orchidee.runners.run_identity import runtime_identity

    ident = runtime_identity()
    verify(ident["backend"] == "cpu" and ident["x64"] and proc.cpu_affinity() == [args.cpu], "CPU x64")
    args.output.mkdir(parents=True, exist_ok=False)
    state0, receipt, deck, _ = read_inputs(args.root, "109", ident)
    meta, initial, p, drivers = load(args.packs / "109")
    verify(meta["site"] == receipt["site"] and meta["start"] == receipt["year"] == 1962, "station")
    np.testing.assert_allclose(p, np.array(receipt["parameter_readback"])[[2, 3, 1, 0]], rtol=0, atol=1e-14)
    folder = args.root / "outputs/research/monthly_coarse_graining/delivery_20261217/control/109/100"
    base_info = json.loads((folder / "run.json").read_bytes())
    blob = (folder / "daily.jsonl").read_bytes()
    verify(sha(blob) == base_info["daily_sha256"] and base_info["deck_sha256"] == sha(deck), "control")
    verify(base_info["checkpoint_sha256"] == receipt["checkpoint_sha256"], "control restart")
    reference = [json.loads(v) for v in blob.splitlines()[:90]]
    summary = dict(
        command=sys.argv,
        runtime=ident,
        python=sys.executable,
        site=meta["site"],
        year=meta["start"],
        inputs=meta["inputs"],
        control=sha(blob),
        deck=sha(deck),
        source=sha(Path(__file__).read_bytes()),
        physical=sha(Path(__file__).with_name("delivery_capture.py").read_bytes()),
        solver=sha(Path(__file__).with_name("fast_assim.py").read_bytes()),
        checkpoint=receipt["checkpoint_sha256"],
        forcing=receipt["forcing_sha256"],
        initial_clock=receipt["initial_clock"],
        start_state=digest_state(state0),
        cases={},
    )
    summary["setup_s"] = time.perf_counter() - start
    base, summary["baseline"] = integrate(args, reference, state0, receipt, deck, "control", 1.0)
    tic = time.perf_counter()
    inputs = (initial, p, drivers[:365])
    fwd, diff = kernels()
    y0 = check(tuple(map(np.asarray, fwd(*inputs, np.ones(4)))))
    np.testing.assert_allclose(base, y0[:3, :4].ravel(), atol=1e-8, rtol=0)
    diff(*inputs, np.ones(4))
    summary["warmup_s"] = time.perf_counter() - tic
    scores = []
    for path in args.observations:
        label = path.stem
        tic = time.perf_counter()
        obs = observations(path, meta)
        select, target, sigma = obs
        ids = np.arange(y0.size).reshape(y0.shape)
        np.testing.assert_array_equal(select(ids), ids[:3, :4].ravel())
        scale, report = solve(diff, inputs, obs, ["VCMAX25"], trust=0.15, loss="cauchy")
        verify(report["success"], "proposal convergence")
        surrogate = select(check(tuple(map(np.asarray, fwd(*inputs, scale)))))
        case = dict(
            fit_s=time.perf_counter() - tic, fit=report, obs=sha(path.read_bytes()), surrogate=surrogate.tolist()
        )
        summary["cases"][label] = case
        first = float(scale[3])
        y1, case["first"] = integrate(args, reference, state0, receipt, deck, label + "_first", first)
        second = proposal(first, base, y1, target, sigma)
        options = {"baseline": (1.0, base), "first": (first, y1)}
        if min(abs(second - x) for x in (1.0, first)) > 1e-8:
            y2, case["second"] = integrate(args, reference, state0, receipt, deck, label + "_second", second)
            options["second"] = (second, y2)
        losses = {k: float(np.sum(((v - target) / sigma) ** 2)) for k, (_, v) in options.items()}
        case["best"] = min(losses, key=losses.get)
        for key, (q, y) in options.items():
            scores.append(
                dict(
                    case=label,
                    arm=key,
                    scale=q,
                    chi2=losses[key],
                    chosen=key == case["best"],
                    max_abs_z=float(np.max(abs(y - target) / sigma)),
                )
            )
        print(label, losses, case["best"], flush=True)
        verify(digest_state(state0) == summary["start_state"], "restart mutated")
    with (args.output / "scores.csv").open("x", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    summary.update(
        cpu_s=time.process_time(), seconds=time.perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    save(args.output, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "packs", "output", "cache"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--observations", nargs="+", type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())
