"""Check every reported update and the terminal Adam state for the two memory options."""

import argparse
import json
from pathlib import Path

import numpy as np

from .delivery_capture import sha, verify
from .fit_water import scripts


def read(path, remat):
    raw = (path / "run.json").read_bytes()
    r = json.loads(raw)
    verify(r["remat"] is remat and r["backend"] == "cpu" and r["precision"] == "float64", "mode")
    verify(r["scripts"] == scripts(tuple(r["scripts"])), "source version")
    series = np.array([row["stats"] for row in r["rows"]])
    verify(series.shape == (r["repeats"], 7) and np.isfinite(series).all(), "statistics")
    verify(np.all(series[:, 1] > 0) and np.all(series[:, 5] < 1e-8) and not np.any(series[:, 6]), "training")
    np.testing.assert_allclose(r["median_s"], np.median([t["wall_s"] for t in r["rows"]]))
    np.testing.assert_allclose(r["mean_cpu_s"], np.mean([t["cpu_s"] for t in r["rows"]]))
    weights = path / "step_check.npz"
    verify(sha(weights.read_bytes()) == r["step_sha"], "state digest")
    with np.load(weights, allow_pickle=False) as packed:
        leaves = [packed[f"arr_{i}"] for i in range(len(packed.files))]
    receipt = {k: r[k] for k in ("step_sha", "compile_s", "warm_s", "median_s", "mean_cpu_s", "temp_bytes", "peak_mib")}
    return r, series, leaves, dict(receipt, run=sha(raw))


def state_error(a, b, repeats):
    """Optax chain of clip + Adam. Check the counter, both moments and all parameters."""
    n = (len(a) - 1) // 3
    verify(n > 0 and len(a) == len(b) == n * 3 + 1, "optimizer layout")
    for leaves in (a, b):
        count = leaves[n]
        verify(count.shape == () and count.dtype.kind in "iu" and count == repeats, "Adam steps")
    gaps = []
    for x, y in zip(a, b, strict=True):
        verify(x.shape == y.shape and x.dtype == y.dtype, "array layout")
        verify(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite state")
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-10)
        gaps.append(float(np.max(np.abs(x - y))))
    return dict(parameter_max=max(gaps[:n]), moment_max=max(gaps[n + 1 :]), parameter_arrays=n)


def summarize(folder, prefix):
    a, u, x, f = read(folder / (prefix + "full"), False)
    b, v, y, r = read(folder / (prefix + "remat"), True)
    for key in (
        "inputs",
        "scripts",
        "environment",
        "audit",
        "arm",
        "seed",
        "cpu",
        "physics",
        "python",
        "jax",
        "optax",
        "numpy",
        "lengths",
        "days",
        "block_days",
        "repeats",
    ):
        verify(a[key] == b[key], key)
    verify(a["lengths"] == ([84, 7] if prefix else [365]), "day schedule")
    np.testing.assert_allclose(u, v, rtol=1e-9, atol=1e-10)
    return dict(
        full=f,
        remat=r,
        **state_error(x, y, a["repeats"]),
        days=a["days"],
        lengths=a["lengths"],
        block_days=a["block_days"],
        stats_max=np.max(np.abs(u - v), axis=0).tolist(),
        initial_loss=float(u[0, 0]),
        last_preupdate_loss=float(u[-1, 0]),
        inputs=a["inputs"],
        replay=a["audit"]["replay"] if a["audit"] else None,
    )


def run(folder):
    annual, shorter = (summarize(folder, prefix) for prefix in ("", "prefix-"))
    spec = json.loads((folder / "full/run.json").read_bytes())
    short = json.loads((folder / "prefix-full/run.json").read_bytes())
    keys = (
        "git",
        "physics",
        "scripts",
        "arm",
        "seed",
        "repeats",
        "cpu",
        "platform",
        "environment",
        "jax",
        "numpy",
        "optax",
    )
    contract = {k: spec[k] for k in keys}
    verify(all(short[k] == v for k, v in contract.items()), "common timing protocol")
    capture = (folder / "109-boundary/run.json").read_bytes()
    verify(sha(capture) == annual["inputs"]["capture"], "capture")
    info = json.loads(capture)
    verify(info["script"] == contract["scripts"]["stage_capture"] and info["physics"] == contract["physics"], "teacher")
    verify(shorter["inputs"][0]["frames"] == annual["inputs"]["prefix"], "same 101 days")
    return dict(
        contract=contract,
        capture={k: info[k] for k in ("head", "daily", "fields", "matched_fields", "wall_s", "cpu_s", "peak_mib")},
        annual=annual,
        shorter=shorter,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.folder)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
