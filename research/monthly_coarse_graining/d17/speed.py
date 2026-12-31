"""Fixed work ledger and non-JAX replay checks for a disposable D17 benchmark."""

import json
import math

import numpy as np

from . import isolation, plan, route
from .split import require, sha

WORK = "2ec83a4e73a13f179bc4bad5372d8ca1ed8a977a5374fc477a2fe59e1e9d01a7"
PRIOR = "7d742617865a44b165420fb2da7ae93c89c3445894ae4868c88c3155594b08cd"
OLD_STEP = "98fdbc467e30552df10e9342dd40fbd4ac45a7cb5a4a72d9d41dc27644dccc0c"
EDGE = ("217.0-111.0", 1991)
CPU = [EDGE, ("311.0-121.0", 2001)]
CONFIGS = ("16-nested", "32-nested", "32-segment73", "64-nested")
RATE = 0.00015
TOL = 1e-8


def cases(old):
    raw = (old / "small.json").read_bytes()
    require(sha(raw) == PRIOR, "baseline manifest")
    prior = json.loads(raw)
    require([r["lr"] for r in prior["batch_rows"]] == [RATE, RATE], "baseline LR")
    fixed = [tuple(k) for r in prior["batch_rows"] for k in r["attempted"]]
    rest = [k for b in plan.order(plan.population(), 16, 0) for k in b if k not in fixed]
    keys = fixed + rest[:32]
    require(len(set(keys)) == len(keys) == 64 and EDGE in keys[:16] and set(keys) <= set(plan.population()), "sample")
    require(sha(route.encode(keys)) == WORK, "case order")
    return keys, prior


def memory_plan(build, stats, host_kib):
    """Conservative allowance in addition to XLA's compiled live buffer estimate."""
    temp, arguments, output = (int(build[k]) for k in ("temp", "argument", "output"))
    require(min(temp, arguments, output) > 0, "unreported compiled memory")
    limit = int(stats.get("bytes_limit", 0))
    current = int(stats.get("bytes_in_use", 0))
    # For the next batch keep one host read ahead and allow another two host copies.
    # On device include a temporary input copy, fragmentation and non-XLA activity.
    needed = current + math.ceil(1.15 * (temp + output + 2 * arguments)) + 1024**3
    host = 6 * arguments + 12 * 1024**3
    return dict(
        estimated_bytes=needed,
        limit=limit,
        current=current,
        host_required=host,
        host_available=1024 * host_kib,
        allow=0 < needed < limit and host < 1024 * host_kib,
    )


def timed(rows, wall_s):
    require(rows and wall_s > 0, "missing timing")
    count = sum(len(r["updated"]) for r in rows)
    n = sum(len(r["attempted"]) for r in rows)
    times = {k: sum(isolation.elapsed(r, k) for r in rows) for k in isolation.TIMES}
    times.update(
        read_s=sum(r["read_s"] for r in rows),
        wait_s=sum(r["wait_s"] for r in rows),
        first_wait_s=rows[0]["wait_s"],
        uncovered_s=sum(r["wait_s"] for r in rows[1:]),
    )
    require(all(np.isfinite(t) and t >= 0 for t in times.values()) and wall_s >= times["compute_s"] > 0, "timing")
    return dict(
        **times,
        batches=len(rows),
        attempted=n,
        updated=count,
        failed=n - count,
        warm_compute_s_per_batch=times["compute_s"] / len(rows),
        wall_s=wall_s,
        updated_per_compute_s=count / times["compute_s"],
        updated_per_wall_s=count / wall_s,
        accepted_edge=any(list(EDGE) in r["updated"] for r in rows),
    )


def maximum(x, y):
    a, b = np.asarray(x), np.asarray(y)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "array comparison")
    return float(np.max(np.abs(a - b), initial=0.0))


def rows_equal(left, right):
    for key in (
        "attempted",
        "readable",
        "supported",
        "updated",
        "teacher",
        "clock",
        "events",
        "reference",
        "accepted",
        "step",
        "lr",
    ):
        require(left[key] == right[key], "different " + key)
    names = ("prediction", "components", "loss", "initial_gradient", "gradient", "ledger", "step_l2")
    deltas = {k: maximum(left[k], right[k]) for k in names}
    require(max(deltas.values()) <= TOL, f"prediction or gradient norm changed {deltas}")
    return deltas


def gradient(first, row):
    """Recover the unscaled derivative only for a real step starting with zero moments."""
    require(row["accepted"] and row["step"] == 1 and row["lr"] == RATE and row["gradient"] > 0, "non-initial step")
    result = np.asarray(first) * (10.0 * max(1.0, row["gradient"]))
    require(abs(np.linalg.norm(result) - row["gradient"]) <= TOL * (1 + row["gradient"]), "gradient reconstruction")
    return result


def compare_steps(x, rx, y, ry):
    diffs = {k: maximum(x[k], y[k]) for k in ("weights", "first", "second", "step")}
    diffs["gradient_vector"] = maximum(gradient(x["first"], rx), gradient(y["first"], ry))
    require(max(diffs.values()) <= TOL, f"optimizer mismatch {diffs}")
    return diffs


def read_trial(home):
    raw = (home / "trial.json").read_bytes()
    require(sha(raw) == (home / "trial.sha256").read_text().strip(), "trial seal")
    r = json.loads(raw)
    require(r["pilot"] and r["updates_kept"] == 0 and r["status"] == "complete", "not a complete probe")
    data = (home / "proof.npz").read_bytes()
    require(sha(data) == r["proof"], "update seal")
    return r


def compare32(base, alternate):
    a, b = read_trial(base), read_trial(alternate)
    require((a["config"], b["config"]) == ("32-nested", "32-segment73"), "wrong schedules")
    for k in ("initial", "source", "work", "stats", "jax", "x64", "device", "code", "readers"):
        require(a[k] == b[k], k)
    require(a["work"] == WORK and a["timing"]["updated"] == b["timing"]["updated"] == 64, "incomplete workload")
    results = []
    with (
        np.load(base / "proof.npz", allow_pickle=False) as x,
        np.load(alternate / "proof.npz", allow_pickle=False) as y,
    ):
        for i, (rx, ry) in enumerate(zip(a["rows"], b["rows"], strict=True)):

            def item(z, index):
                return {k: z[f"{index}_{k}"] for k in ("weights", "first", "second", "step")}

            results.append({**rows_equal(rx, ry), **compare_steps(item(x, i), rx, item(y, i), ry)})
    require(len(results) == 2, "expected two batches")
    return results


def compare_work(homes):
    """Compare equal real membership, without claiming equal training after different batching."""
    records = [read_trial(p) for p in homes]
    original = records[0]
    require(original["config"] == "16-nested" and original["work"] == WORK, "B16 required")

    def gathered(rec, name):
        return [item for r in rec["rows"] for item in r[name]]

    differences = {}
    with np.load(homes[0] / "proof.npz", allow_pickle=False) as z:
        control = z["weighted_gradient"]
    for path, r in zip(homes, records, strict=True):
        require(
            r["timing"]["updated"] == 64 and sha(route.encode(gathered(r, "updated"))) == WORK, "changed membership"
        )
        for key in ("initial", "source", "work", "stats", "jax", "x64", "device", "code", "readers"):
            require(original[key] == r[key], "binding " + key)
        for key in ("teacher", "clock", "events", "reference"):
            require(gathered(r, key) == gathered(original, key), "discrete " + key)
        delta = {k: maximum(gathered(r, k), gathered(original, k)) for k in ("components", "prediction", "ledger")}
        with np.load(path / "proof.npz", allow_pickle=False) as z:
            delta["weighted_gradient"] = maximum(control, z["weighted_gradient"])
        require(max(delta.values()) <= TOL, f"equal-work mismatch {delta}")
        differences[r["config"]] = delta
    return differences
