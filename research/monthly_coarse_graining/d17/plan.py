"""D17 protocol. Monitoring a maximum of 50 epochs does not authorize a full run."""

from collections import Counter
from math import ceil

import numpy as np

from . import isolation, route, split
from .split import require, sha

SHUFFLE = 2026123101
MAX_EPOCHS = 50
LR = 3e-4


def population():
    return tuple((s, y) for s in sorted(split.groups()["train"]) for y in route.YEARS)


def order(keys, size, epoch):
    keys = tuple(sorted(map(tuple, keys)))
    require(1 <= size <= 64 and 0 <= epoch < MAX_EPOCHS and len(set(keys)) == len(keys) > 0, "batch/epoch/duplicate")
    require(set(keys) <= set(population()), "training only")
    rng = np.random.Generator(np.random.PCG64(SHUFFLE + epoch))
    rows = [keys[i] for i in rng.permutation(len(keys))]
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def describe(keys, size, epoch):
    blocks = order(keys, size, epoch)
    return dict(
        seed=SHUFFLE + epoch,
        planned=len(keys),
        batches=len(blocks),
        tail=len(blocks[-1]),
        digest=sha(route.encode(blocks)),
    )


def start():
    return dict(epoch=0, accepted=0, factor=1.0, stale=0, best=None, stop=False)


def rate(schedule, batches, accepted):
    warm = max(1, ceil(0.75 * batches))
    return LR * schedule["factor"] * min(1.0, (schedule["accepted"] + accepted + 1) / warm)


def station_score(metrics):
    """Equal parts living inventories and growth; normalize AGB/BGB separately."""
    return float(
        np.mean(
            [
                0.5 * metrics["mae_" + k] / stock
                + 0.25 * metrics["net5_mae_" + k] / five
                + 0.25 * metrics["late_net_abs_" + k] / late
                for k, stock, five, late in (("AGB", 15.0, 10.0, 15.0), ("BGB", 7.5, 5.0, 7.5))
            ]
        )
    )


def decide(schedule, accepted, result):
    """Compare all 67 slots. An epoch losing even one success cannot outrank a better-covered epoch."""
    require(result["count"] == 67 and len(result["failures"]) + result["passed"] == 67, "fixed denominator")
    old = schedule["best"]
    epoch = schedule["epoch"]
    score = result["score"]
    if score is not None:
        require(np.isfinite(score) and score >= 0 and result["passed"] > 0, "score")
    scores = result["station_scores"]
    allowed = set(split.groups()["validation"])
    require(
        set(scores).isdisjoint(result["failures"])
        and (set(scores) | set(result["failures"])) == allowed
        and len(scores) == result["passed"]
        and (not scores) == (score is None)
        and all(np.isfinite(v) and v >= 0 for v in scores.values()),
        "selection membership",
    )
    if scores:
        require(abs(float(np.mean(list(scores.values()))) - score) <= 1e-10 * (1 + score), "selection aggregation")
    improved = bool(accepted and scores and (old is None or result["passed"] > old["passed"]))
    if accepted and old is not None and result["passed"] == old["passed"] and score < old["score"]:
        # Changing which stations failed cannot win simply by trading a hard case for an easy one.
        common = sorted(scores.keys() & old["station_scores"].keys())
        improved = bool(common and sum(scores[k] - old["station_scores"][k] for k in common) < 0)
    best = dict(epoch=epoch, score=score, passed=result["passed"], station_scores=scores) if improved else old
    stale = 0 if improved else schedule["stale"] + 1
    factor = max(1 / 16, schedule["factor"] * (0.5 if stale and stale % 3 == 0 else 1))
    return dict(
        epoch=epoch + 1,
        accepted=schedule["accepted"] + accepted,
        factor=factor,
        stale=stale,
        best=best,
        stop=(stale >= 9 or not accepted or epoch + 1 >= MAX_EPOCHS),
    )


def progress(schedule, blocks, rows):
    """Audit attempted/readable/in-domain/forward-valid/updated windows and distinct stations."""
    require(len(rows) <= len(blocks), "cursor")
    seen = {stage: Counter() for stage in ("planned", "attempted", "readable", "supported", "valid", "updated")}
    accepted = failures = supported = rescued = 0
    for batch in blocks:
        seen["planned"].update(s for s, _ in batch)
    for i, row in enumerate(rows):
        require(row["attempted"] == [list(x) for x in blocks[i]], "order mismatch")
        prior = row["attempted"]
        for stage in list(seen)[1:]:
            current = row[stage]
            require(current == [k for k in prior if k in current], "bad subset " + stage)
            seen[stage].update(s for s, _ in current)
            prior = current
        if "policy" in row:
            require(row["lr"] == rate(schedule, len(blocks), accepted), "changed learning-rate cursor")
            missing = [k for k in row["readable"] if k not in row["supported"]]
            require(
                row["readable"] == row["attempted"] and missing == [v[:2] for v in row["unsupported"]],
                "unexplained coverage gap",
            )
            failures += isolation.confirm(row, failures, supported)
            supported += len(row["supported"])
            rescued += int("rejected" in row)
        elif row["accepted"]:
            # Historical r01-r09 evidence always rejected the entire batch.
            require(row["updated"] == row["supported"] and row["updated"], "partial commit")
        else:
            require(not row["updated"], "failed update counted")
        accepted += int(row["accepted"])
        require(row["step"] == schedule["accepted"] + accepted, "optimizer or cursor mismatch")
    metrics = dict(
        actual_updates=accepted,
        visited_batches=len(rows),
        counts={k: dict(stations=len(v), windows=sum(v.values())) for k, v in seen.items()},
        updates_by_site=dict(seen["updated"]),
    )
    if any("policy" in r for r in rows):
        require(all("policy" in r for r in rows), "mixed failure policies")
        metrics.update(isolated=failures, rescued_batches=rescued)
    return metrics


def pilot_next(schedule, accepted):
    # No model choice in a smoke test. Preserve the same optimizer and warm-up count.
    return dict(schedule, epoch=schedule["epoch"] + 1, accepted=schedule["accepted"] + accepted)
