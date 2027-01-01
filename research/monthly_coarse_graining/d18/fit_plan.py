"""D18-01 frozen site permutations, contiguous clocks, coverage and transaction checks."""

from collections import Counter

import numpy as np

from ..d17 import c_config, isolation, route, split
from ..d17.split import require, sha

SEED = 2027010101
EPOCHS = 3
BATCH = 32
LR = 2e-5
PINS = (
    "736b9299ba1edbbee827257d1a650020dce2380e005fd042fa7ad2b1b303d3b4",
    "abb8e0f170d46ab81a339520487b13a91ee64a1805dcf05e84024104299f6227",
    "25b9aceb85b670f1860c46fe1d6c37016056994e998b5a7ee339754204c6d2c4",
)


def sites(epoch):
    require(1 <= epoch <= EPOCHS, "authorized horizon")
    pool = sorted(split.groups()["train"])
    rng = np.random.Generator(np.random.PCG64(SEED + epoch - 1))
    seq = [pool[i] for i in rng.permutation(len(pool))]
    require(len(set(seq)) == len(seq) == 535 and sha(route.encode(seq)) == PINS[epoch - 1], "station permutation")
    return seq


def order(epoch, smoke=()):
    if smoke:
        require(epoch == 1 and len(set(smoke)) == len(smoke) == 2 and set(smoke) <= set(sites(1)), "test stations")
        return [[(k, y) for k in smoke] for y in route.YEARS]
    seq = sites(epoch)
    blocks = [[(s, y) for s in seq[i : i + BATCH]] for i in range(0, len(seq), BATCH) for y in route.YEARS]
    require(len(blocks) == 170 and len(blocks[-1]) == 23 and len({k for b in blocks for k in b}) == 5350, "schedule")
    return blocks


def verify_start(row, previous):
    keys = row["updated"]
    require(len(keys) == len(row["prediction"]) == len(row["reference"]) and keys, "annual outputs")
    first = keys[0][1]
    for k, values in [("model_start", "prediction"), ("teacher_start", "reference")]:
        now = np.asarray(row[k])
        require(now.shape == (len(keys), 2), "start geometry")
        if first == 1961:
            np.testing.assert_array_equal(now, 0.0)
        else:
            require(previous is not None, "missing prior segment")
            by_key = {
                s: v[-1] for (s, y), v in zip(previous["updated"], previous[values], strict=True) if y + 5 == first
            }
            np.testing.assert_allclose(now, [by_key[s] for s, _ in keys], rtol=1e-12, atol=1e-10)
    # Reconstruct both biomass terms independently of JAX, including the two
    # different origins on entry to segments 2–10.
    x, y = (np.asarray(row[k]) for k in ("prediction", "reference"))
    require(x.shape == y.shape == (len(keys), 5, 2), "year outputs")
    dx = np.diff(x, axis=1, prepend=np.asarray(row["model_start"])[:, None, :])
    dy = np.diff(y, axis=1, prepend=np.asarray(row["teacher_start"])[:, None, :])
    for j, z, names in [(3, x - y, ("AGB", "BGB")), (4, dx - dy, ("dAGB", "dBGB"))]:
        a = z / [c_config.SCALE[n] for n in names]
        value = (a * a / (1 + np.sqrt(1 + a * a))).mean((1, 2))
        np.testing.assert_allclose(value, np.asarray(row["components"])[:, j], rtol=1e-10, atol=1e-12)


def verify_epoch(binding, epoch, rows):
    blocks = order(epoch, binding["smoke"])
    active = []
    failed = 0
    seen = 0
    updated = Counter()
    absent = []
    require(len(rows) <= len(blocks), "cursor overflow")
    for i, r in enumerate(rows):
        full = list(map(list, blocks[i]))
        if i % 10 == 0:
            active = [s for s, _ in full]
        keys = [k for k in full if k[0] in active]
        require(
            r["attempted"] == r["readable"] == full
            and not r["unsupported"]
            and r["supported"] == keys
            and r["unavailable"] == [k for k in full if k not in keys]
            and len(r["teacher"]) == len(full)
            and r["lr"] == LR
            and r["step"] == (epoch - 1) * 170 + i + 1
            and r["accepted"],
            "wrong coverage, rate or optimizer step",
        )
        failed += isolation.confirm(r, failed, seen)
        seen += len(keys)
        active = [s for s, _ in r["updated"]]
        updated.update(active)
        absent += r["unavailable"]
        require(
            r["gradient"] > 0
            and r["step_l2"] > 0
            and r["gradient_finite"] == 357857
            and np.isfinite(r["gradient"])
            and np.max(r["ledger"]) < 1e-8,
            "unsafe published step",
        )
        require(r["enter"] == (None if not i % 10 else rows[i - 1]["exit"]), "own state chain")
        require(r["exit"] and (not i or r["before"] == rows[i - 1]["after"]), "Adam or carry continuity")
        verify_start(r, rows[i - 1] if i % 10 else None)
    loss = c_config.grouped(rows)
    planned = sum(map(len, blocks))
    attempted = sum(len(b) for b in blocks[: len(rows)])
    require(sum(updated.values()) == loss["windows"] == attempted - failed - len(absent), "exposure accounting")
    return dict(
        epoch=epoch,
        steps=len(rows),
        next_step=(epoch - 1) * 170 + len(rows) + 1,
        planned=planned,
        attempted=attempted,
        readable=attempted,
        eligible=seen,
        used=loss["windows"],
        updated_sites=len(updated),
        complete_sites=sum(c == 10 for c in updated.values()),
        updated_by_site=dict(updated),
        isolated=failed,
        unavailable=absent,
        loss=loss,
        clipped=sum(r["gradient"] > 1 for r in rows),
        peak=max((r["gradient"] for r in rows), default=None),
        max_ledger=max((float(np.max(r["ledger"])) for r in rows), default=None),
        train_clock=sum(r["wall_s"] for r in rows),
        wait_s=sum(r["wait_s"] for r in rows),
        read_s=sum(r["read_s"] for r in rows),
        compute_s=sum(isolation.elapsed(r, "compute_s") for r in rows),
    )
