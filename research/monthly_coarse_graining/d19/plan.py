"""One pre-registered D19 schedule, with the D18 continuous-state gates."""

from collections import Counter

import numpy as np

from ..d17 import c_config, isolation, route, split
from ..d17.split import require, sha
from ..d18.fit_plan import verify_start
from . import spec

SEED = 2027010201
EPOCHS = 4
BATCH = 32
PINS = (
    "fb1bd5f56c8f6bdeb988f45f8c8192a83b345eae9d33d42ef416c6259a24feb1",
    "aeb7c744928fb8593862c659acc0998c0152caaf14c94ae1ba0b981902fae069",
    "2160d12f7488e199be26c320551c4ef2235b0881268548ede66c4b0af556531e",
    "ba7c92a81f474b606470c2b2fc43f0d21a6bedb17b9e8034a65a1d1493ebb608",
)
require(spec.PILOT["shuffle_seeds"] == list(range(SEED, SEED + 4)) and spec.PILOT["epochs_max"] == EPOCHS, "schedule")


def sites(epoch):
    require(1 <= epoch <= EPOCHS, "authorized horizon")
    pool = sorted(split.groups()["train"])
    rng = np.random.Generator(np.random.PCG64(SEED + epoch - 1))
    seq = [pool[i] for i in rng.permutation(len(pool))]
    require(len(set(seq)) == len(seq) == 535 and sha(route.encode(seq)) == PINS[epoch - 1], "station permutation")
    return seq


def order(epoch, smoke=()):
    if smoke:
        require(epoch == 1 and tuple(smoke) == spec.CASES and set(smoke) <= set(sites(1)), "test stations")
        return [[(k, y) for k in smoke] for y in route.YEARS]
    seq = sites(epoch)
    blocks = [[(s, y) for s in seq[i : i + BATCH]] for i in range(0, len(seq), BATCH) for y in route.YEARS]
    require(len(blocks) == 170 and len(blocks[-1]) == 23 and len({k for b in blocks for k in b}) == 5350, "schedule")
    return blocks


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
            and r["lr"] == spec.rates(r["step"])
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
            and r["gradient_finite"] == spec.WIDTH
            and np.isfinite(r["gradient"])
            and np.max(r["ledger"]) < 1e-8,
            "unsafe published step",
        )
        require(r["enter"] == (None if not i % 10 else rows[i - 1]["exit"]), "own state chain")
        require(r["exit"] and (not i or r["before"] == rows[i - 1]["after"]), "Adam or carry continuity")
        verify_start(r, rows[i - 1] if i % 10 else None)
        terms, raw, lai = (np.asarray(r[key]) for key in ("subterms", "mae", "annual_lai"))
        require(
            terms.shape == raw.shape == (r["effective"], 26)
            and lai.shape == (r["effective"], 5, 2)
            and all(np.isfinite(a).all() and a.min() >= 0 for a in (terms, raw, lai)),
            "detailed terms",
        )
        recomposed = np.column_stack(
            [terms[:, i:j].mean(1) for i, j in ((0, 7), (7, 18), (18, 22), (22, 24), (24, 26))]
        )
        np.testing.assert_allclose(recomposed, r["components"], rtol=1e-10, atol=1e-12)
        sd = spec.SIGMA[i % 10]
        z = (np.log1p(lai[:, :, 0]) - np.log1p(lai[:, :, 1])) / sd
        np.testing.assert_allclose(terms[:, 6], (z * z / (1 + np.hypot(z, 1))).mean(1), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(r["grad_parts"]), r["gradient"], rtol=1e-10, atol=1e-12)
    loss = c_config.grouped(rows)
    loss["design"] = spec.PIN
    loss["weighted"] = [x * 0.2 if x is not None else None for x in loss["means"].values()]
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
