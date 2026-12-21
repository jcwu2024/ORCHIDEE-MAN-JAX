"""Lightweight gates for the two distinct sources of additional training."""

from collections import Counter

import pytest

from research.monthly_coarse_graining import batch_fit as fit
from research.monthly_coarse_graining import batch_parents as parents


def test_grid_and_distinct_origins():
    assert len(parents.GRID) == len(set(parents.GRID)) == 24
    assert fit.bounds("core29", "more", 17, True) == (5, 10)
    assert fit.bounds("expanded", "extended", 17, True) == (0, 5)
    assert fit.bounds("expanded", "extended", 43, False) == (0, 1450)
    assert fit.bounds("core29", "more", 17, False) == (730, 1095)
    assert fit.bounds("expanded", "more", 71, False) == (1450, 2175)
    assert fit.sha(fit.PLAN.read_bytes()) == fit.PLAN_SHA


@pytest.mark.parametrize(
    "args",
    [
        ("expanded", "extended", 17, False),
        ("core29", "extended", 71, False),
        ("expanded", "more", 17, True),
        ("core29", "more", 43, True),
        ("core29", "short", 17, False),
        ("unknown", "more", 71, False),
        ("expanded", "more", 19, False),
        ("core29", "extended", 17, True),
    ],
)
def test_invalid_registrations(args):
    with pytest.raises(ValueError):
        fit.bounds(*args)


@pytest.mark.parametrize("count,per", [(29, 73), (58, 145)])
def test_five_epochs_continue_stream_and_keep_last_example(count, per):
    sites = [f"site{i}" for i in range(count)]
    orders = set()
    for seed in parents.SEEDS:
        old = parents.schedule(sites, seed, 10)
        tasks = parents.schedule(sites, seed, 15)
        assert tasks[: len(old)] == old
        assert len(tasks) == per * 15
        assert [n for _, n in tasks[: 5 * per]] != [n for _, n in tasks[len(old) :]]
        assert sum(len(keys) == 1 for _, keys in tasks) == (15 if count == 29 else 0)
        assert Counter(site for _, keys in tasks[len(old) :] for site, _ in keys) == Counter(dict.fromkeys(sites, 25))
        orders.add(parents.digest(tasks))
        saved = [i for i in range(len(old), len(tasks) + 1) if fit.keep(i, len(old), tasks)]
        assert set(range(10 * per, 16 * per, per)) <= set(saved)
        assert max(b - a for a, b in zip(saved, saved[1:])) <= 36
    assert len(orders) == 3


def test_duplicate_or_unregistered_tasks():
    with pytest.raises(ValueError):
        parents.schedule(["a"] * 29, 17, 10)
    with pytest.raises(ValueError):
        parents.schedule(list(map(str, range(29))), 17, 20)


def test_missing_or_changed_optimizer_is_detected(tmp_path):
    w, o = fit.window_fit.ck_files(730)
    (tmp_path / w).write_bytes(b"w")
    (tmp_path / o).write_bytes(b"o")
    ck = dict(file=w, optimizer=o, sha=fit.sha(b"w"), optimizer_sha=fit.sha(b"o"))
    record = dict(checkpoints={"730": ck})
    fit.check_files(tmp_path, record)
    (tmp_path / o).write_bytes(b"reset")
    with pytest.raises(ValueError, match="changed checkpoint"):
        fit.check_files(tmp_path, record)


def test_incomplete_checkpoint_cannot_be_resumed(tmp_path):
    metadata = dict(offset=730, expected_runtime={}, initial={"sha": "w", "optimizer_sha": "o"})
    record = dict(
        **metadata,
        physics=fit.replay.PHYSICS,
        precision="float64",
        backend="cpu",
        runtime={},
        completed=730,
        checkpoints={},
        history=[],
    )
    with pytest.raises(ValueError, match="checkpoint schedule"):
        fit.check_record(tmp_path, record, metadata, [None] * 1095)
    record.update(completed=766)
    with pytest.raises(ValueError, match="incomplete history"):
        fit.check_record(tmp_path, record, metadata, [None] * 1095)
