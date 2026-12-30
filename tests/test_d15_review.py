"""Replay safeguards. Only small ordinary arrays and tables, no model import on a device."""

import io

import numpy as np
import pytest

from research.monthly_coarse_graining import d15_archive as archive
from research.monthly_coarse_graining import d15_panel as panel


def fake_state(steps=3, schedule=None):
    params = [np.ones(1) for _ in range(28)] + [np.ones(80616 - 28)]
    leaves = [*params, np.int32(steps), *params, *params]
    if schedule is not None:
        leaves.append(np.int32(schedule))
    raw = io.BytesIO()
    np.savez_compressed(raw, **{f"leaf{i}": a for i, a in enumerate(leaves)})
    return raw.getvalue()


def test_adam_and_schedule_must_agree():
    p = archive.state(fake_state(), 3, "P")
    a = archive.state(fake_state(schedule=3), 3, "A")
    assert p["weights"] == a["weights"] and p["leaves"] == 88 and a["leaves"] == 89
    for broken in (fake_state(), fake_state(steps=2, schedule=3), fake_state(schedule=2)):
        with pytest.raises(ValueError):
            archive.state(broken, 3, "A")


def test_comparison_uses_same_sites_and_each_seed_once():
    def metrics(score):
        return dict.fromkeys(panel.score.FIELDS, score)

    values = {
        "seed_1": {"x": metrics(3), "y": metrics(7), "absent": metrics(100)},
        "seed_2": {"x": metrics(4), "y": metrics(8)},
        "candidate": {"x": metrics(2), "y": metrics(9)},
    }
    rows = panel.paired(values, ("seed_1", "seed_2"), ("candidate",), {"x", "y"}, {})
    row = next(rows)
    assert row["n"] == 2 and row["improved"] == 1
    assert row["candidate"] == row["baseline"] == 5.5 and row["delta"] == 0
    assert row["min_gain_without_one"] == -1.5 and row["max_gain_without_one"] == 1.5


def test_only_closed_groups_are_addressable():
    assert archive.paths("P1") == [archive.RUN + "P1"]
    assert archive.paths("A15") == [archive.RUN + "A15"]
    for key in ("../P1", "F1", "J", "A0", "A16", "A1/../A2"):
        with pytest.raises(ValueError):
            archive.command(key)
