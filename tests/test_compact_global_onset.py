"""Guard direct observations against station, clock and sign mix-ups."""

import numpy as np
import pytest

from research.compact_physics.global_validation import history, onset


def test_scope_excludes_sealed_roles_controls_and_other_clocks():
    source = dict(
        year="1964",
        site="193.0-079.0",
        training_authorized="0",
        role="train",
        physics=history.TREE,
        origin="own C108 historical cold trajectory from 1961, no intervention",
        purpose="physical diagnostic only",
        interval_sec="1800",
        kfirst="52561",
        klast="70080",
        daily_days="365",
    )
    assert onset.authorize(source, source["site"]) == 1964
    for change in (dict(role="test"), dict(physics="other"), dict(kfirst="52562"), dict(origin="replay")):
        with pytest.raises(ValueError):
            onset.authorize({**source, **change}, source["site"])


def flux(gpp):
    x = np.array(gpp, dtype=float)
    # Synthetic fluxes for checking sign and closure logic.
    mr = np.where(x > 0, 0.5, 0)
    return np.column_stack((x, x - mr, mr, x * 0))


def test_zero_vs_positive_and_count_changes_are_distinct():
    c = flux([1e-11, 0, -1e-7, 1, 0])
    f = flux([0, 1, 0, 1, 2])
    old = flux([1, 1, 0, 0, 0])
    a, b = np.array([1, 0, 1, 4, 2]), np.array([0, 2, 0, 8, 1])
    r, split, previous = onset.summarize(np.arange(5), (a, b), c, f, old)
    assert r["first_cf"] == r["first_split"] == 1
    assert (r["split"], r["zero_mismatch"], r["negative"]) == (3, 4, 1)
    assert (r["shared"], r["compact_only"], r["historical_only"]) == (2, 1, 1)
    assert (r["count_changed"], r["gate_changed"], r["split_and_gate"]) == (5, 3, 2)
    # Both the negative day and the last zero day have positive slot counts.
    assert r["c_gate_other"] == 2 and not r["f_gate_other"]
    assert split.tolist() == [True, True, False, False, True]
    assert previous.tolist() == [True, False, False, True, True]
    assert abs(r["abs_npp"] - r["split_abs_npp"] - r["remaining_abs_npp"]) < 1e-12
    old[1, 1] += 1e-5
    with pytest.raises(ValueError, match="NPP"):
        onset.summarize(np.arange(5), (a, b), c, f, old)


def test_zero_change_and_root_support_differ_from_weight_change():
    day = 48 * np.arange(1, 366)
    roots = np.full((365, 11), 1.0 / 11)
    d = dict(clock=day, count=np.ones(365), roots=roots, water=roots)
    data = np.column_stack((flux(np.ones(365)), np.ones((365, 2))))
    f = dict(**d, old=data[:, :4], f=data, reserve=np.zeros(365))
    c = dict(**d, c=data)
    stats, rows = onset.detail("dummy", 1961, c, f)
    assert len(rows) == 365
    assert stats["first_cf"] is None and stats["abs_npp"] == 0 and stats["gate_changed"] == 0
    c["roots"] = roots.copy()
    c["roots"][0, :2] += (0.001, -0.001)
    stats, _ = onset.detail("dummy", 1961, c, f)
    assert stats["max_root_gap"] > 0 and stats["root_set_days"] == 0
    c["clock"] = day + 1
    with pytest.raises(AssertionError):
        onset.detail("dummy", 1961, c, f)
