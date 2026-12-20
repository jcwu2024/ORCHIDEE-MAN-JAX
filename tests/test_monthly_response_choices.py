"""Separate a wrong fixed-step preference into baseline and response effects."""

import numpy as np
import pytest

from research.monthly_coarse_graining import response_choices as r


def observations(before, low, high):
    return {k: np.full(78, y, dtype=float) for k, y in zip(r.ARMS, [before, low, high], strict=True)}


def test_zero_change_identity_and_no_physical_effect():
    y = observations(1, 0.5, 1.5)
    rows, terms = r.evaluate(y, y, y)
    assert all(v["physical"] == v["own"] == v["shared"] == v["target"] for v in rows)
    assert rows[0]["own_fit_delta"] == rows[0]["own_future_delta"] == 0
    assert all(v["baseline_term"] == v["response_term"] == 0 for v in terms)
    assert all(v["own_future_delta"] < 0 for v in rows[1:])


def test_constant_offset_causes_false_update_despite_exact_response():
    p = observations(1, 0.5, 1.5)
    h = observations(1.5, 1, 2)
    picks, terms = r.separate(p, h, "base")
    assert picks == dict(physical="base", shared="base", own="mixed_lo")
    assert all(v["response_term"] == 0 for v in terms.values())
    lo = terms["mixed_lo"]
    assert lo["baseline_term"] < 0 < lo["physical_change"]
    assert lo["own_change"] < 0


def test_reversed_response_persists_under_identical_nonzero_residual():
    p = observations(1, 0.5, 1.5)
    h = observations(1, 1.5, 0.5)
    picks, terms = r.separate(p, h, "mixed_lo")
    assert picks["own"] == picks["shared"] == "mixed_hi"
    assert all(v["baseline_term"] == 0 for v in terms.values())
    assert terms["mixed_hi"]["response_term"] < 0
    assert r.change_in_physics(p, "mixed_lo", picks["own"]) > 0


def test_ties_and_future_values_do_not_drive_the_selection():
    p = observations(1, 0.5, 1.5)
    h = observations(1, 1, 1)
    picked, _ = r.evaluate(p, observations(200, 3, 1), h)
    assert all(v["own"] == v["shared"] == "tie" and v["own_future_delta"] is None for v in picked)
    a, _ = r.evaluate(p, p, p)
    b, _ = r.evaluate(p, observations(0, 3, 40), p)
    assert [v["own"] for v in a] == [v["own"] for v in b]
    assert a[1]["own_future_delta"] != b[1]["own_future_delta"]


def test_record_shape_and_counting():
    p = observations(1, 0.5, 1.5)
    rows, _ = r.evaluate(p, p, observations(1.5, 1, 2))
    statuses = []
    choices = []
    for backend in ("strict", "signed"):
        for i in range(8):
            fields = dict(model="comparison", backend=backend, site=str(i))
            statuses.append(dict(**fields, status="physical_failed" if i == 7 else "ok"))
            if i < 7:
                choices.extend(dict(**fields, **v) for v in rows)
    report = r.counts(choices, statuses)
    assert len(report) == 8
    assert report[0]["correct"] == 0 and report[0]["future_worse"] == 7
    assert report[1]["correct"] == 7
    assert report[3]["n"] == report[3]["correct"] == 14
    with pytest.raises(ValueError):
        r.counts(choices[:-2], statuses)
