"""Explanatory decomposition of fixed choices, with no trained artifacts or teacher access."""

from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import response_choices as choice
from research.monthly_coarse_graining import seed_channels as channels


def example():
    x = np.zeros(78)
    physical = {k: x.copy() for k in choice.ARMS}
    physical["mixed_lo"][[0, 38]] = -0.01
    physical["mixed_lo"][76:] = 0.25
    physical["mixed_hi"] = -physical["mixed_lo"]
    return physical


def decode(p, h, target):
    selected, values = choice.separate(p, h, target)
    selected["own_future_delta"] = choice.change_in_physics(p, target, selected["own"])
    return channels.decision(p, h, target, selected, values)


def test_no_offset_physical_identity_all_truths_and_years():
    p = example()
    for target in choice.ARMS:
        record, rows = decode(p, p, target)
        assert record["own"] == record["shared"] == target
        assert not record["wrong"] and record["future_worse"] is False
        assert all(record[c] is None for c in channels.CHANNELS)
        assert len(rows) == 8
        for row in rows:
            assert row["baseline_term"] == pytest.approx(0)
            assert row["response_term"] == pytest.approx(0)
            assert row["physical_change"] == pytest.approx(row["own_change"])
    fields = channels.contributions(p, p, "base", "mixed_lo")
    assert [r["physical_change"] for r in fields.values()] == pytest.approx([0.5] * 4)


def test_an_offset_can_overrule_the_other_channels():
    p = example()
    h = deepcopy(p)
    for x in h.values():
        x[0] += 0.04
        x[38] += 0.01
    record, rows = decode(p, h, "base")
    assert record["own"] == "mixed_lo" and record["shared"] == "base" and record["future_worse"]
    assert [record[k] for k in channels.CHANNELS] == pytest.approx([3.5 / 4, 0.5 / 4, 0, 0])
    assert [r["baseline_term"] for r in rows if r["competitor"] == "mixed_lo"] == pytest.approx([-4, -1, 0, 0])
    assert all(abs(r["response_term"]) < 1e-12 for r in rows)


def test_wrong_response_persists_under_common_residual():
    p = example()
    h = dict(base=p["base"], mixed_lo=p["mixed_hi"], mixed_hi=p["mixed_lo"])
    record, rows = decode(p, h, "mixed_lo")
    assert record["own"] == record["shared"] == "mixed_hi"
    assert all(r["baseline_term"] == 0 for r in rows)
    assert all(r["response_term"] < 0 for r in rows if r["competitor"] == "mixed_hi")
    assert sum(record[k] for k in channels.CHANNELS) == pytest.approx(1)


def test_incomplete_repeats_and_ties_are_retained():
    p = example()
    tied, _ = decode(p, dict.fromkeys(choice.ARMS, p["base"]), "mixed_hi")
    assert tied["own"] == "tie" and tied["future_worse"] is None
    correct, _ = decode(p, p, "mixed_hi")
    panel = [
        dict(family=f, task=t, seed=s, backend="signed", site="s", status="ok", target="mixed_hi", **correct)
        for f, t, s in channels.GRID
        if t == "core29"
    ]
    panel[0].update(tied)
    panel[1].update(status="model_failed")
    (summary,) = channels.by_site(panel)
    assert (summary["planned"], summary["complete"], summary["tie"], summary["correct"], summary["wrong"]) == (
        12,
        11,
        1,
        10,
        0,
    )
    assert summary["GPP_share"] is None
    with pytest.raises(ValueError, match="duplicated"):
        list(channels.by_site(panel[1:] + [panel[1]]))


def test_reject_bad_vector_and_disagreement_with_sealed_tables():
    p = example()
    selected, values = choice.separate(p, p, "base")
    with pytest.raises(ValueError, match="configuration"):
        channels.decision(p, p, "base", {**selected, "own": "mixed_lo"}, values)
    values["base"]["response_term"] = 0.05
    with pytest.raises(AssertionError):
        channels.decision(p, p, "base", selected, values)
    p["base"][0] = np.nan
    with pytest.raises(ValueError, match="vector"):
        channels.contributions(p, p, "base", "mixed_lo")


def test_multiple_channels_with_nonzero_residual_match_direct_scores():
    rng = np.random.default_rng(13)
    p = {k: rng.normal(3, 1, 78) for k in choice.ARMS}
    h = {k: rng.normal(3, 1, 78) for k in choice.ARMS}
    for target in choice.ARMS:
        _, rows = decode(p, h, target)
        assert len(rows) == 8
        for k in set(choice.ARMS) - {target}:
            sigma = choice.daily_inverse.normalize(p[target])
            expected = 0.5 * (((h[k] - p[target]) / sigma) ** 2 - ((h[target] - p[target]) / sigma) ** 2)
            vals = [r["own_change"] for r in rows if r["competitor"] == k]
            assert vals == pytest.approx([expected.reshape(3, 26)[:, s].sum() for s in channels.CHANNELS.values()])
