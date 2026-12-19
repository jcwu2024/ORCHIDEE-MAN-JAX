import json
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import pilot_review as review


def history():
    sites = [str(s) for s in range(29)]
    roster = {"rows": [dict(site=s, status="admitted") for s in sites]}
    schedule = list(review.shared_fit.steps(SimpleNamespace(rows=sites), 4, 17, 2))
    history = [
        dict(
            step=i, epoch=epoch, loss=0.5, examples=[dict(key=key, loss=0.5, stats=[0.0] * 8 + [1, 0]) for key in keys]
        )
        for i, (epoch, keys) in enumerate(schedule, 1)
    ]
    return dict(
        epochs=4,
        completed=292,
        history=history,
        summary=[str(i) for i in range(10)],
        contract={"schedule": review.sha(json.dumps(schedule).encode())},
    ), roster


def test_matched_replays_check_every_ordered_entry():
    r, roster = history()
    got = review.budget(r, roster, enforce=True)
    assert got["examples"] == 580 and got["event_totals"]["8"] == 580 and got["balance_passed"]
    r["history"][19]["examples"].reverse()
    with pytest.raises(ValueError, match="site/arm order"):
        review.budget(r, roster, enforce=True)


def test_failed_historical_accounting_is_explicit_and_cannot_pass_a_new_study():
    r, roster = history()
    r["history"][3]["examples"][0]["stats"][7] = 1.0e-8
    got = review.budget(r, roster, enforce=False)
    assert not got["balance_passed"] and got["balance_failures"][0]["step"] == 4
    with pytest.raises(ValueError, match="live carbon gate"):
        review.budget(r, roster, enforce=True)


def test_no_paired_success_is_not_a_zero_error():
    x = {"sites": {"a": {"status": "ok"}, "b": {"status": "physical_failed"}}}
    y = {"sites": {"a": {"status": "model_failed"}, "b": {"status": "physical_failed"}}}
    assert review.common_scores({"x": x, "y": y}) == {"sites": [], "by_model": {}}
