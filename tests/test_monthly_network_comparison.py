"""Exploratory diagnostics preserve abstentions and can never change a registered decision."""

from copy import deepcopy

import pytest

from research.monthly_coarse_graining import network_comparison as study


def rows():
    arms = study.response_choices.ARMS
    base = "base"
    a, b = (k for k in arms if k != base)
    records = []
    for site, picks in (
        ("a", [(a, base), (a, a), (base, b)]),
        ("b", [(base, base), (a, base), (a, a)]),
        ("c", [(base, base), ("tie", a), (base, "tie")]),
    ):
        for target, (own, shared) in zip((base, a, b), picks, strict=True):
            records.append(
                dict(
                    model="test",
                    backend="strict",
                    site=site,
                    target=target,
                    own=own,
                    shared=shared,
                    own_future_delta=None if own == "tie" else 0,
                    shared_future_delta=None if shared == "tie" else 0,
                )
            )
    status = [
        dict(
            model="test",
            backend=backend,
            status="ok" if i < 3 and backend == "strict" else "physical_failed" if i == 7 else "model_failed",
        )
        for backend in study.BACKENDS
        for i in range(8)
    ]
    return records, study.response_choices.counts(records, status)


def test_discrete_configuration_choices_keep_ties_and_wrong_moves():
    records, counts = rows()
    result = study.attribution(records, "test", "strict", counts)
    assert result["moved_at_base"] == 1 and result["correct_at_base"] == 2
    assert result["chosen_true"] == 2 and result["changed_n"] == 6 and result["other_move"] == 1
    assert result["only_own"] == result["only_shared"] == result["both_correct"] == result["both_wrong"] == 1
    assert result["either_tied"] == 2
    assert study.attribution(records, "test", "signed", counts)["changed_n"] == 0


def test_missing_options_and_modified_counts_refused():
    records, counts = rows()
    with pytest.raises(ValueError, match="incomplete"):
        study.attribution(records[:-1], "test", "strict", counts)
    counts[0]["correct"] += 1
    with pytest.raises(ValueError, match="count mismatch"):
        study.attribution(records, "test", "strict", counts)


def test_raw_endpoint_errors_preserve_sign_and_failure_slots():
    output = study.endpoint_fields(dict(status="failed"))
    assert output["AGB_error"] is output["BGB_error"] is None
    p = dict(
        first_year=1987,
        last_year=2010,
        days=8760,
        T=0.2,
        zero=dict(mismatches=10),
        physical=dict(AGB=90.0, BGB=30.0),
        predicted=dict(AGB=80.0, BGB=35.0),
        stock_end_error=dict(AGB=-10.0, BGB=5.0),
    )
    item = dict(status="ok", periods=dict(future24=p))
    values = study.endpoint_fields(item)
    assert values["AGB_error"] == -10 and values["BGB_error"] == 5
    p["stock_end_error"]["AGB"] = 10.0
    with pytest.raises(ValueError, match="stock error"):
        study.endpoint_fields(item)


def test_clock_criterion_only_when_registered_and_no_new_decision():
    a = {"a": 0.4}
    earlier = study.window_analysis.paired(a, a)
    metrics = {k: earlier for k in study.window_analysis.MEASURES}
    item = dict(
        dev=dict(metrics=metrics, directions=dict(eligible=0, before=0, after=0, errors=[])),
        long=dict(periods=dict(future24=earlier)),
        decision=study.window_analysis.decision(metrics),
    )
    pair = dict(
        reference="a", candidate="b", requires_time=False, backend_agreement=True, strict=item, signed=deepcopy(item)
    )
    report = dict(comparisons={"test": pair})
    checks = study.decision_rows("m48", report)
    assert len(checks) == 2 and all(not r["eligible"] and not r["time_required"] and r["T_n"] == 1 for r in checks)
    pair["requires_time"] = True
    with pytest.raises(ValueError, match="decision replay"):
        study.decision_rows("m48", report)
