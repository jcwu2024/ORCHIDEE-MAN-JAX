"""Failure denominators and comparison groups must survive table publication."""

import numpy as np
import pytest

from research.monthly_coarse_graining import large_results as res


def station(value):
    target = np.ones((50, 6))
    r = res.score.yearly(target + value, target, np.ones((50, 4))) if value is not None else None
    call = dict(
        status="ok" if r else "failed",
        negative_days=0 if r else None,
        closure={"live_gC": 0} if r else None,
        first_failure_clock=None if r else 48,
        reason="OK" if r else "bad plant",
    )
    item = dict(calls=dict(full=call), outcome=r, response=None)
    return dict(physical="fixed", target=target, modes=dict(strict=item, signed=item), entrance_max_abs=0.0)


def test_denominators_and_coverage_in_printed_rows(monkeypatch):
    roster = {s: dict(last=1995 if s != "d" else 1966) for s in "abcde"}
    monkeypatch.setattr(res.release, "candidates", lambda k: {"P1": "ab", "P2": "abcd", "P3": "abcde"}[k])
    models = {k: {s: station(1 + i) for s in roster} for i, k in enumerate(res.MODELS)}
    models["P3-wide"]["c"] = station(None)
    rows = res.comparison(models, roster)
    assert all(res._table(v).endswith("\n") for v in rows.values())
    w = [
        r
        for r in rows["PAIRS"]
        if r["mode"] == "strict"
        and r["group"] == "long"
        and r["after_model"] == "P3-wide"
        and r["period"] == "late"
        and r["metric"] == "mae_AGB"
    ][0]
    assert w["before_model"] == "P3-m48"
    assert w["total"] == 4 and w["paired"] == 3 and w["lost"] == "c"
    assert not w["stable_stocks"]
    common = [r for r in rows["MEANS"] if r["group"] == "long_four"]
    assert common and all(r["total"] == r["ok"] == 3 for r in common)
    assert all(r["train_end"] is None for r in rows["SITES"] if r["model"] == "P1-m48" and r["site"] in "cde")
    assert rows["PROBES"][0]["attempted"] == 3 and rows["PROBES"][0]["complete"] == 0
    assert not list(res.pairs({"P1-m48": models["P1-m48"]}, {}))
    models["P3-lstm"]["a"]["physical"] = "edited"
    with pytest.raises(ValueError, match="unmatched"):
        res.comparison(models, roster)


def test_real_response_schema_and_ties():
    def daily(x):
        return np.tile(np.array([10.0, 5.0, 50.0, 40.0, 3.0, 2.0]) * x, (2190, 1))

    actual = {k: daily(q) for k, q in zip(res.ref.ARMS, (1.0, 0.95, 1.05), strict=True)}
    trial = {k: daily(1.0) for k in res.ref.ARMS}
    both = res.evaluation.ev.prior.response(actual, actual)
    ties = res.evaluation.ev.prior.response(actual, trial)
    row = dict(modes=dict(strict=dict(response=both), signed=dict(response=ties)))
    m = {"P3-m48": {res.ref.SITES[0]: row}}
    counts, choices, signals = res.responses(m)
    assert counts[0]["correct"] == 2 and counts[0]["nominal"] == 1 and counts[0]["false_moves"] == 0
    assert counts[2]["changed_ties"] == 2 and counts[2]["correct"] == 0
    assert len(choices) == 10 and len(signals) == 24
    for records in (counts, choices, signals):
        assert res._table(records).count("\n") == len(records) + 1
