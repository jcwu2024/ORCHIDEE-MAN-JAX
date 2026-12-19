import csv

import numpy as np
import pytest

from research.monthly_coarse_graining import forward_stats as audit


def test_unavailable_requires_original_reason_and_status():
    missing = dict(reason="cold", stage="six_year_failed")
    assert not audit.available(dict(status="unavailable", **missing), missing)
    with pytest.raises(ValueError):
        audit.available(dict(status="unavailable", **missing), None)
    with pytest.raises(ValueError):
        audit.available(dict(status="unavailable", **missing), dict(missing, reason="other"))
    assert audit.available(dict(status="partial", physical={}, hybrid={}), None)


def test_verify_carbon_columns_and_clock_before_scoring(monkeypatch):
    marker = object()
    monkeypatch.setattr(audit.daily_run, "audit", lambda *args: marker)
    names = audit.VALUE_KEYS
    a = np.broadcast_to(np.arange(1.0, 7.0), (len(audit.run48.CLOCK), 6))
    d = {"clock": audit.run48.CLOCK.copy(), "obs": a, **{"carbon." + k: a[:, i].copy() for i, k in enumerate(names)}}
    assert audit.inspect_daily(d, None, None, "hybrid") is marker
    d["carbon.npp"][45] += 1e-12
    with pytest.raises(AssertionError):
        audit.inspect_daily(d, None, None, "hybrid")
    d["carbon.npp"][45] = 2.0
    d["clock"][-1] -= 48
    with pytest.raises(AssertionError):
        audit.inspect_daily(d, None, None, "hybrid")


def test_incomplete_methods_stay_in_ledger_and_matched_costs_are_separate():
    def duration(v):
        return dict(cpu_s=v, wall_s=2 * v)

    def record(v):
        return dict(
            status="ok",
            sample=duration(v),
            build={"lower": duration(1), "compile": duration(1)},
            closure=dict(live_gC=1e-12),
            **duration(v + 2),
        )

    missing = dict(status="unavailable")
    available = dict(cpu=6, status="ok", physical=record(10), hybrid=record(1))
    partial = dict(cpu=6, status="partial", physical=record(8), hybrid=dict(status="failed", **duration(2)))
    data = {"x": dict(arms=dict(base=available, truth=partial, main=missing, metric=missing), input_cost={})}
    result = audit.costs(data)
    assert result["physical"]["attempted"] == 2 and result["physical"]["successful_execution"] == duration(18)
    assert result["hybrid"]["failed_paths"] == duration(2)
    assert result["paired"]["count"] == 1 and result["paired"]["cpu_ratio"] == 10
    assert result["physical"]["status_by_arm"]["main"] == {"unavailable": 1}
    data["x"]["arms"]["base"] = missing
    assert audit.costs(data)["paired"]["cpu_ratio"] is None


def test_primary_table_keeps_missing_separate_from_zero(tmp_path):
    fields = dict(physical_six_year="admitted", input="admitted")
    absent = dict(status="unavailable")
    arms = dict.fromkeys(audit.run48.ARMS, absent)
    table = {
        "a": dict(
            slot=1,
            site="a",
            tag="mix1-noise1",
            arms=dict(arms, base=dict(physical={"status": "ok"}), truth=dict(physical={"status": "ok"})),
            **fields,
        ),
        "b": dict(slot=2, site="b", tag="mix2-noise1", arms=arms, **fields),
    }
    x = np.ones((17520, 6))
    values = {"a": audit.metrics.site_metrics({"base": x, "truth": x}, {}), "b": audit.metrics.site_metrics({}, {})}
    path = tmp_path / "primary.csv"
    assert audit.primary_table(path, table, values) == audit.sha(path)
    with path.open(encoding="utf-8-sig") as f:
        a, b = csv.DictReader(f)
    assert float(a["base_physical_rms"]) == 0
    assert b["base_physical_rms"] == a["metric_vs_main"] == ""
    assert a["base_physical"] == "ok" and b["base_physical"] == "unavailable"
