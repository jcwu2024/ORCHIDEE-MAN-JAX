import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import compact_run as run
from research.monthly_coarse_graining.compact_driver import Days
from research.monthly_coarse_graining.compact_prepare import Column


def driver(n):
    return Days(None, np.zeros((n, 48, 13)), np.arange(n) % 365 == 0, 48 * np.arange(1, n + 1))


def test_interval_partial_and_annual_seams():
    days = driver(730)
    seg = run.interval(days, 364 * 48, 364, 2)
    np.testing.assert_array_equal(seg.new_year, [False, True])
    assert len(run.interval(days, 48, 1, None).new_year) == 729
    for params in ((0, 1, 1), (0, 0, 0), (0, 0, 731), (0, -1, 4)):
        with pytest.raises((ValueError, AssertionError)):
            run.interval(days, *params)
    with pytest.raises(AssertionError):
        run.interval(days._replace(new_year=np.zeros(730, dtype=bool)), 0, 0, 366)


def test_numeric_snapshot_no_object_arrays_or_external_types(tmp_path):
    folder = tmp_path / "state.npz"
    state = Column(np.arange(3.0), np.array(True), np.float64(0.8), np.int64(48))
    d = package.flatten({"column": state})
    receipt = package.save_npz(folder, d)
    result = package.rebuild(package.read_npz(folder, receipt))["column"]
    jax.tree.map(np.testing.assert_array_equal, state, result)
    with pytest.raises(FileExistsError):
        package.save_npz(folder, d)
    with pytest.raises(ValueError, match="changed"):
        package.read_npz(folder, "wrong")
    for x in ({"state": np.array(object())}, {"clock": np.nan}, {"a.b": 0}):
        with pytest.raises(ValueError):
            package.flatten(x)
    with pytest.raises(ValueError):
        package.rebuild({"column.fast.unexpected": np.array(0)})


def test_start_resume_rejects_stale_case_and_wrong_clock(tmp_path):
    column = Column(np.zeros(2), np.asarray(True), np.asarray(0.8), np.asarray(0))
    params = np.array([65.0, 0.02, 0.4, 11.0])
    data = None, column, params, driver(370), None, None
    record = dict(origin=dict(case="case", mode="control"), source={"compact_run": "A"})
    args = SimpleNamespace(scale=[1.0] * 4, days=365, resume=None)
    assert run.start(args, data, record)[3].end_clock[-1] == 365 * 48
    final = column._replace(clock=np.asarray(365 * 48))
    receipt = package.save_npz(tmp_path / "final.npz", package.flatten({"column": final}))
    meta = dict(record, format=1, last_clock=int(final.clock), final=receipt)
    report = tmp_path / "run.json"
    report.write_text(json.dumps(meta))
    args.resume = tmp_path
    args.days = 1
    assert int(run.start(args, data, record)[3].end_clock[0]) == 366 * 48
    args.scale[0] = 1.1
    with pytest.raises(ValueError, match="incompatible"):
        run.start(args, data, record)
    args.scale[0] = 1.0
    report.write_text(json.dumps(dict(meta, last_clock=int(final.clock) + 48)))
    with pytest.raises(ValueError, match="cursor"):
        run.start(args, data, record)


def test_daily_audit_independently_checks_both_carbon_equations():
    def column(clock, total):
        return Column(None, SimpleNamespace(carbon=np.array([total])), None, clock)

    before = column(48, 10.0)
    after = column(144, 12.0)
    fields = {
        "obs": np.array([[3.0, 2.0, 0.2, 0.1, 0.6, 0.4], [0.0, -1.0, 0.2, 0.1, 1.0, 0.0]]),
        "clock": np.array([96, 144]),
        "carbon.live_carbon": np.array([12.0, 11.0]),
        "carbon.death": np.zeros(2),
        "carbon.turnover": np.zeros(2),
        "carbon.valid": np.ones(2, dtype=bool),
    }
    for key in ("soil", "canopy", "evaporation", "energy", "heat_min"):
        fields["ledger." + key] = np.zeros(2)
    with pytest.raises(AssertionError):
        run.audit(fields, before, after, 364, 2002)
    after = column(144, 11.0)
    report = run.audit(fields, before, after, 364, 2002)
    assert len(report["annual"]) == 2 and report["annual"][1]["zero_gpp"] == 1
    for key in ("carbon.death", "ledger.soil", "obs"):
        bad = dict(fields)
        bad[key] = fields[key].copy()
        bad[key].flat[0] += 1.0e-6
        with pytest.raises(ValueError, match="closure"):
            run.audit(bad, before, after, 364, 2002)
