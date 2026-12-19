import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining.delivery_capture import sha
from research.monthly_coarse_graining.hybrid_inputs import checked
from research.monthly_coarse_graining.hybrid_run import FIELDS, audit, check_year, read_start, schedule, section


def test_native_clock_uses_end_of_interval_but_co2_uses_annual_forcing_file():
    c = SimpleNamespace(
        local_tstep=np.array([17518, 17519]),
        year=np.array([1963, 1964]),
        month=np.array([12, 1]),
        day=np.array([31, 1]),
        second=np.array([84600.0, 0.0]),
    )
    forcing = SimpleNamespace(source_clock=c, ccanopy=np.full((2, 1), 318.57))
    check_year(forcing, 1963, 318.57)
    forcing.ccanopy[-1] = 319.17
    with pytest.raises(ValueError, match="CO2"):
        check_year(forcing, 1963, 318.57)
    forcing.ccanopy[-1] = 318.57
    c.year[0] += 1
    with pytest.raises(AssertionError):
        check_year(forcing, 1963, 318.57)
    c.year[0] -= 1
    c.second[1] = 1800
    with pytest.raises(ValueError, match="timestamp"):
        check_year(forcing, 1963, 318.57)


def test_schedule_only_restarts_from_full_native_years():
    assert schedule([365, 8], 28) == [(28,) * 13, (7,)]
    assert schedule([365, 1], 0) == [(), ()]
    assert schedule([365, 1], 48) == [(48,) * 7 + (28,), ()]
    for counts, block in [([], 1), ([366], 1), ([0], 1), ([7, 365], 7), ([1], -1), ([1], 365)]:
        with pytest.raises(ValueError):
            schedule(counts, block)


def test_carbon_identity_checks_first_day_and_each_day_not_just_year_total():
    x = np.zeros((3, len(FIELDS)))
    x[:, 0] = 1
    x[:, 1] = 0.5
    x[:, 4:6] = 0.25
    x[:, 6] = [9, 9.5, 10]
    x[0, 7:] = [0.5, 1, 1]
    result = audit(x, 10.0)
    assert result["sums"]["NPP"] == 1.5 and result["closure"] == {"live_gC": 0.0, "npp_gC": 0.0}
    with pytest.raises(ValueError, match="carbon"):
        audit(x, 10.05)
    for k in (0, 1, 4, 5, 6, 7, 8, 9):
        broken = x.copy()
        broken[1:, k] += [0.1, -0.1]
        with pytest.raises(ValueError, match="carbon"):
            audit(broken, 10.0)
    x[2, 2] = np.nan
    with pytest.raises(ValueError, match="values"):
        audit(x, 10.0)


def test_bundle_read_verifies_restart_before_decoding(tmp_path):
    path = tmp_path / "start.pkl"
    state = SimpleNamespace(tstep=17519, source_clock_runtime=SimpleNamespace(last_applied_istp=35040))
    raw = pickle.dumps({"state": state, "landpoint_id": "359", "end_year": 1962})
    path.write_bytes(raw)
    start = dict(site="359", year=1963, initial_clock=35040, checkpoint_sha256=sha(raw))
    item = {"start": start}
    assert read_start(tmp_path, item, None, {})[1:] == (1963, 35040, sha(raw))
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        read_start(tmp_path, item, None, {})
    assert checked(path, sha(b"bad")) == b"bad"
    for change in (dict(contract={"other": True}), dict(days=7), dict(last_clock=50000)):
        data = dict(contract={}, days=365, last_clock=52560, year=1963)
        (tmp_path / "year.json").write_text(json.dumps(data | change), encoding="utf8")
        with pytest.raises(ValueError, match="contract|resume clock"):
            read_start(tmp_path, item, tmp_path, {})


def test_block_slices_only_dynamic_daily_views_and_inherits_actual_preceding_state():
    from research.monthly_coarse_graining.hybrid_block import Inputs

    a = np.arange(364)
    data = Inputs(
        "first", {"a": a, "b": None}, a + 2, object(), object(), object(), object(), object(), object(), a[:, None]
    )
    b = section(data, "own", 28, 28)
    assert b.parameters is data.parameters and b.exchange is data.exchange
    assert b.state == "own" and b.forcing["b"] is None
    np.testing.assert_array_equal(b.numbers, np.arange(30, 58))
    np.testing.assert_array_equal(b.met[:, 0], b.forcing["a"])
    np.testing.assert_array_equal(b.numbers - 2, b.forcing["a"])
