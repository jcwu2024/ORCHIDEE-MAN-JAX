"""Boundary selection for D9 diagnostics. No physics inventory is materialized here."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics import domain
from research.compact_physics.atlas import binding, control, limit, screen
from research.monthly_coarse_graining import teacher50_store as store


@pytest.mark.parametrize(
    "name", ["../native-A-01", "native-B-01", "native-A-1", "native-A-01/../native-A-01", "forward-A-01"]
)
def test_never_open_a_misdirected_native_record(tmp_path, name):
    with pytest.raises(ValueError, match="named and pinned"):
        binding.sealed(tmp_path, (name, "a" * 64), "native", "A")


def test_recording_atlas_sources_does_not_replace_runtime():
    case = binding.Bound.__new__(binding.Bound)
    case.site = "A"
    case.db = NS(
        record=dict(runtime="ours", physics="same", snapshot="snap", training_ready=False),
        rows={"A": {"physical-01": ["failed", "legacy"]}},
    )
    with pytest.raises(ValueError, match="wrong producer"):
        case.annotate(dict(runtime="different", physics="same"))
    r = dict(runtime="ours", physics="same")
    case.annotate(r)
    assert r["snapshot"] == "snap" and r["legacy_failure"] == "legacy"
    assert not r["training_ready"]


def test_raw_forcing_screen_precedes_compression():
    case = binding.Bound.__new__(binding.Bound)
    snow = np.zeros((1, 48), dtype=np.float64)
    snow[0, 23] = 1e-12
    case.block = lambda end: dict(
        istp=np.arange(1, 49).reshape(1, 48), temp_air=np.full((1, 48), 280.0), precip_snow=snow
    )
    with pytest.raises(domain.OutOfDomain) as err:
        case.inputs(1965)
    assert err.value.event.reason == "snowfall" and err.value.event.clock == 24


def test_relative_cutoff_is_not_the_full_model_zero_boundary():
    x = np.array([1e-9] + [0.0] * 12 + [1650.0] * 4 + [0.25] * 4)
    r = limit.limit(x, 16000)
    assert 0 < r["latest_exit_by_days"] < 16000 and r["insufficient"]
    rate = r["rate_min"] * (1 - 1e-10)
    last = math.log(x[0]) - rate * r["latest_exit_by_days"]
    assert last < math.log(np.finfo(float).tiny) * 0.5 <= last + rate
    x[13] = 300.0
    with pytest.raises(ValueError):
        limit.limit(x, 16000)


def test_prior_checkpoint_never_promotes_new_ice_fields(tmp_path):
    where = tmp_path / "physical-01"
    where.mkdir()
    old = {"column.clock": np.array(48), "column.fast.rstruct": np.array(150.0)}
    token = store.saved(where / "day1.npz", old)
    case = NS(bad={"files": {"day1": token}}, parent=tmp_path)
    new = dict(old, liquid=np.array([1.0]), frozen=np.array([0.5]))
    assert screen.legacy_snapshot(case, "day1", new)["fields"] == 2
    new["column.fast.rstruct"] += 1e-5
    assert screen.legacy_snapshot(case, "day1", new)["beyond"] == 1
    new["column.clock"] = np.array(49)
    with pytest.raises(ValueError, match="prefix clock"):
        screen.legacy_snapshot(case, "day1", new)


def test_separate_first_numerical_difference_from_first_threshold_breach():
    a = {"soil": np.full((3, 2), 300.0)}
    b = {"soil": a["soil"].copy()}
    b["soil"][0, 0] += 1e-9
    b["soil"][2, 1] -= 1e-5
    report = control.compare(a, b)
    assert report["first_different"]["soil"] == 1 and report["first_beyond"]["soil"] == 3
    assert report["score"]["beyond"] == 1
