"""D5 scope, daily and recovery gates. All fixtures are synthetic."""

import copy

import numpy as np
import pytest

from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_labels as labels
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_restart as recovery
from research.monthly_coarse_graining import teacher50_run as blocks


def test_limits():
    assert recovery.enough(18.0, 17.0)
    assert not recovery.enough(8.5, 18)
    assert not recovery.enough(18, 0.5)
    assert not recovery.enough(16, 9.2)


def test_immutable_restart_boundary():
    proof = dict(deck="A", parameter_readback=[1, 2, 3, 4], arjv=3.0, site="unit")
    link = dict(year=1963, annual="row", previous="prev")
    record = dict(
        year=1963,
        site="unit",
        deck_sha256="A",
        parameters=[1, 2, 3, 4],
        arjv=3.0,
        njsc=4,
        initial_clock=35040,
        last_clock=52560,
    )
    recovery.boundary(record, link, proof, 1963, "row", "prev", 4)
    for key, value in (
        ("site", "other"),
        ("njsc", 1),
        ("parameters", [1, 2, 3, 4.1]),
        ("arjv", 3.001),
        ("initial_clock", 0),
        ("last_clock", 52559),
        ("deck_sha256", "B"),
    ):
        bad = {**record, key: value}
        with pytest.raises(ValueError):
            recovery.boundary(bad, link, proof, 1963, "row", "prev", 4)
    with pytest.raises(ValueError):
        recovery.boundary(record, link, proof, 1963, "row", "other", 4)


def test_monitor_delta_discrete_and_zero():
    ref = dict(obs=np.zeros((3, 6)), mask=np.array([True]), sign=np.array([-0.0]))
    x = copy.deepcopy(ref)
    x["sign"][0] = 0
    a = control.delta(ref, x)
    assert a["passed"] and a["bits_different"] == 1 and a["different"] == 0
    x["obs"][0, 0] = 1e-12
    b = control.delta(ref, x)
    assert not b["passed"] and b["zero_days"] == 1 and not b["above_absolute"]
    x["mask"][0] = False
    c = control.delta(ref, x)
    assert c["discrete"] == 1 and not c["passed"]
    assert control.summary({"a": a, "b": b, "c": c})["values"] == 60


def test_area_projection_preserves_raw_values():
    ref, original = {pairs.AE: np.asarray(0.125)}, {pairs.AE: np.asarray(0.5)}
    out, diag = pairs.projection(ref, original, 0.25)
    assert float(original[pairs.AE]) == 0.5
    assert diag["raw"] == 0.375 and diag["projected"] == 0.0
    assert pairs.state_score(ref, out)["beyond"] == 0
    with pytest.raises(ValueError):
        pairs.projection(ref, original, 0)


def test_sites_and_single_axis_binding():
    site = next(iter(common.SITES))
    params = np.array([60.0, 0.2, 0.25, 100.0])
    assert len(labels.ARMS) == 9
    for name in labels.ARMS:
        link = labels.binding(site, name, "test", params, {})
        assert link["arjv"] == "fixed_at_base"
        assert (np.asarray(link["params"]) != params).sum() == int(name != "base")
        assert blocks.header(link, 1965, "test")["before"] == 0
        assert blocks.header(link, 2010, "x")["after"] == 876000
    with pytest.raises(ValueError):
        common.scope("out_of_scope")
