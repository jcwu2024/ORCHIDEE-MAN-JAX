"""D5 packaging and preview checks. Inputs are synthetic."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import multisoil_farm as farm


def plan():
    return dict(
        format=farm.FORMAT,
        protocol=farm.common.PLAN,
        commit="b" * 40,
        physics=farm.common.native.PHYSICS,
        last=1965,
        stations={"221.0-087.0": "a" * 64, "101.0-091.0": "c" * 64},
        jobs=[dict(site=s, arm="base") for s in ("221.0-087.0", "101.0-091.0")],
    )


def test_plan_receipt(tmp_path):
    f = tmp_path / "plan.json"
    f.write_bytes(json.dumps(plan()).encode())
    pin = farm.sha(f.read_bytes())
    loaded = farm.manifest(f, pin)
    assert loaded == plan()
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        farm.manifest(f, pin)


def test_malformations():
    data = plan()
    with pytest.raises(ValueError):
        farm.validate(data | {"last": 1964})
    with pytest.raises(ValueError):
        farm.validate(data | {"jobs": data["jobs"] * 2})
    with pytest.raises(ValueError):
        farm.validate(data | {"stations": {"testpoint": "a" * 64}, "jobs": [dict(site="testpoint", arm="base")]})
    data["jobs"][0]["arm"] = "unapproved"
    with pytest.raises(ValueError):
        farm.validate(data)


def test_billing_and_concurrency():
    one = farm.array(plan(), 1, 15)
    two = farm.array(plan(), 2, 15)
    assert one["max_cny_rounded_up"] == two["max_cny_rounded_up"] == 0.03
    assert "--array=0-1%2" in two["options"] and "--no-requeue" in two["options"]
    assert "--exclusive" not in two["options"]
    with pytest.raises(ValueError):
        farm.array(plan(), 3, 60)


def test_numerical_report_keeps_zero_day_gate():
    x = dict(obs=np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]), state=np.asarray(500.0), mask=np.asarray(0))
    y = {k: v.copy() for k, v in x.items()}
    assert farm.compare(x, y)["passed"]
    y["obs"][0, 0] = 1.0e-12
    y["state"] += 2.0e-8
    r = farm.compare(x, y)
    assert not r["passed"] and not r["above"] and r["zero_mismatch"] == 1
    y["mask"] += 1
    y["obs"][0, 1] += 1e-6
    assert farm.compare(x, y)["above"] == 2
