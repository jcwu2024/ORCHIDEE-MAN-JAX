"""Unit controls for the separate frozen-weight readback. No teacher access."""

import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_sensitivity as sens
from research.monthly_coarse_graining import atlas_switch as signals


def test_own_slope_and_reference_sign_are_distinct():
    y, dy = np.ones((1, 6)), np.full((1, 6), 2.0)
    h = 1e-5
    own = signals.summarize(y, dy, y - h * dy, y + h * dy, h, 1)["window"]
    physical = dict(base=y[0], jvp=-dy[0], central=dy[0] / 2, scaled=dy[0])
    rows = list(sens.compare(own, {"cold": physical, "missing": None}, h))
    assert len(rows) == 12
    comp, missing = rows[4:6]
    assert comp["field"] == "AGB" and comp["own_within"] == 1 and comp["ref_own_within"] == 0
    assert comp["jvp_ratio"] == -1 and comp["jvp_sign"] == "opposite"
    assert comp["central_ratio"] == pytest.approx(2) and comp["central_sign"] == "same"
    assert comp["dminus"] == pytest.approx(-2 * h) and "ref_dminus" not in comp
    assert "ref_base" not in missing and "jvp_ratio" not in missing
    physical["jvp"] = np.zeros(6)
    row = next(sens.compare(own, {"zero": physical}, h))
    assert row["jvp_sign"] == "zero" and row["jvp_ratio"] == ""


def test_recheck_sparse_switch_finds_the_absolute_clock_day():
    trace = {"days": np.array([1, 390, 730])}
    wet = np.ones((3, 48, 11))
    yes = np.ones((3, 48), bool)
    branches = {}
    for name in ("base", "+1e-05"):
        a = wet.copy()
        if name != "base":
            a[1, 7, 4] = -1.0
        values = dict(
            wet=a,
            moist=np.where(a > 0, 0.6, 0.0),
            amount=0.6 * wet,
            support=wet > 0,
            obs=np.ones((3, 6)),
            normalizer=yes,
            photo=yes,
            water=yes.astype(float),
            nitrogen=yes.astype(float),
            uncut=yes,
        )
        trace.update({name + "__" + k: v for k, v in values.items()})
        branches[name] = signals.switches(values["obs"], values)
    change = signals.changes(branches["base"], branches["+1e-05"], 389)
    info = dict(case="cold", first=1, last=730, kept=trace["days"], switches={"+1e-05": change})
    hits = sens.events(trace, info)
    assert {x["switch"] for x in hits} == {"wet", "root_wet"}
    assert all((x["day"], x["slot"], x["layer"]) == (390, 8, 5) for x in hits)
    change["wet"]["day"] = 391
    with pytest.raises(ValueError, match="first difference"):
        sens.events(trace, info)
