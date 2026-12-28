"""The output-only acceptance count must never subsume input provenance."""

import pytest

from research.compact_physics.global_validation import compare, identity, outliers, synthesis, visuals


def data():
    return dict(
        site="example",
        integrated=True,
        full_fields=10,
        full_strict=True,
        pairs="strict",
        paper_annual=True,
        paper_full_annual=True,
        same_jan_forcing=None,
        status="completed",
        d7_processes=True,
        d7_biomass=True,
        first_reason="",
    )


def check(aligned):
    return dict(
        site="example",
        complete=True,
        first_equal=aligned,
        raw_equal=True,
        co2_equal=True,
        years=50,
        changed_fields="" if aligned else "swdown",
        failed_years=0 if aligned else 1,
    )


def test_shortwave_blocks_a_numerical_pass():
    a = data()
    identity.apply(a, check(False))
    assert a["needs_driver_resolution"] and not a["simultaneous_strict"]
    assert not a["simultaneous_d7"] and a["full_strict"]
    assert synthesis.use(a) == "weather_mismatch"
    r = {k: str(v) for k, v in a.items()}
    assert "查差" in outliers.comparison_route(r)
    assert visuals.groups(r) == ("ran", "pass", "input")


def test_pass_uses_both_checks_independently():
    a = data()
    identity.apply(a, check(True))
    assert a["simultaneous_strict"] and synthesis.use(a) == "strict"
    a.update(full_strict=False, pairs="D7_only")
    identity.apply(a, check(True))
    assert not a["simultaneous_strict"] and a["simultaneous_d7"]
    assert synthesis.use(a) == "D7_only"
    a.update(full_strict=None, full_fields=6, same_jan_forcing=None)
    identity.apply(a, None)
    assert a["simultaneous_strict"] is None and not a["same_input_pair"]


def test_invalid_weather_identity_cannot_be_ignored():
    for wrong in (
        None,
        dict(check(True), site="x"),
        dict(check(True), failed_years=2),
        dict(check(True), co2_equal=False),
        dict(check(True), years=49),
    ):
        with pytest.raises(ValueError):
            identity.apply(data(), wrong)
    with pytest.raises(ValueError):
        identity.apply(dict(data(), same_jan_forcing=True), check(False))


def test_location_of_changed_column_and_source_rejection():
    year = dict(year=1961, co2=317.27, forcing_sha256="x", first_forcing=dict(swdown="a", v="b"))
    trial = dict(site="s", effective={}, years=[year])
    actual = dict(site="s", effective={}, schema="28d", source=[year], compatibility=[])
    expected = compare.driver_match(trial, actual, trial)
    assert expected["first_day"] and expected["years"] == {}
    actual["source"] = [dict(year, first_forcing=dict(swdown="c", v="b"))]
    assert compare.driver_match(trial, actual, trial)["years"] == {"1961": ["swdown"]}
    for k in ("co2", "year", "forcing_sha256", "first_forcing"):
        actual["source"] = [dict(year, **{k: {}})]
        with pytest.raises(ValueError):
            compare.driver_match(trial, actual, trial)
