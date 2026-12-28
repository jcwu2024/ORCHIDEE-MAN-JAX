"""Small receipt fixtures. No station data, compilation or scheduling."""

from copy import deepcopy

import pytest

from research.compact_physics.supply import panel_report as summary
from research.compact_physics.supply import study_checks


def test_daily_pass_does_not_admit_a_boundary_failure_or_an_unrun_candidate():
    years = {str(y): str(y) + "-pin" for y in range(1961, 2011)}
    blank = dict(beyond=0, failed=[])
    annual = {y: dict(pin=pin, native=[3.0, 7.0], state=blank, january=blank) for y, pin in years.items()}
    annual["1965"]["state"] = dict(beyond=1, failed=["thermal"])
    daily = dict(passed=True)
    pre = dict(
        site="site",
        usda=3,
        source="fixed",
        met={"min_K": 300.0},
        pins=dict(input="i", native="n", physical="p"),
        reference=dict(
            annual_pins=years, stocks={"1995": [3.0, 7.0], "2010": [3.0, 7.0]}, legacy=daily, zero_gpp=0, negative_gpp=0
        ),
    )
    old = dict(
        site="site",
        njsc=3,
        inputs="i",
        native="n",
        physical="p",
        through=2010,
        full=True,
        annual=annual,
        daily=daily,
        invalid_years=[1965],
        passed=False,
        git="prior",
    )
    row = summary.legacy(pre, old)
    assert row["historical"]["issues"] == {"1965/state": ["thermal"]}
    assert row["historical"]["daily"]["passed"] and not row["historical"]["strict"]
    assert row["unified_50y"] == "not_evaluated_by_preflight" and not row["training_ready"]
    for bad in (dict(inputs="x"), dict(passed=True), dict(through=1995)):
        with pytest.raises(ValueError):
            summary.legacy(pre, dict(old, **bad))
    old["annual"]["1995"]["native"] = [3.0, 0.0]
    with pytest.raises(ValueError, match="anchor"):
        summary.legacy(pre, old)


def test_both_sums_are_retained_and_other_differences_cannot_pass_as_summation():
    sites = {}
    for site, pin in study_checks.REPORTS.items():
        water = {y: dict(transpot_mm=500.0, last=17520) for y in ("1961", "1962")}
        sites[site] = dict(
            report=pin,
            bits_different=[0, 0],
            values=901550,
            recomputed=water,
            supply={k: dict(readback=deepcopy(v)) for k, v in water.items()},
        )
    linux = dict(job=study_checks.JOB, sites=sites, release=False, training_ready=False, integrated_steps=0)
    win = deepcopy(linux)
    site = next(iter(sites))
    entry = win["sites"][site]["recomputed"]["1962"]
    entry["transpot_mm"] = 500.00000000000006
    assert summary.reread(linux, win) == {site + "/1962": dict(linux=500.0, windows=500.00000000000006)}
    assert entry["transpot_mm"] != 500.0
    entry["last"] = 17519
    with pytest.raises(ValueError, match="other cross-platform"):
        summary.reread(linux, win)
    linux["sites"][site]["recomputed"]["1962"]["transpot_mm"] = 1.0
    with pytest.raises(ValueError, match="Linux reread"):
        summary.reread(linux, win)
