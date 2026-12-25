"""A post-pair diagnostic cannot substitute for the D6 admission decision."""

import pytest

from research.monthly_coarse_graining import expand_baseline, expand_direct


def test_d6_pair_and_diagnostic_are_disjoint():
    q = dict(
        full=True,
        through=2010,
        passed=False,
        native_match=False,
        trace_and_regression=True,
        invalid_years=[1990],
        annual={y: {"passed": y != "1990"} for y in expand_direct.YEARS},
        origin={"step1": dict(beyond=0), "day1": dict(beyond=0)},
        daily=dict(days=18250),
    )
    assert expand_direct.candidate(q)
    with pytest.raises(ValueError, match="complete admitted"):
        expand_baseline.admit(q)
    good = dict(
        q, passed=True, native_match=True, invalid_years=[], annual={y: dict(passed=True) for y in expand_direct.YEARS}
    )
    expand_baseline.admit(good)
    assert not expand_direct.candidate(good)
    for change in (
        dict(through=1995),
        dict(full=False),
        dict(annual={}),
        dict(trace_and_regression=False),
        dict(daily=dict(days=12775)),
        dict(origin=dict(step1=dict(beyond=1), day1=dict(beyond=0))),
    ):
        assert not expand_direct.candidate({**q, **change})


def test_supplement_cannot_load_a_teacher(monkeypatch, tmp_path):
    mod = expand_direct
    site = next(iter(mod.plan.SITES))
    monkeypatch.setattr(mod.common, "CAMPAIGN", mod.plan.NAME)
    monkeypatch.setattr(mod.common, "scope", mod.plan.SITES.__getitem__)
    attempts = []

    def limited(folder, station, stage, digest=None):
        attempts.append(stage)
        assert stage == "pairs"
        return {"full": False}, ""

    monkeypatch.setattr(mod.common, "verified", limited)
    with pytest.raises(ValueError, match="supplemental"):
        mod.reference(tmp_path, site, "pairs-01")
    assert attempts == ["pairs"]
