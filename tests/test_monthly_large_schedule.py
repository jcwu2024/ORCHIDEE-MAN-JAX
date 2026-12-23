"""Station-balanced sampling and reproducible setup checks."""

from collections import Counter
from pathlib import Path

import pytest

from research.monthly_coarse_graining import large_run as run
from research.monthly_coarse_graining import large_schedule as plan


def roster(group):
    extra = set(plan.data.design.selected_sites())
    return {
        site: {"groups": {"base": 1, **({"extra": 2} if site in extra else {})}, "last": plan.data.data.horizon(site)}
        for site in plan.data.report.candidates(group)
    }


@pytest.mark.parametrize("cohort", ["P1", "P3"])
@pytest.mark.parametrize("kind", ["conditional", "joint"])
def test_fixed_coverage(cohort, kind):
    rows = roster(cohort)
    steps = plan.schedule(rows, kind)
    summary = plan.describe(rows, kind)
    assert len(steps) == summary["steps"] == len(rows) * plan.PASSES[kind]
    assert summary["years"] == sum(x["last"] - 1960 for x in rows.values()) * plan.PASSES[kind]
    assert plan.fingerprint(steps) == summary["schedule"]
    assert plan.schedule(rows, kind) == steps
    for site, spec in rows.items():
        sequence = Counter(k for _, s, k in steps if s == site)
        assert set(sequence) == set(plan.data.arms(spec))
        assert max(sequence.values()) - min(sequence.values()) <= 1
    with pytest.raises(ValueError):
        plan.validate(rows, kind, steps[:-1])
    corrupt = [steps[1], *steps[1:]]
    with pytest.raises(ValueError):
        plan.validate(rows, kind, corrupt)


def test_no_architecture_or_extra_data_dependence_in_station_config_rotation():
    small, full = roster("P1"), roster("P3")
    for site, spec in small.items():
        assert plan.rotation(spec, site, "joint") == plan.rotation(full[site], site, "joint")
    assert (
        plan.rotation(small[next(iter(small))], next(iter(small)), "joint")
        != plan.rotation(small[next(iter(small))], next(iter(small)), "conditional")[:9]
    )
    with pytest.raises(ValueError):
        run.base(Path("."), "P2", "m48")
    with pytest.raises(ValueError):
        run.base(Path("."), "P1", "lstm")
    assert run.store.origin.verified(run.bulk.HERE / "LARGE_FIT_PROTOCOL.md", run.PROTOCOL)


def test_must_be_exactly_one_successful_fit(tmp_path):
    root = run.base(tmp_path, "P1", "m48")
    with pytest.raises(ValueError):
        run.successful(tmp_path, "P1", "m48", "conditional")
    for name in ("conditional-01", "conditional-02"):
        (root / name).mkdir(parents=True)
        (root / name / "complete.json").touch()
    with pytest.raises(ValueError):
        run.successful(tmp_path, "P1", "m48", "conditional")
