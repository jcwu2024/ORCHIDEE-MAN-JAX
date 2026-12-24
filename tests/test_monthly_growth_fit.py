"""Test D4 continuation without reading any simulation."""

import csv

import numpy as np
import pytest

from research.monthly_coarse_graining import growth_fit as fit
from research.monthly_coarse_graining import growth_plan as plan


def admitted():
    with (plan.HERE / "TEACHER_BULK_SITES.tsv").open(encoding="utf8") as stream:
        return {
            r["site"]: dict(last=int(r["last"]), groups={"base": True, **({"extra": True} if r["extra"] == "4" else {})})
            for r in csv.DictReader(stream, delimiter="\t") if r["reason"] == "OK"
        }


def test_same_rng_continues_five_arm_rotation_across_boundary():
    roster = admitted()
    first, extra = plan.continued(roster)
    assert plan.extension(roster) == extra
    assert plan.plan.fingerprint(extra) == fit.SUFFIX
    assert first == plan.plan.schedule(roster, "joint")
    for i in range(10, 19):
        assert sorted(site for cycle, site, _ in extra if cycle == i) == sorted(roster)
    for site, spec in roster.items():
        seq = [arm for _, s, arm in first + extra if s == site]
        count = len(plan.data.arms(spec))
        for start in range(0, len(seq), count):
            chunk = seq[start : start + count]
            assert len(set(chunk)) == len(chunk)
    assert extra[:2] == [(10, "329.0-089.0", "alloc_minus"), (10, "281.0-103.0", "alloc_minus")]


def test_prior_and_adam_are_locked():
    assert plan.manifest()["contract"]["seed"] == 43
    state = (np.array(702, dtype=np.int32), np.array([1.0]), np.array([0.125]))
    fit.adam_step(state, 702)
    with pytest.raises(ValueError, match="Adam"):
        fit.adam_step(state, 0)
    roster = admitted()
    with pytest.raises(ValueError, match="order"):
        plan.extension(dict(reversed(list(roster.items()))))
    roster[next(iter(roster))]["last"] = 1966
    with pytest.raises(ValueError, match="window"):
        plan.extension(roster)
