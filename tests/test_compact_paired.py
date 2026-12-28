"""No physical solves, source archives, or network in these tests."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.compact_physics.supply import paired, paired_validation, panel, quota, study_checks, surface_probe


def test_two_waves_cover_only_eight_once():
    assignment = [paired.select(str(i), str(s)) for s in range(2) for i in range(4)]
    assert tuple(assignment) == paired.SITES and len(set(assignment)) == 8
    assert panel.TRIO[-1] not in assignment
    assert set(assignment) & set(study_checks.REPORTS) == set(panel.TRIO[:2])
    for r, s in (("4", "0"), ("-1", "0"), ("1", "2"), (None, None)):
        with pytest.raises(ValueError):
            paired.select(r, s)


def test_no_other_profile_or_station_cli():
    base = ["--cpu", "1", "--code", "a" * 40, "--quota", "b" * 64, "--script", "c" * 64, "--pin", "d" * 64]
    worker = ["--slot", "1", "--evidence", "e" * 64]
    assert paired.arguments(["worker"] + base + worker).slot == "1"
    with pytest.raises(ValueError):
        paired.arguments(["worker"] + base)
    for stage in ("check", "surface", "recheck"):
        assert paired.arguments([stage] + base).stage == stage
        with pytest.raises(ValueError):
            paired.arguments([stage] + base + worker)


def test_paired_scope_reserves_files_separately_without_repricing_old_receipts():
    buf = (
        f"Disk quotas for usr liwei (uid 10341):\n {quota.HEADER}\n{quota.RT}\n 102* 100 0 4h 200 25000 0 -\n"
    ).encode()
    defaults = b"Block grace time: 2w; Inode grace time: 2w\n"
    old = quota.snapshot(buf, 123, defaults)
    assert old["version"] == 2 and old["project_budget"] == quota.RUN
    quota.authenticate(old, buf)
    disk = SimpleNamespace(f_bavail=2**22, f_frsize=4096, f_files=40000, f_favail=15000)
    for prepare, budget in ((True, quota.PAIRED_DEPLOY), (False, quota.PAIRED_RUN)):
        r = quota.snapshot(buf, 123, defaults, prepare=prepare, paired=True)
        assert r["version"] == 3 and r["project_budget"] == budget
        q = quota.capacity(r, buf, now=130, horizon=7200, disk=disk)
        assert q["entries"]["projected"] == 200 + budget["entries"]
        with pytest.raises(ValueError, match="insufficient grace"):
            quota.capacity(r, buf, now=130, horizon=14400, disk=disk)
        with pytest.raises(ValueError, match="quota does not match"):
            quota.authenticate(dict(r, project_budget=old["project_budget"]), buf)
        with pytest.raises(ValueError, match="filesystem entries"):
            quota.capacity(r, buf, now=130, horizon=7200, disk=SimpleNamespace(**{**vars(disk), "f_favail": 7999}))


def test_daily_and_restart_rejections_have_no_training_or_release_effect():
    pair = dict(
        full=True,
        through=2010,
        daily={"days": 18250},
        annual=[0] * 50,
        phase_states=[0] * 101,
        growth={"increment_delta": [0] * 50},
        selected="compact",
        passed=True,
        release=False,
        phase_beyond=0,
        events=[],
    )
    cross = dict(first_clock=595681, join=613200, last_clock=630720, control={"bits_different": 0}, inundation_error=0)
    r = dict(
        pair=pair,
        cross=cross,
        diagnostic=True,
        arm="base",
        training_ready=False,
        production=False,
        reader=dict(registered=False, strict_release=False, values=1235 * 18250, days=18250),
        signed={"passed": True},
        first_clock=1,
        last_clock=876000,
        control={"bits_different": 0},
        runs={"supply": {"unchanged": {"bits_different": 0}}},
    )
    assert paired_validation.strict(r) == "research_pair_passed"
    cross["control"]["bits_different"] = 1
    assert paired_validation.strict(r) == "restart_failed"
    pair.update(selected="full_jax", phase_beyond=1, events=["phase"])
    assert paired_validation.strict(r) == "daily_reference_only"
    for tweak in (
        dict(training_ready=True),
        dict(production=True),
        dict(last_clock=875999),
        dict(control={"bits_different": 1}),
    ):
        with pytest.raises(ValueError):
            paired_validation.strict(dict(r, **tweak))
    pair["selected"] = "compact"
    with pytest.raises(ValueError):
        paired_validation.strict(r)


def test_inlet_capture_cannot_silently_keep_template_values():
    fields = {"fast.x": np.arange(3)}
    template = {"fast": {"x": 0.0}}
    assert surface_probe.rebuild(template, fields)["fast"]["x"] is fields["fast.x"]
    with pytest.raises(ValueError):
        surface_probe.rebuild(template, dict(fields, wrong=np.arange(2)))
