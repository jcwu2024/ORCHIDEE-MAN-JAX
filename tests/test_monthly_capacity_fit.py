"""Capacity comparisons cannot silently change widths, sampling or ordering."""

from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import capacity_fit as cap


def test_architecture_and_registered_station_counts():
    for task, counts in cap.STEPS.items():
        for mode, steps in zip(("pre", "short"), counts, strict=True):
            conf = cap.configuration(task, mode, False)
            assert conf == dict(seed=17, width=24, memory=96)
            if task != "core29":
                n = cap.base.TASKS[task][0]
                rows = [f"{i:03d}" for i in range(n)]
                assert len(cap.base.schedule(rows, task, mode)) == steps
    for mode in ("pre", "short"):
        assert cap.configuration("core29", mode, True) == cap.replay.CONFIG
    assert cap.sha(cap.PLAN.read_bytes()) == cap.PLAN_SHA


@pytest.mark.parametrize(
    "task,mode,control",
    [
        ("core29", "extended", True),
        ("10B", "extended", False),
        ("matched", "extended", False),
        ("expanded", "pre", True),
        ("dense_A", "pre", False),
        ("core29", "any", False),
    ],
)
def test_unregistered_fit(task, mode, control):
    with pytest.raises(ValueError):
        cap.configuration(task, mode, control)


def test_control_uses_exact_discrete_counts():
    row = dict(
        step=1,
        epoch=1,
        examples=[dict(key=["a", "base"], loss=1.0, parts=[1.0] * 10, stats=[1, 0])],
        loss=1.0,
        norm=2.0,
        update=0.2,
    )
    result = cap.compare_step(row, SimpleNamespace(pre=True), {"history": [row]})
    assert result["max_abs"] == 0 and result["pass_all"]
    changed = {**row, "examples": [dict(row["examples"][0], stats=[0, 0])]}
    with pytest.raises(ValueError):
        cap.compare_step(changed, SimpleNamespace(pre=True), {"history": [row]})


def test_control_never_enters_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(cap.replay, "read", lambda _: dict(mode="short", control=True))
    with pytest.raises(ValueError, match="invalid fit"):
        cap.verify_fit(tmp_path, tmp_path)
