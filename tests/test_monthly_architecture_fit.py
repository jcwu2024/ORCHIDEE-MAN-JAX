"""Schedule and sealed-control checks for the same-data architecture comparison."""

import json
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import architecture_fit as fit


def test_variant_config_and_hashes():
    assert fit.sha(fit.PLAN.read_bytes()) == fit.PLAN_SHA
    assert set(fit.prediction.SOURCES) <= set(fit.SOURCES)
    assert set(fit.capacity.SOURCES) <= set(fit.SOURCES)
    for variant in ("attention", "timescale"):
        for task in fit.capacity.TASKS:
            for mode in ("pre", "short"):
                assert fit.configuration(task, mode, variant) == dict(seed=17, width=24, memory=48, variant=variant)
    for mode in ("pre", "short"):
        assert fit.configuration("core29", mode, "control") == dict(**fit.replay.CONFIG, variant="control")


@pytest.mark.parametrize(
    "task,mode,name",
    [
        ("matched", "extended", "attention"),
        ("core29", "extended", "control"),
        ("10B", "short", "control"),
        ("dense_A", "short", "timescale"),
        ("core29", "pre", "other"),
    ],
)
def test_unregistered_group_rejected(task, mode, name):
    with pytest.raises(ValueError):
        fit.configuration(task, mode, name)


@pytest.mark.parametrize("name", ["control", "timescale", "attention"])
def test_definition_respects_schedule_and_binds_controls(tmp_path, monkeypatch, name):
    inputs = object()
    batches = [(1, [("s", "a"), ("s", "b")])] * 1460
    monkeypatch.setattr(
        fit.capacity, "original", lambda root, mode: (dict(contract={"updates": 1460}), batches, inputs)
    )
    monkeypatch.setattr(fit, "probe_receipts", lambda root: {"prediction": "abc"})
    monkeypatch.setattr(fit, "check_replays", lambda root, costs: dict(**costs, pre="pre", short="joint"))
    spec, tasks, data = fit.definition(tmp_path, "core29", "pre", name)
    contract = spec["contract"]
    assert len(tasks) == contract["updates"] == (10 if name == "control" else 1460)
    assert tasks == batches[: len(tasks)] and data is inputs
    assert spec["parameters"] == (34680 if name == "attention" else 34512)
    assert contract["measurements"] == {"prediction": "abc"}
    assert contract["controls"] == ({} if name == "control" else dict(prediction="abc", pre="pre", short="joint"))
    assert spec["network"] == contract["network"] == fit.prediction.config(name)


def test_only_sealed_numeric_runs_allowed(tmp_path):
    run = b'{"status": "ok"}'
    (tmp_path / "run.json").write_bytes(run)
    (tmp_path / "complete.json").write_text(json.dumps({"run": fit.sha(run)}))
    assert fit.receipt(tmp_path) == ({"status": "ok"}, fit.sha(run))
    (tmp_path / "run.json").write_bytes(run + b" ")
    with pytest.raises(ValueError):
        fit.receipt(tmp_path)


def test_control_not_evaluable(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.replay, "read", lambda path: dict(mode="short", control=True))
    with pytest.raises(ValueError, match="invalid fit"):
        fit.verify_fit(tmp_path, tmp_path)


def test_parent_must_be_same_architecture_even_at_equal_width(tmp_path, monkeypatch):
    args = SimpleNamespace(root=tmp_path, pretrained=tmp_path)
    r = dict(control=False, task="10B", roster={}, network=fit.prediction.config("timescale"))
    monkeypatch.setattr(fit, "verify_fit", lambda *a, **kw: r)
    monkeypatch.setattr(
        fit.prediction, "load_fit", lambda _: (None, None, dict(network=fit.prediction.config("attention")))
    )
    with pytest.raises(ValueError, match="cross-variant parent"):
        fit.initialize(args, SimpleNamespace(pre=False, record=r), None)
