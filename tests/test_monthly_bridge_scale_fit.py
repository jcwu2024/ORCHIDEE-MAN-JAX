"""Synthetic protocol and gate tests for the C1 scale fits."""

import builtins
import sys
from types import ModuleType

import pytest

from research.monthly_coarse_graining import bridge_scale_fit as scale

SITES = [f"site-{i:02d}" for i in range(58)]


def years(n):
    return {site: 24 if i < n else 6 for i, site in enumerate(SITES)}


@pytest.mark.parametrize("n,target,total", [(20, 20, 35400), (28, 36, 42600), (36, 36, 49800)])
def test_actual_exposure(n, target, total):
    tasks = scale.parents.schedule(SITES, 43, 10)
    added, observed = scale.exposure(tasks, years(20), years(n), target)
    assert len(tasks) == 1450 and len(added) == n - 20
    assert observed == total
    assert added == SITES[20:n]


def test_coverage_preserves_base_windows_and_requires_eight_admissions():
    tasks = scale.parents.schedule(SITES, 43, 10)
    for n in (21, 27, 37):
        with pytest.raises(ValueError, match="coverage"):
            scale.exposure(tasks, years(20), years(n), 36)
    bad = years(36)
    bad[SITES[0]] = 6
    with pytest.raises(ValueError, match="coverage"):
        scale.exposure(tasks, years(20), bad, 36)
    with pytest.raises(ValueError, match="coverage"):
        scale.exposure(tasks, years(20), dict(reversed(list(years(36).items()))), 36)


def test_registered_folder_aliases_and_historical_receipts(tmp_path):
    own = scale.folder(tmp_path, "control", "m96x20", 43)
    assert own == scale.folder(tmp_path, "control", "m96x36", 43)
    assert own == tmp_path / scale.BASE / "control/m96x20/43"
    assert scale.folder(tmp_path, "control", "m48x36", 43) == scale.expand.folder(tmp_path, "control", 43)
    assert scale.folder(tmp_path, "pilot", "m96x36", 43) != scale.folder(tmp_path, "pilot", "m96x20", 43)
    assert scale.historical(tmp_path, "m96", 43) == tmp_path / scale.batch.BASE / "fit/extended/expanded/m96/43"
    assert scale.historical_receipt("m96", 43) == scale.M96_HISTORICAL[43]
    with pytest.raises(ValueError, match="registered fit"):
        scale.folder(tmp_path, "fit", "m48x20", 43)


def fake_inputs(monkeypatch):
    """Provide only metadata and mock authenticated receipts; keep real plan and schedule code."""
    tasks = scale.parents.schedule(SITES, 43, 10)
    old = dict(contract=dict(schedule=scale.parents.digest(tasks)), components=["loss"], summary=["stat"])
    data20 = dict(rows=[dict(site=s, status="admitted") for s in SITES[8:20]], counts=dict(admitted=12))
    calls = []

    def definition(root, task, mode, family, seed):
        assert (task, mode, seed) == ("expanded", "extended", 43)
        spec = dict(
            contract=dict(years=years(8), protocol="old", normalization_years=6, total_years=24600),
            network=dict(width=24, memory=96 if family == "m96" else 48, seed=seed),
            parameters=scale.batch.seed_fit.COUNTS[family],
            starting=dict(step=2900),
            offset=0,
            rate=0.00025,
            epochs=10,
            batch=2,
        )
        return spec, tasks, "8-inputs", "reference"

    def sealed_historical(path, spec, plan, stamp):
        assert plan == tasks
        calls.append(("historical", path, stamp))
        return old, stamp

    def sealed(path, spec, plan):
        calls.append(("sealed", path, spec, plan))
        return dict(comparison="good"), "scale-seal"

    def check_pilot(record, sample, site):
        assert record == dict(comparison="good") and sample[0][1][1] == (site, "base")
        calls.append(("pilot", site))

    monkeypatch.setattr(scale.batch, "definition", definition)
    monkeypatch.setattr(scale.expand.paired, "sealed_historical", sealed_historical)
    monkeypatch.setattr(scale.expand, "sealed", sealed)
    monkeypatch.setattr(scale.expand, "compare_control", lambda *args: "good")
    monkeypatch.setattr(scale.expand, "check_pilot", check_pilot)
    monkeypatch.setattr(scale.data, "accepted", lambda root: (data20, "b15-teacher"))
    monkeypatch.setattr(scale.data, "augment", lambda *args: ("20-inputs", years(20)))
    monkeypatch.setattr(scale, "scripts", lambda names: dict.fromkeys(names, "source"))
    return calls, tasks


def test_m96x20_control_pilot_and_fit_do_not_import_new_teacher(tmp_path, monkeypatch):
    calls, tasks = fake_inputs(monkeypatch)
    original_import = builtins.__import__

    def imports(name, globals=None, locals=None, fromlist=(), level=0):
        assert "bridge_scale_data" not in (fromlist or ()) and not name.endswith("bridge_scale_data")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", imports)
    control, plan, inputs, ref, _ = scale.definition(tmp_path, 43, "control", "m96x20")
    other, other_plan, _, _, _ = scale.definition(tmp_path, 43, "control", "m96x36")
    assert control == other and plan == other_plan == tasks[:5]
    assert inputs == "8-inputs" and ref == "reference"
    assert control["parameters"] == 75504 and control["contract"]["long_stations"] == 8
    pilot, sample, inputs, _, _ = scale.definition(tmp_path, 43, "pilot", "m96x20")
    assert inputs == "20-inputs" and pilot["contract"]["long_stations"] == 20
    assert sample[0][1][1] == (SITES[8], "base")
    assert pilot["contract"]["zero_control"] == "scale-seal"
    assert "bridge_scale_data" not in pilot["source"]
    result, plan, _, _, _ = scale.definition(tmp_path, 43, "fit", "m96x20")
    assert plan == tasks and result["contract"]["total_years"] == 35400
    assert result["contract"]["scale_teacher"] is None and result["contract"]["pilot"] == "scale-seal"
    assert ("pilot", SITES[8]) in calls


@pytest.mark.parametrize("name", ["m96x36", "m48x36"])
def test_extended_fit_requires_own_pilot_on_new_admission(tmp_path, monkeypatch, name):
    calls, tasks = fake_inputs(monkeypatch)
    fake = ModuleType("research.monthly_coarse_graining.bridge_scale_data")
    fake.augment = lambda root, inputs, baseline: ("36-inputs", years(31), "a" * 64)
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    import research.monthly_coarse_graining as package

    monkeypatch.setattr(package, "bridge_scale_data", fake, raising=False)
    if name == "m48x36":
        monkeypatch.setattr(scale.expand, "definition", lambda *args: (dict(b15=True), tasks[:5], None, None, None))
    pilot, sample, _, _, _ = scale.definition(tmp_path, 43, "pilot", name)
    assert sample[0][1][1] == (SITES[20], "base")
    assert pilot["contract"]["scale_teacher"] == "a" * 64
    assert pilot["contract"]["long_stations"] == 31
    assert pilot["contract"]["added_sites"] == SITES[20:31]
    assert "bridge_scale_data" in pilot["source"]
    result, plan, inputs, _, _ = scale.definition(tmp_path, 43, "fit", name)
    assert inputs == "36-inputs" and plan == tasks
    assert result["contract"]["total_years"] == 45300
    assert result["parameters"] == (75504 if name == "m96x36" else 34512)
    assert ("pilot", SITES[20]) in calls
    assert any(c[0] == "sealed" and c[1] == scale.folder(tmp_path, "pilot", name, 43) for c in calls)
    assert any(c[0] == "sealed" and c[1] == scale.folder(tmp_path, "control", name, 43) for c in calls)
