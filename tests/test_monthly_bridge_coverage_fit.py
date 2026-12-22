"""B27 exposure and guard tests, using no scientific payloads."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_coverage_fit as mod


def roster(n):
    selected = mod.sites()
    other = [f"S{i}" for i in range(34)]
    years = {s: 24 if i < n else 6 for i, s in enumerate((*other, *selected))}
    # Interleave excluded stations so compacted and original parities differ.
    original = [*other[8:11], *selected[:7], *other[11:22], *selected[7:]]
    return selected, original, years


@pytest.mark.parametrize("seed", [43, 71])
@pytest.mark.parametrize("name", mod.MODES)
def test_interpolated_and_high_keep_the_original_schedule(seed, name):
    n = 8 if name == "high8" else 20
    sites, original, years = roster(n)
    tasks = mod.pair.obj.schedule(years, seed)
    plan = mod.schedule(name, years, tasks, original, sites)
    assert len(plan) == 232
    assert sum(years[s] * 5 for _, s, _ in plan) == (9840 if n == 8 else 14160)
    expected = {1.0: 184, 1.1: 24, 1.2: 24} if name == "blend20" else {1.0: 184, 1.2: 48}
    assert dict(Counter(f for _, _, f in plan)) == expected
    for (e, s, f), (epoch, keys) in zip(plan, tasks, strict=True):
        assert e == epoch and keys == [(s, a) for a in mod.SLOTS]
        if s not in sites or (original.index(s) + epoch) % 2 == 0:
            assert f == 1.0
        elif name != "blend20":
            assert f == 1.2
        else:
            assert f == (1.1 if (epoch <= 2) == (sites.index(s) % 2 == 0) else 1.2)
    assert all(years[s] == 6 for _, s, f in plan if f != 1.0)
    assert set(s for _, s, f in plan if f != 1.0) == set(sites)


def test_schedule_rejects_moved_windows_changed_arm_or_selection():
    sites, original, years = roster(20)
    tasks = mod.pair.obj.schedule(years, 43)
    for wrong in (sites[::-1], sites[:-1], (*sites[:-1], sites[0])):
        with pytest.raises(ValueError):
            mod.schedule("high20", years, tasks, original, wrong)
    years[sites[0]], years["S0"] = 24, 6
    with pytest.raises(ValueError):
        mod.schedule("blend20", years, tasks, original, sites)
    years[sites[0]], years["S0"] = 6, 24
    tasks[0][1].reverse()
    with pytest.raises(ValueError):
        mod.schedule("blend20", years, tasks, original, sites)


def exposure(site, years, factor):
    before = np.linspace(319.0, 321.0, years)
    after = before * factor

    def receipt(a):
        return mod.high.teacher.array_receipt(np.repeat(a, 365 * 48).reshape(-1, 48))

    return dict(
        epoch=1,
        examples=[dict(key=[site, "base"])],
        factor=factor,
        co2=dict(
            factor=factor,
            original=before.tolist(),
            actual=after.tolist(),
            network=receipt(after),
            physical=receipt(after),
            original_air=receipt(before),
            other_operands_equal=True,
        ),
    )


@pytest.mark.parametrize("factor", [1.0, 1.1, 1.2])
def test_sensor_and_network_exposure_match(factor):
    row = exposure("s", 6, factor)
    mod.verify_exposure(row, (1, "s", factor), {"s": 6})
    row["co2"]["network"]["sha"] = "wrong"
    with pytest.raises(ValueError):
        mod.verify_exposure(row, (1, "s", factor), {"s": 6})
    row = exposure("s", 6, factor)
    row["co2"]["actual"][1] += 0.001
    with pytest.raises((AssertionError, ValueError)):
        mod.verify_exposure(row, (1, "s", factor), {"s": 6})
    if factor != 1.0:
        with pytest.raises(ValueError):
            mod.verify_exposure(exposure("s", 24, factor), (1, "s", factor), {"s": 24})


@pytest.mark.parametrize("name", mod.MODES)
def test_controls_require_each_length_and_full_update(name):
    sites, _, years = roster(8 if name == "high8" else 20)
    spec = dict(
        phase=name,
        contract=dict(years=years, rotated_sites=list(sites)),
        sources_checked=dict(samples=dict(original="S0", added="S9")),
    )
    grid = mod.checks(spec)
    assert set(grid) == (
        {"short", "high", "original"}
        | ({"added"} if name != "high8" else set())
        | ({"middle"} if name == "blend20" else set())
    )
    rows = {}
    for k, (s, f) in grid.items():
        rows[k] = dict(
            site=s,
            years=years[s],
            factor=f,
            keys=[[s, a] for a in mod.SLOTS],
            type="ordinary" if f == 1 else "repeat",
            discrete_equal=True,
            errors=dict.fromkeys(mod.oracle.FIELDS, 0.0),
            max_abs=0.0,
            base_repeat=0.0,
            norm=1.0,
            update=1.0,
            cotangent_norm=1.0,
            co2=exposure(s, years[s], f)["co2"],
        )
    mod.validate(rows, spec)
    with pytest.raises(ValueError):
        mod.validate({k: v for k, v in rows.items() if k != "original"}, spec)
    rows["high"]["errors"]["gradient"] = 1e-7
    with pytest.raises(ValueError):
        mod.validate(rows, spec)


def test_middle_only_for_certified_stations():
    src = SimpleNamespace(extra={}, middle={"s": {}}, years={"s": 6, "t": 24}, kernels={}, cpu=1)
    mid = mod.batch(src, "s", 1.1)
    assert isinstance(mid, mod.MiddleExposure) and mid.factor == 1.1
    with pytest.raises(ValueError):
        mod.batch(src, "t", 1.1)
    with pytest.raises(ValueError):
        mod.batch(src, "s", 1.2)
    with pytest.raises(ValueError):
        mod.batch(src, "s", 1.05)
    with pytest.raises(ValueError):
        mid.get("t", "base")


def test_unchanged_both_schedules_monkeypatched(monkeypatch, tmp_path):
    def stub(root, seed):
        n = 8
        selected, original, years = roster(n)
        tasks = mod.pair.obj.schedule(years, seed)
        parent = dict(network="a")
        contract = dict(
            teacher=mod.TEACHER,
            verification=mod.VERIFIED,
            selection="original",
            seed=seed,
            control_report="old-checked",
            rotated_sites=original,
            years=years,
            objective="joint",
            coefficients=[1, 1],
            normalization_years=6,
            protocol="prior",
            schedule=mod.pair.parents.digest(tasks),
        )
        spec = dict(expected_runtime={}, contract=contract, starting=dict(step=1450), parameters=34512)
        return spec, tasks, None, parent, {s: {} for s in original}, None

    monkeypatch.setattr(mod.high, "definition", stub)
    monkeypatch.setattr(mod, "control_digest", lambda *args: "passed")
    spec, _, _, _, extra, mid, plan = mod.definition(tmp_path, 43, "high8")
    assert spec["contract"]["rotated_sites"] == list(mod.sites()) == list(extra)
    assert spec["contract"]["control_report"] == "passed" and not mid
    assert spec["contract"]["exposure"] == mod.pair.parents.digest(plan)
    assert spec["contract"]["prior_control"] == "old-checked"


@pytest.mark.parametrize("name", mod.MODES)
def test_validation_dispatch_does_not_open_control_folder(monkeypatch, tmp_path, name):
    from research.monthly_coarse_graining import bridge_trials as registry

    meta = dict(contract=dict(years={"site": 6}), roster={})

    def read(root, path):
        assert root == tmp_path and path == root / mod.BASE / "fit" / name / "43"
        return meta

    monkeypatch.setattr(mod, "verify_fit", read)
    monkeypatch.setattr(registry.pair.shared_assess, "provenance", lambda *a: {"step": 232})
    path, actual, active, ck = registry._resolve(tmp_path, name, 43)
    assert actual == meta and active == {"site"} and ck["step"] == 232
    assert path != mod.location(tmp_path, name, 43, True)
