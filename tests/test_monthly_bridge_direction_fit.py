"""True same-station operands and constant exposure for B18."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_direction_fit as f


def fixture():
    sites = [f"station{x:02}" for x in range(58)]
    years = {s: 24 if i < 8 else 6 for i, s in enumerate(sites)}
    sel = dict(new=sites[12:], diagnostic=sites[12:20], fit=sites[20:], legacy=sites[5:12])
    records = {s: {"status": "admitted"} for s in sel["new"]}
    return years, sel, records


@pytest.mark.parametrize("seed", [43, 71])
def test_rotation_preserves_every_exposure_and_unused_site(seed):
    years, sel, records = fixture()
    original = f.pair.obj.schedule(years, seed)
    tasks, active = f.rotate(original, years, sel, records)
    assert len(active) == 38
    assert len(tasks) == len(original) == 232
    assert sum(years[s] for e, keys in tasks for s, _ in keys) == 9840
    for (e, a), (other, b) in zip(original, tasks, strict=True):
        assert e == other and a[:3] == b[:3]
        s = a[0][0]
        if s not in active:
            assert a == b
        else:
            slot = active.index(s)
            name = ("slow", "resp", "alloc", "residence")[(slot + e - 1) % 4]
            assert b[-2:] == [(s, name + "_minus"), (s, name + "_plus")]
    assert sum(a != b for a, b in zip(tasks, original, strict=True)) == 38 * 3


def test_registered_failure_keeps_old_arms_and_never_reorders_other_sites():
    years, sel, records = fixture()
    original = f.pair.obj.schedule(years, 43)
    tasks, _ = f.rotate(original, years, sel, records)
    missing = sel["fit"][1]
    records[missing]["status"] = "physical_failed"
    actual, active = f.rotate(original, years, sel, records)
    assert len(active) == 37 and missing not in active
    for old, before, after in zip(original, tasks, actual, strict=True):
        assert after == (old if old[1][0][0] == missing else before)
    for s in sel["fit"][:9]:
        records[s]["status"] = "physical_failed"
    with pytest.raises((ValueError, AssertionError)):
        f.rotate(original, years, sel, records)


def test_only_nonheld_training_receipts_may_load_directional_labels():
    src = f.Source.__new__(f.Source)
    src.extra = {"f": {"role": "diagnostic"}}
    src.years = {"f": 6}
    with pytest.raises((ValueError, AssertionError)):
        src.get("other", "alloc_plus")
    with pytest.raises((ValueError, AssertionError)):
        src.get("f", "alloc_plus")


def test_all_5_slots_use_live_parameters_and_report_actual_arm_names(monkeypatch):
    params = np.array([32.0, 0.2, 0.3, 80.0])
    dataset = SimpleNamespace(case=lambda s, n: SimpleNamespace(params=params))

    def sample(site, arm):
        scale = f.shared_data.ARMS[arm] if arm in f.SLOTS else f.plan.native.ARMS[arm]
        return None, None, params * np.asarray(scale), None, None

    src = SimpleNamespace(dataset=dataset, years={"a": 6}, kernels={}, cpu=1, get=sample)

    def station(obj, p, norm, s, mode):
        assert mode == "joint"
        items = [obj.get(s, k) for k in f.SLOTS]
        return {"examples": [{"key": [s, k]} for k in f.SLOTS]}, np.zeros(1), [q[2] for q in items]

    monkeypatch.setattr(f.pair.Source, "station", station)
    for axis in f.PAIRS:
        names = f.arms(axis)
        out, _, items = f.Exposure(src, "a", names).evaluate(None, None)
        assert [v["key"][1] for v in out["examples"]] == list(names)
        for arm, item in zip(names, items, strict=True):
            np.testing.assert_array_equal(item, sample("a", arm)[2])
    src.get = lambda s, k: sample(s, "base")
    with pytest.raises((ValueError, AssertionError)):
        f.Exposure(src, "a", f.arms("resp")).evaluate(None, None)
    with pytest.raises((ValueError, AssertionError)):
        f.Exposure(src, "a", (*f.SLOTS[:3], "resp_minus", "alloc_plus"))


def test_supplement_is_one_original_joint_target(tmp_path, monkeypatch):
    case = SimpleNamespace(site=1, state=2, days=3, params=np.array([20, 2, 0.1, 10]))
    obs = np.full((2190, 6), 1.0)
    arm = "alloc_plus"
    p = case.params * np.asarray(f.plan.native.ARMS[arm])
    z = {"obs": obs, "carbon.valid": np.ones(2190, dtype=bool), "carbon.balance": np.zeros(2190)}
    row = dict(
        site="x", folder=(f.BASE / "teacher/sites/x").as_posix(), status="admitted", arms=dict.fromkeys(f.plan.ARMS, 1)
    )
    monkeypatch.setattr(f.teacher, "read", lambda root, r, s, a, c: (p, z))
    monkeypatch.setattr(
        f.shared_data.fit, "sample", lambda *args: SimpleNamespace(target="end", moisture="m", roots="r")
    )
    *_, target = f.supplemental(tmp_path, row, case, arm)
    assert target.obs is obs and target.moisture == "m" and target.roots == "r"
    z["carbon.valid"][1] = False
    with pytest.raises((ValueError, AssertionError)):
        f.supplemental(tmp_path, row, case, arm)
