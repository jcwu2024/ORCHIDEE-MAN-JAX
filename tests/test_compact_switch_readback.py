"""Small synthetic archive checks. The real readback runs separately against its own sealed campaign."""

import json

import numpy as np
import pytest

from research.compact_physics.checks import readback_switches_20261227 as check


def test_fixed_scope_and_event_clock():
    spec = json.loads((check.HERE / "SWITCH_CASES.json").read_bytes())
    assert spec["registered"] is False
    assert set(spec["sites"]) == {check.W, check.D}
    assert len(spec["shared"]) == 22
    assert len(spec["runs"]) == 11
    assert len(spec["windows"]) == 12
    for k, v in spec["events"].items():
        assert v["site"] + "_" + str(v["start"]) in spec["windows"], k
        assert v["start"] <= v["day"] < v["start"] + spec["width"]
        if v["kind"] == "wet":
            assert 1 <= v["slot"] <= 48 and 1 <= v["layer"] <= 11
        lo, hi = v["q_minus_one_interval"]
        assert 0 < hi - lo < 1.0e-9
    ref = spec["matched_physical_clock"]
    assert ref["slot"] == 28 and ref["source_step"] == 48 * (ref["day"] - 1) + ref["slot"] == 18700
    assert ref["end"] - ref["state_end"] == 27


def test_receipt_failure_and_modified_content(tmp_path):
    report = tmp_path / "run.json"
    report.write_text("{}", encoding="utf8")
    pin = check.digest(report)
    (tmp_path / "complete.json").write_text(json.dumps(dict(report=pin)), encoding="utf8")
    assert check.receipt(tmp_path, pin) == {}
    (tmp_path / "failure.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        check.receipt(tmp_path, pin)
    p = tmp_path / "series.npz"
    np.savez_compressed(p, y=np.array([1.0, 2.0]))
    good = check.digest(p)
    np.testing.assert_array_equal(check.safe_npz(p, good)["y"], [1.0, 2.0])
    with pytest.raises(ValueError, match="changed arrays"):
        check.safe_npz(p, pin)
    invalid = tmp_path / "nonfinite.npz"
    np.savez_compressed(invalid, y=np.array([np.nan]))
    with pytest.raises(ValueError, match="invalid fields"):
        check.safe_npz(invalid, check.digest(invalid))


def test_taylor_readback_columns_and_zero_denominator():
    dy = np.zeros((1, 3, 6))
    dy[0, :, 3] = [1, 2, 3]
    base = np.zeros((3, 6))
    steps = [0.25, 0.125]
    sides = np.array([[a * dy[0] for a in steps]])
    rows = []
    taylor = []
    check.Archive.derivatives("demo", steps, ["p"], base, dy, -sides, sides, "ordinary", rows, taylor)
    assert {r["JVP"] for r in rows if r["target"] == "BGB"} == {3.0}
    assert {r["psi"] for r in taylor if r["target"] == "BGB"} == {1.0}
    assert all(r["order"] is None and r["R"] == 0 for r in taylor)
    assert all(r["E"] is None for r in taylor if r["target"] != "BGB")


def test_screen_leading_day_reset_and_next_step():
    # All-dry hours retain layer 9. At reset a second layer reappears,
    # then drops out while layer 9 supplies the first post-reset step.
    roots = np.zeros((2, 48, 11))
    roots[..., 8] = 1.0
    entering = roots[:, 0].copy()
    entering[1, 8:10] = 0.5
    wet = np.full_like(roots, -0.02)
    wet[0, -1, 8] = wet[1, 0, 8] = 0.1
    h = np.zeros((2, 48))
    h[0, -1] = h[1, 0] = 0.5
    active = np.zeros((1, 48), dtype=bool)
    active[0, 0] = True
    args = dict(
        wet=wet,
        amount=np.full_like(wet, 0.4),
        entering=entering,
        root_steps=roots,
        h=h,
        active=active,
        gpp=active.astype(float) * 0.15,
    )
    loss, light = check.screen_water("fixture", 365, **args)
    assert (loss["day"], loss["slot"], loss["layer"], loss["next_active"]) == (366, 1, 10, 0)
    assert (light["day"], light["slot"], light["next_day"], light["next_slot"]) == (365, 48, 366, 1)
    assert light["next_gpp"] == 0.15 and light["layer"] == 9
    with pytest.raises(ValueError, match="midnight support"):
        check.screen_water("fixture", 364, **args)
    with pytest.raises(ValueError, match="supply clock"):
        check.screen_water("fixture", 365, **dict(args, h=np.roll(h, 1)))
    active[0, 4] = True
    with pytest.raises(ValueError, match="photosynthesis clock"):
        check.screen_water("fixture", 365, **args)


def test_context_excludes_establishment_and_resolves_new_year(tmp_path):
    key = "joint_ac0e292d/eval/prior-C-01"
    home = tmp_path / "outputs/research/monthly_coarse_graining" / key
    report = dict(columns=["AGB", "BGB"], sites={})
    cases = {}
    y = np.ones((18250, 6))
    y[[0, 365], 0] = 0.0
    y[365, 4] = 0.25
    for site in (check.W, check.D):
        folder = home / site
        folder.mkdir(parents=True)
        file = folder / "signed.npz"
        np.savez_compressed(file, obs=y, annual=y[364::365, 2:4])
        stamp = check.digest(file)
        cases[site] = dict(use=site, forecast=stamp)
        err = dict(end=dict(end_bias=[1.0, 2.0]), late=dict(bias=[0.5, 0.8]))
        report["sites"][site] = dict(
            joint_fit=True,
            supervision=True,
            use=site,
            strict_pair=False,
            modes=dict(signed=dict(digest=stamp, error=err)),
        )
    path = home / "run.json"
    path.write_text(json.dumps(report), encoding="utf8")
    pin = check.digest(path)
    (home / "complete.json").write_text(json.dumps(dict(report=pin)), encoding="utf8")

    class Fixture:
        manifest = dict(pins={key: pin}, sites=cases)

        def load(self, stage, site):
            assert stage == "prefix-01" and site in cases
            return {"daily.obs": y[:390]}

    rows = check.long_context(tmp_path, Fixture())
    assert len(rows["signed_years"]) == 100
    assert rows["signed_years"][0]["changes"] == 0
    assert rows["signed_years"][1]["changes"] == 2
    assert rows["signed_summary"][0]["zero"] == 1
    assert rows["signed_summary"][0]["median_abs_rm_change"] == 0.75
    cases[check.W]["forecast"] = "changed"
    with pytest.raises(ValueError, match="trained signed case"):
        check.long_context(tmp_path, Fixture())
