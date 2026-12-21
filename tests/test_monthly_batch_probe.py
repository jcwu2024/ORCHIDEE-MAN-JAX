"""Safety and numerical controls in the portable CPU comparison."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import batch_probe as probe


def test_binding_requires_original_two_examples_and_live_sources(tmp_path):
    good = probe.binding()
    assert good["keys"] == [["331.0-067.0", "vc90"], ["309.0-089.0", "vc90"]]
    assert good["step"] == 1450 and good["rate"] == 0.00025
    assert good["physics"] == "6219279e75803ed1d36847771e56e18689a55001"
    assert "batch_probe" in good["source"] and "checked_fit" in good["source"]
    record = dict(binding=good, examples=[dict(key=k) for k in reversed(good["keys"])])
    probe.seal(tmp_path, record)
    with pytest.raises(ValueError, match="different code"):
        probe.load(tmp_path)


def test_tampered_control_report_or_snapshot(tmp_path):
    sha = probe.compact_package.save_npz(tmp_path / "snapshot.npz", dict(loss=np.array([1.0, 2.0])))
    record = dict(binding=probe.binding(), status="passed", snapshot=sha)
    receipt = probe.seal(tmp_path, record)
    original, found, values = probe.reference(tmp_path)
    assert original == record and receipt == found
    np.testing.assert_array_equal(values["loss"], [1.0, 2.0])
    (tmp_path / "snapshot.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        probe.reference(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps(record), encoding="utf8")
    with pytest.raises(ValueError, match="unfinished"):
        probe.reference(tmp_path)


def test_invalid_inputs_must_stop_probe_if_not_rejected(monkeypatch):
    monkeypatch.setattr(probe.core, "corrupt", lambda *a, **k: None)
    monkeypatch.setattr(probe.core, "call", lambda *a: None)
    with pytest.raises(ValueError, match="invalid example accepted"):
        probe.numerical_check(None, None, None)


def test_probe_matches_reference_discrete_counts_and_continuous_fields():
    ref = dict(
        obs=np.ones((2, 365, 6)), stats=np.zeros((2, 9)), gradient=np.ones((2, 3)), adam_0=np.asarray(1451, np.int32)
    )
    assert probe.core.compare(ref, ref)["passed"]
    assert not probe.core.compare(ref, dict(ref, gradient=ref["gradient"] + 2e-8))["passed"]
    stats = ref["stats"].copy()
    stats[0, 4] = 1e-13
    assert not probe.core.compare(ref, dict(ref, stats=stats))["passed"]
    with pytest.raises(ValueError):
        probe.core.compare(ref, dict(ref, adam_0=np.asarray(0, np.int32)))
