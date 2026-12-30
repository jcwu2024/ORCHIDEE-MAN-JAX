"""Data-only checks of the D16 mother archive, no simulations or protected labels."""

import io
import zipfile

import numpy as np
import pytest

from research.compact_physics.d16_formal import archive as ar
from research.compact_physics.d16_formal import dispatch, producer
from research.compact_physics.d16_formal.plan import FIRST, ROLES


@pytest.mark.parametrize("role", ["train", "dev", "test"])
def test_technical_group_is_not_permission(role):
    flags = dict.fromkeys(ar.CHANNELS, False)
    assert ar.reasons(role, flags, []) == []
    flags["cold"] = True
    flags["solid_input"] = True
    assert ar.reasons(role, flags, []) == ["solid_input", "cold"]
    assert len(FIRST) * sum(ROLES.values()) == 6690


def test_rule_never_turns_on_with_unknown_history(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(ar, "plan", lambda _: {})
    with pytest.raises(ValueError, match="protected"):
        dispatch.input_map("sealed")
    with pytest.raises(ValueError, match="isolated"):
        ar.verify_shard(tmp_path / "x", "unavailable", {"role": "test"}, "production", "unknown")


def test_restore_one_member_and_reject_changed_payload(tmp_path):
    vault = tmp_path / "shards"
    vault.mkdir()
    files = []
    for i, n in enumerate((40, 10, 59)):
        key = f"x{i}"
        body = bytes(range(i + 1, i + n + 1))
        files.append(dict(key=key, sha256=ar.write(vault / (key + ".zip"), body), bytes=n))
    recovery = dispatch.parity_proof(tmp_path, 0, files)
    assert recovery["restored"] == "x0"
    assert recovery["bytes"] == 59
    data = bytearray((tmp_path / recovery["name"]).read_bytes())
    for i in (0, 2):
        dispatch.fold(np.frombuffer(data, np.uint8), (vault / f"x{i}.zip").read_bytes())
    assert data[:10] == (vault / "x1.zip").read_bytes() and not any(data[10:])


def test_claim_once(tmp_path):
    (tmp_path / "claims").mkdir()
    assert dispatch.reserve(tmp_path, "sample", 0)
    assert not dispatch.reserve(tmp_path, "sample", 1)


def test_independent_blind_reread_uses_pinned_reference_only(tmp_path, monkeypatch):
    previous, vault = tmp_path / "fake-source", tmp_path / "fake-vault"
    root = vault / "test-run"
    key = "synthetic"
    station = previous / "panel-01/test" / key
    station.mkdir(parents=True)
    root.mkdir(parents=True)
    monkeypatch.setattr(ar, "VAULT", vault)
    monkeypatch.setattr(dispatch, "PREVIOUS", previous)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("TMPDIR", str(root))
    raw = ar.encode(dict(key=key, role="test", code=ar.PHYSICAL, status="complete", input=dict(days_digest="example")))
    row = dict(role="test", panel_receipt=ar.sha(raw))
    with zipfile.ZipFile(station / "column.zip", "x") as z:
        z.writestr("run.json", raw)
        z.writestr("receipt", ar.sha(raw) + "\n")
    monkeypatch.setenv("COMPACT_ROUTE", "public")
    with pytest.raises(ValueError, match="blind reference"):
        dispatch.rebind_reference(key, row, root)
    monkeypatch.setenv("COMPACT_ROUTE", "sealed")
    assert dispatch.rebind_reference(key, row, root) == dict(row, days_digest="example")
    with pytest.raises(ValueError, match="source receipt"):
        dispatch.rebind_reference(key, dict(row, panel_receipt="wrong"), root)
    with pytest.raises(ValueError, match="blind reference"):
        dispatch.rebind_reference(key, row, tmp_path)


def test_checksum_and_negative_zero():
    fields = {"fraction": np.array([1.0, -0.0])}
    buf, pin = ar.packet(fields)
    assert ar.signature(ar.decode(buf, pin)) == pin["arrays"]
    with pytest.raises(ValueError):
        ar.decode(buf + b" ", pin)
    with pytest.raises(ValueError):
        producer.compare(fields, {"fraction": np.array([1.0, 0.0])})
    with pytest.raises(ValueError):
        ar.packet({"bad": np.array([float("nan")])})
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        assert z.namelist() == ["fraction.npy"]


def test_task_clock_and_hex_pins():
    assert [((i - 1961) * 17520, (i - 1956) * 17520) for i in FIRST] == [
        (n * 87600, (n + 1) * 87600) for n in range(10)
    ]
    assert len(ar.SPLIT) == len(ar.PLAN) == 64 and dispatch.BUDGET == 1036800
