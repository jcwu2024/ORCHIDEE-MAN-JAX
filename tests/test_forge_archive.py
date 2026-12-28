"""Tiny offline D10 archive and isolated restore. Never contact N in a test."""

from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import forge_archive as archive


def test_roundtrip_and_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "NAS", tmp_path / "nas")
    monkeypatch.setattr(archive, "TEMP", tmp_path / "temp")
    monkeypatch.setattr(archive.shutil, "disk_usage", lambda _: SimpleNamespace(free=150 * archive.GIB))
    base = tmp_path / archive.spec.OUT
    (base / "data").mkdir(parents=True)
    (base / "data/input.npz").write_bytes(b"123456")
    archive.publish(tmp_path, "check-01", ["data"])
    receipt = archive.NAS / "check-01.json"
    token = archive.digest(receipt)
    archive.close(tmp_path)
    out = tmp_path / "restored"
    archive.recover(receipt, token, out, ["data"])
    assert (out / "data/input.npz").read_bytes() == b"123456"
    with pytest.raises(ValueError):
        archive.recover(receipt, token, out, ["data"])
    with pytest.raises(ValueError):
        archive.recover(receipt, token, tmp_path / "unsafe", ["../input.npz"])
    with pytest.raises(ValueError):
        archive.publish(tmp_path, "check-01", ["data"])
