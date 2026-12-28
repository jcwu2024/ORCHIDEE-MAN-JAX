"""Portable receipt checks with tiny fixtures. No SSH, JAX execution or real data."""

import io
import json
import tarfile
from pathlib import Path, PureWindowsPath

import pytest

from research.monthly_coarse_graining import canopy_archive as archive
from research.monthly_coarse_graining import canopy_closeout as close
from research.monthly_coarse_graining import canopy_receive as rx


def test_portable_remote_path_and_distinct_manifests(tmp_path, monkeypatch):
    root = PureWindowsPath("/WORK/project/runtime")
    monkeypatch.setattr(rx.launch, "RT", root)
    monkeypatch.setattr(rx.launch, "RESULT", root / "outputs/research" / rx.data.TAG)
    seen = []

    def fake_ssh(cmd, stdout, **kwargs):
        seen.append(cmd[-1])
        with tarfile.open(fileobj=stdout, mode="w") as t:
            for base, keys in zip(("outputs/research", "transfer"), rx.requested("epoch", "123"), strict=True):
                for k in keys:
                    name = f"{base}/{rx.data.TAG}/{k}"
                    if k == "epoch-01":
                        name += "/run.json"
                    x = tarfile.TarInfo(name)
                    x.size = 2
                    t.addfile(x, io.BytesIO(b"{}"))

    monkeypatch.setattr(rx.subprocess, "run", fake_ssh)
    rx.receive(tmp_path, "epoch", "123", "cln01")
    assert "cd /WORK/project/runtime;" in seen[0] and "/WORK/project/runtime/outputs/" in seen[0]
    assert not (tmp_path / "epoch.json").exists()
    receipt = json.loads((tmp_path / "epoch.members.json").read_bytes())
    assert receipt["entries"] == 4
    assert receipt["sha256"] == rx.pool.digest(tmp_path / "epoch.tar")
    dst = tmp_path / "offline"
    entries = [(p.name, p, rx.pool.digest(p)) for p in tmp_path.iterdir()]
    archive.write_set(dst, entries, "epoch")
    assert json.loads((dst / "epoch.json").read_bytes())["entries"] == 2


def test_untrusted_archive_and_job_id(tmp_path):
    for job in ("1; bad", "１", None, "0" * 15):
        with pytest.raises(ValueError):
            rx.requested("epoch", job)
    for k in ("../escape", "file"):
        path = Path(tmp_path) / "bad.tar"
        with tarfile.open(path, "w") as t:
            x = tarfile.TarInfo(f"outputs/research/{rx.data.TAG}/epoch-01/{k}")
            if k == "file":
                x.type = tarfile.SYMTYPE
                x.linkname = "other"
            t.addfile(x)
        with pytest.raises(ValueError, match="member"):
            rx.verify_tar(path, "epoch", "1")


def test_partial_delivery_never_counts_as_complete(tmp_path, monkeypatch):
    for name in ("transport", "logs", "receipts"):
        (tmp_path / name).mkdir()
    names = [f"train-{i:03}" for i in range(1, 7)]
    shards = {k: dict(sites=[k], size=1, sha256=k) for k in names}
    files = {f"data/{k}.zip": dict(bytes=1, sha256=k) for k in names}
    nas = tmp_path / "transport/transport.json"
    nas.write_bytes(json.dumps(dict(files=files)).encode())
    monkeypatch.setattr(close, "TRANSPORT", rx.pool.digest(nas))
    monkeypatch.setattr(close.inputs, "catalogue", lambda *args: dict(shards=shards))
    (tmp_path / "logs/remote-data-01.log").write_text("".join(f"{k}  {k}.zip\n" for k in names[:5]))
    log = tmp_path / "receipts/delivered.jsonl"
    log.touch()
    assert close.shipping(tmp_path, tmp_path)["train"] == 5
    with pytest.raises(ValueError, match="missing data"):
        close.shipping(tmp_path, tmp_path, complete=True)
    line = json.dumps(dict(pins={"train-006.zip": "train-006"}, elapsed=1, size=1)) + "\n"
    log.write_text(line)
    assert close.shipping(tmp_path, tmp_path, complete=True)["pending_bytes"] == 0
    log.write_text(line * 2)
    with pytest.raises(ValueError, match="duplicate"):
        close.shipping(tmp_path, tmp_path)


def test_checkpoint_header_is_bound_to_its_parent():
    data = {"run.json": b"{}"}
    pin = close.sha(data["run.json"])
    data["complete.json"] = json.dumps({"report": pin}).encode()

    def read(path):
        return data[path.split("/")[-1]]

    assert close.signed_report(read, "fit", pin) == ({}, pin)
    with pytest.raises(ValueError, match="chain"):
        close.signed_report(read, "fit", "wrong-parent")
    data["run.json"] = b"{ }"
    with pytest.raises(ValueError, match="marker"):
        close.signed_report(read, "fit")
