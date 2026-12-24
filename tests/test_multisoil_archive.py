"""Small synthetic stage fixtures, no campaign inputs."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from research.monthly_coarse_graining import multisoil_archive as archive


@pytest.fixture
def stage(tmp_path):
    root = tmp_path / "source"
    key = "000.0-000.0/input-01"
    folder = root / key
    (folder / "empty").mkdir(parents=True)
    (folder / "nested").mkdir()
    (folder / "nested" / "bytes").write_bytes(b"sample")
    run = b'{"stage":"input","site":"000.0-000.0"}'
    (folder / "run.json").write_bytes(run)
    (folder / "complete.json").write_text(json.dumps({"report": hashlib.sha256(run).hexdigest()}))
    return root, key, tmp_path / "batch"


def test_roundtrip(stage):
    source, key, batch = stage
    entries = {key: archive.scan(source, key)}
    pin = archive.transfer(source, batch, entries, 0)
    with pytest.raises(FileExistsError):
        archive.transfer(source, batch, entries, 0)
    with pytest.raises(ValueError):
        archive.verify(batch, "0" * 64)
    chosen = archive.verify(batch, pin, ["000.0-000.0"], ["input-01"])
    output = batch.parent / "restored"
    assert archive.transfer(batch / "sites", output, chosen, 0) == pin
    assert archive.verify(output, pin) == entries
    member = batch / "sites" / key / "nested" / "bytes"
    member.write_bytes(b"tamper")
    with pytest.raises(ValueError):
        archive.verify(batch, pin)
    assert (source / key / "nested" / "bytes").read_bytes() == b"sample"


def test_interrupted(stage):
    source, key, batch = stage
    entries = {key: archive.scan(source, key)}
    with pytest.raises(ValueError):
        archive.transfer(source, batch, entries, 1e10)
    assert not batch.exists()
    batch.mkdir()
    archive.write(batch / "index.json", dict(format=archive.VERSION, entries=entries))
    pin = archive.transfer(source, batch, entries, 0, resume=True)
    assert archive.verify(batch, pin) == entries
    (batch / "unlisted").mkdir()
    with pytest.raises(ValueError):
        archive.verify(batch, pin)


def test_unsafe(stage):
    source, key, batch = stage
    for bad in ("../input-01", "000.0-000.0/../input-01", "C:/input-01", "000.0-000.0/..\\path"):
        with pytest.raises(ValueError):
            archive.select({bad: None}, [], [])
    with pytest.raises(ValueError):
        archive.select({key: None}, [], ["input-01", "input-01"])
    (source / key / "run.json").write_bytes(b'{"site":"000.0-000.0","stage":"input"}')
    with pytest.raises(ValueError):
        archive.scan(source, key)
    with pytest.raises(ValueError):
        archive.checked(Path("hybrid-storage-20261224") / "data")
    os.link(source / key / "run.json", batch)
    with pytest.raises(ValueError):
        archive.checked(batch)
