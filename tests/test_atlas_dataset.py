"""A transport manifest cannot expand the D9 training domain or invent a cache pin."""

from pathlib import Path

import pytest

from research.monthly_coarse_graining import atlas_dataset as ds


def test_inputs_reject_unknown_members_before_disk_access():
    for site in (ds.plan.DEV[0], "000.0-000.0"):
        with pytest.raises(ValueError, match="unique training members"):
            ds.expected(Path("missing"), site, {})
    with pytest.raises(ValueError, match="registered D9 index"):
        ds.expected(Path("missing"), ds.plan.TRAIN[0], {"index": "unexpected"})


def test_members_enforce_byte_identity(tmp_path, monkeypatch):
    p = tmp_path / ds.plan.meta.BASE / "test"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"byte control")
    h = ds.digest(p)
    s = ds.plan.TRAIN[0]
    monkeypatch.setattr(ds, "expected", lambda *_: ("sample", {p: h}))
    item = dict(pin="x", batch="y")
    rows = ds.members(tmp_path, s, item)
    assert len(rows) == 1 and rows[0]["path"] == p.relative_to(tmp_path).as_posix()
    assert rows[0]["sha256"] == h and rows[0]["bytes"] == len(b"byte control")
    p.write_bytes(b"BYTE control")
    with pytest.raises(ValueError, match="changed training file"):
        ds.members(tmp_path, s, item)
