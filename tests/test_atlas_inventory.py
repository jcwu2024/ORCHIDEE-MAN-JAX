"""Validate incomplete shards, manifest placement, silent corruption and holdout boundaries."""

import pytest

from research.monthly_coarse_graining import atlas_inventory as inv


def test_archive_closure(tmp_path, monkeypatch):
    a = inv.archive
    monkeypatch.setattr(a, "BASE", tmp_path / "nas")
    monkeypatch.setattr(a, "TEMP", tmp_path / "scratch")
    monkeypatch.setattr(a.shutil, "disk_usage", lambda _: type("Free", (), {"free": 200 * a.GIB})())
    home = tmp_path / a.LOCAL
    control = home / "fit" / "run.json"
    control.parent.mkdir(parents=True)
    control.write_bytes(b"okay")
    a.publish(tmp_path, "run", ["fit"])
    tab = tmp_path / "shards.tsv"
    with pytest.raises(ValueError, match="outside campaign"):
        inv.run(tmp_path, home / tab.name)
    extra = home / "logs" / "incomplete"
    extra.parent.mkdir()
    extra.write_bytes(b"hello")
    assert inv.inventory(home, close=False)[2] == {"logs/incomplete": 5}
    with pytest.raises(ValueError, match="unarchived files"):
        inv.run(tmp_path, tab)
    assert not tab.exists()
    a.publish(tmp_path, "rest", ["logs"])
    inv.run(tmp_path, tab)
    assert len(tab.read_bytes().splitlines()) == 3
    control.write_bytes(b"nope")
    with pytest.raises(ValueError, match="changed local"):
        inv.inventory(home, close=True)
    control.write_bytes(b"okay")
    z = a.BASE / "run.zip"
    z.write_bytes(bytes(z.stat().st_size))
    with pytest.raises(ValueError, match="archive changed"):
        inv.inventory(home, close=True)
    test = next(s for s in a.plan.ROWS if s not in a.plan.SITES)
    (home / "sites" / test).mkdir(parents=True)
    with pytest.raises(ValueError, match="station outside"):
        inv.inventory(home, close=False)
