import json

import pytest

from research.monthly_coarse_graining import atlas_archive as a


def test_roundtrip(tmp_path, monkeypatch):
    disk = tmp_path / "nas"
    tmp = tmp_path / "tmp"
    monkeypatch.setattr(a, "BASE", disk)
    monkeypatch.setattr(a, "TEMP", tmp)
    monkeypatch.setattr(a.shutil, "disk_usage", lambda _: type("Free", (), {"free": 200 * a.GIB})())
    home = tmp_path / a.LOCAL
    step = home / "fit/test/step-0001"
    step.mkdir(parents=True)
    f = step / "weights.npz"
    f.write_bytes(b"test")
    (step.parent / "journal.json").write_text("[]")
    a.publish(tmp_path, "fit-1", ["fit/test"])
    file = disk / "fit-1.json"
    saved = json.loads(file.read_bytes())
    assert saved["entries"] == 2
    assert a.done(home) == saved["items"]
    output = tmp_path / "new"
    a.recover(file, a.digest(file), ["fit/test/step-0001"], output)
    assert (output / "fit/test/step-0001/weights.npz").read_bytes() == b"test"
    assert not (output / "fit/test/journal.json").exists()
    with pytest.raises(ValueError):
        a.recover(file, a.digest(file), ["fit"], output)
    f.write_bytes(b"drift")
    with pytest.raises(ValueError):
        a.publish(tmp_path, "fit-2", ["fit/test"])
    with pytest.raises(ValueError):
        a.legal("sites/" + next(s for s in a.plan.ROWS if s not in a.plan.SITES))
    with pytest.raises(ValueError):
        a.legal("sites/../escape")
