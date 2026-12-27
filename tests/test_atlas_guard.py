"""Receipt-level checks only. No trajectory, cluster access or target data."""

import io
import tarfile
from collections import Counter

import pytest

from research.monthly_coarse_graining import atlas_panel as panel
from research.monthly_coarse_graining import atlas_plan as plan
from research.monthly_coarse_graining import atlas_remote as remote
from research.monthly_coarse_graining import atlas_return as readback


def test_sample():
    assert len(set(remote.SITES)) == len(remote.SITES) == 40
    assert remote.SITES[0] == "141.0-075.0"
    for role, ids in (("train", remote.TRAIN), ("dev", remote.DEV)):
        assert Counter(plan.ROWS[s]["role"] for s in ids) == {role: 20}
        assert set(plan.SITES[s] for s in ids) == {1, 2, 3, 4, 5, 7}


@pytest.mark.parametrize(
    "entry",
    [
        "../escape",
        "probe-1/../escape",
        "probe-1/C:foo",
        "probe-1/a\\..\\hi",
        "/absolute",
        "probe-1/unsafe.pkl",
        "probe-1/valid.json",
    ],
)
def test_regular_only(tmp_path, entry):
    bundle = tmp_path / "return.tar.gz"
    out = tmp_path / "probe-1"
    with tarfile.open(bundle, "w:gz") as arc:
        item = tarfile.TarInfo(entry)
        if entry.endswith("unsafe.pkl"):
            item.type = tarfile.SYMTYPE
            item.linkname = "../escape"
            arc.addfile(item)
        else:
            item.size = 2
            arc.addfile(item, io.BytesIO(b"{}"))
    pin = remote.digest(bundle)
    with pytest.raises(ValueError):
        readback.unpack(bundle, out, "0" * 64)
    if entry.endswith("valid.json"):
        assert readback.unpack(bundle, out, pin) == (1, 2)
        assert (out / "valid.json").read_bytes() == b"{}"
        with pytest.raises(ValueError):
            readback.unpack(bundle, out, pin)
    else:
        with pytest.raises(ValueError):
            readback.unpack(bundle, out, pin)
    assert not (tmp_path / "escape").exists()


def test_panel_does_not_promote_failed_or_untested_soils(tmp_path, monkeypatch):
    eligible = sorted(set(plan.TRAIN) - set(plan.meta.LATE) - set(plan.meta.KNOWN) - {plan.meta.COLD})
    s1, s2, s4 = (next(s for s in eligible if plan.SITES[s] == c) for c in (1, 2, 4))
    for site in (s1, s2, s4):
        path = tmp_path / panel.data.OUT / "sites" / site / "index-01"
        path.mkdir(parents=True)
        (path / "complete.json").touch()
    monkeypatch.setattr(panel.data, "active", lambda _: None)

    def fake(root, s):
        return dict(
            njsc=plan.SITES[s], eligible=True, batch="batch-" + s, split=plan.SPLIT_SHA, category="example"
        ), "pin-" + s

    monkeypatch.setattr(panel.data, "index", fake)
    a = panel.assemble(tmp_path, {})
    assert set(a["sites"]) == {s2}
    assert a["reason"]["awaiting representative"] == 2
    permit = dict(permit="proof", permit_dir="paired")
    monkeypatch.setattr(panel, "decisions", lambda _: ({}, {s4: "failed nominal comparison"}, {1: permit, 4: permit}))
    b = panel.assemble(tmp_path, {s2: "recorded issue"})
    assert set(b["sites"]) == {s1}
    assert b["sites"][s1]["permit"] == "proof"
    assert len(b["excluded"]) == 450
    with pytest.raises(ValueError):
        panel.assemble(tmp_path, {plan.DEV[0]: "wrong partition"})
