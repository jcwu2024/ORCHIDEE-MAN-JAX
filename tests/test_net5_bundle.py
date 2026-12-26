"""D8 daily rebuild and archive scope checks. No old data or mounted archive required."""

from zipfile import ZipFile

import numpy as np
import pytest

from research.monthly_coarse_graining import net5_bundle as bundle
from research.monthly_coarse_graining import net5_verify as audit


def test_growth_from_daily_data_uses_december_and_1995_end(tmp_path):
    series = np.zeros((18250, 6))
    series[:, 2:4] = 1000
    series[364::365, 2] = 9
    series[364::365, 3] = 3
    series[35 * 365 - 1, 3] = 6
    fn = tmp_path / "days.npz"
    np.savez(fn, obs=series)
    truth = audit.stock(fn, "obs")
    values = audit.errors(truth, np.zeros_like(truth))
    # A constant stock contributes only in 1961–65. A pulse at 1995 enters twice with opposite signs.
    np.testing.assert_allclose(values, [[9, 3.06], [9 / 46, 9 / 46], [0, 3]])
    with pytest.raises(ValueError, match="50 annual"):
        audit.errors(truth[1:], truth[1:])


def test_roundtrip_never_includes_the_parent_bundle(tmp_path):
    source, view = tmp_path / "source", tmp_path / "view"
    folder = source / bundle.study.OUT
    folder.mkdir(parents=True)
    for name in bundle.STAGES:
        path = folder / name
        if not name.endswith(".tsv"):
            path.mkdir()
            path /= "record.txt"
        path.write_bytes(name.encode())
    members = bundle.inventory(source)
    path = tmp_path / "test.zip"
    with ZipFile(path, "x") as z:
        for key in sorted(members):
            z.write(source / key, key)
    bundle.unpack_delta(path, members, view)
    assert bundle.inventory(view) == members
    with pytest.raises(FileExistsError):
        bundle.unpack_delta(path, members, view)
    changed = {k: dict(v, sha256="0" * 64) for k, v in members.items()}
    with pytest.raises(ValueError):
        bundle.unpack_delta(path, changed, tmp_path / "bad")
    (folder / "extra").write_bytes(b"")
    with pytest.raises(ValueError, match="review extra"):
        bundle.inventory(source)


@pytest.mark.parametrize("bad", ["../bad", "outputs/research/monthly_coarse_graining/joint_ac0e292d/file"])
def test_reject_foreign_members_before_restore(tmp_path, bad):
    path = tmp_path / "extra.zip"
    with ZipFile(path, "x") as z:
        z.writestr(bad, b"x")
    entry = {bad: dict(size=1, sha256=bundle.sha(b"x"))}
    with pytest.raises(ValueError, match="unsafe|scope"):
        bundle.unpack_delta(path, entry, tmp_path / "out")
    assert not (tmp_path / "out").exists()
