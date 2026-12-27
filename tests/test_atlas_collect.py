import io
import tarfile

import pytest

from research.monthly_coarse_graining import atlas_collect as grab


def test_bound_overlay():
    tag = dict(first=1961, through=2010, anchor="-", overlay=grab.OVERLAY, unit_shell=grab.SHELL, job={"index": 5})
    assert grab.identity(tag, 5, 0) == (1961, "-")
    for key, bad in [("first", 1963), ("through", 2009), ("overlay", "changed"), ("anchor", "changed")]:
        with pytest.raises(ValueError):
            grab.identity(dict(tag, **{key: bad}), 5, 0)


@pytest.mark.parametrize("names", [["../x"], ["y", "y"], ["one/two/three"]])
def test_replay_files(names):
    buffer = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=buffer) as tar:
        for k in names:
            e = tarfile.TarInfo("r/" + k)
            e.size = 1
            tar.addfile(e, io.BytesIO(b"f"))
    with pytest.raises(ValueError):
        grab.files(buffer.getvalue(), "r")
