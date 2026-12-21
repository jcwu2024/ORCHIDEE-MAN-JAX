"""B13a extraction checks without running a physical trajectory."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_nodes_capture as c


def test_capture_domain():
    sites = [f"{s:03d}.0-111.0" for s in range(58)]
    assert c.cases("pilot", sites) == [(c.PILOT, "base")]
    ids = [i for shard in c.SHARDS for i in c.cases(shard, sites)]
    assert len(ids) == len(set(ids)) == 290
    assert set(ids) == {(s, a) for s in sites for a in c.arc.ARMS}
    with pytest.raises(ValueError):
        c.cases("0", sites[::-1])


def test_old_support_cannot_cross_even_under_numeric_tolerance():
    names = ("roots", "shumdiag", "humrel", "next_humrel", "growth", "us", "obs", "leaf")
    old = {k: np.zeros((2, 2)) for k in names}
    old["active"] = np.zeros((2, 2), bool)
    assert c.compare(old, old)["maximum"] == 0.0
    for k in names[:-1]:
        changed = dict(old)
        changed[k] = np.full((2, 2), 1.0e-14)
        with pytest.raises(AssertionError):
            c.compare(changed, old)
    with pytest.raises(AssertionError):
        c.compare(dict(old, active=~old["active"]), old)
    assert c.compare(dict(old, leaf=old["leaf"] + 1.0e-10), old)["different"] == {"leaf": 1.0e-10}
    with pytest.raises(ValueError):
        c.compare(dict(old, leaf=old["leaf"] + 1.0e-6), old)


def test_capture_low_and_mixed_recorded_and_last_step_is_exact():
    x = np.full((3, 48, 11), 0.20)
    x[1, 1] = 0.02
    x[1, 2, 4] = 0.04
    r = c.node_checks(x, x[:, -1], x.shape)
    assert r["under"] == r["mixed"] == r["incompatible"] == 1
    with pytest.raises(AssertionError):
        c.node_checks(x, x[:, -1] + 1.0e-14, x.shape)
    x[2, 0, 4] = 0.5
    with pytest.raises(ValueError):
        c.node_checks(x, x[:, -1], x.shape)


def test_exact_capture_packet_and_tamper(tmp_path, monkeypatch):
    x = np.full((3, 48, 11), 0.12)
    f = tmp_path / "site.npy"
    monkeypatch.setattr(c, "SHAPE", x.shape)
    record = c.store(f, x)
    np.testing.assert_array_equal(c.load(f, record), x)
    with pytest.raises(FileExistsError):
        c.store(f, x)
    with f.open("ab") as fp:
        fp.write(b"extra")
    with pytest.raises(ValueError):
        c.load(f, record)
