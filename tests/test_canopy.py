"""D11 metadata and failure-path checks. No model or device is run here."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import canopy_data as data
from research.monthly_coarse_graining import canopy_inputs as inputs
from research.monthly_coarse_graining import canopy_run as launch
from research.monthly_coarse_graining import canopy_train as train
from research.monthly_coarse_graining import forge_checkpoint as ck
from research.monthly_coarse_graining import forge_pool as pool


def test_population():
    roster = data.schedule()
    assert roster["train-001"] == ["133.0-089.0", "173.0-095.0", "269.0-111.0", "101.0-111.0"]
    assert roster["train-091"] == ["287.0-093.0", "273.0-097.0", "187.0-091.0"]
    assert roster["dev-001"][0] == "089.0-109.0"
    all_sites = sum(roster.values(), [])
    assert len(set(all_sites)) == len(all_sites) == 430
    assert set(all_sites) | {data.MISSING} == set(pool.pool()) | set(data.plan.DEV)
    assert pool.digest(pool.HERE / "CANOPY_PROTOCOL.md") == train.PLAN
    assert data.manifest()["physics"] == pool.PHYSICS


def test_corrupt_or_swapped_shard(tmp_path):
    path = tmp_path / "train-001.zip"
    path.write_bytes(b"abc")
    sites = inputs.roster()["train-001"]
    record = dict(sha256=pool.digest(path), size=3, sites=sites)
    index = dict(shards={"train-001": record})
    assert inputs.validated(tmp_path, "train-001", index) == path
    record.update(sites=sites[::-1])
    with pytest.raises(ValueError):
        inputs.validated(tmp_path, "train-001", index)
    record.update(sites=sites)
    path.write_bytes(b"acb")
    with pytest.raises(ValueError):
        inputs.validated(tmp_path, "train-001", index)


def test_transport_keeps_bits():
    rng = np.random.default_rng(43)
    raw = dict(
        stempdiag=rng.normal(size=(3, 48, 11)),
        qsurf=rng.normal(size=(3, 48)),
        roots=np.array([-0.0, 0.0]),
        flag=np.array([True, False]),
        clock=np.arange(144).reshape((3, 48)),
    )
    packed = data.pack_arrays(raw)
    recovered = data.codec.unpack(inputs.from_npz(packed))
    for k, v in raw.items():
        assert v.dtype == recovered[k].dtype and v.shape == recovered[k].shape and v.tobytes() == recovered[k].tobytes()
    assert packed == data.pack_arrays(raw)


def test_affinity():
    assert launch.choose({1, 2, 4}, [], lambda n: n % 2) == [1, 2]
    with pytest.raises(ValueError):
        launch.choose({2, 4}, [], lambda n: n % 2)
    with pytest.raises(ValueError):
        launch.choose({1, 2}, [1, 3], lambda n: n)


def test_cursor_retains_rejection_and_ignores_uncommitted(tmp_path):
    seed, order = pool.groups("F")
    cfg = dict(seed=seed, order=order, stage="F")
    link = None
    for i in (1, 2):
        path = ck.folder(tmp_path, i)
        path.mkdir()
        (path / "state.npz").write_bytes(b"opaque")
        x = dict(
            attempted=True,
            updated=(i == 1),
            segments=50,
            begin=1,
            end=18250,
            clock=876000,
            loss=[1.0] * 4,
            failure="checked",
        )
        row = dict(
            config=cfg,
            sites=order[i - 1],
            batch=i,
            initial=i - 1,
            step=1,
            updates=int(i == 1),
            records=[x],
            previous=link,
            state=pool.digest(path / "state.npz"),
        )
        link = train.store.seal(path, row)
    (tmp_path / "pending-3-1").mkdir()
    rows, final = train.cursor(tmp_path, cfg)
    assert len(rows) == 2 and rows[-1]["step"] == 1 and final == link
    path = ck.folder(tmp_path, 4)
    path.mkdir()
    (path / "complete.json").write_text(json.dumps({"report": "test"}))
    with pytest.raises(ValueError, match="noncontiguous"):
        train.cursor(tmp_path, cfg)


def test_reject_nonfinite_and_bad_counter():
    assert train.compare([0], [1e-10]) == 1e-10
    with pytest.raises(ValueError):
        train.compare([np.nan], [0])
    with pytest.raises(AssertionError):
        train.compare([1], [1.000000001], exact=True)


def test_pause_reports_same_next_group_with_restored_arrays(monkeypatch):
    seed, order = pool.groups("F")
    cfg = dict(seed=seed, order=order)
    p = {"weights": np.arange(3, dtype=np.float64)}
    opt = [np.array(1, dtype=np.int32), np.zeros(3)]
    monkeypatch.setattr(ck, "adam_count", lambda moments: int(moments[0]))
    state = train.proof(p, opt, cfg, [{"sites": order[0]}])
    assert state["next_batch"] == 2 and state["next_sites"] == order[1]
    assert state["adam"] == 1 and len(state["order_sha256"]) == 64
    assert state == train.proof(p, [x.copy() for x in opt], cfg, [{"sites": order[0]}])
    opt[1][0] = 1.0
    assert state["optimizer"] != train.proof(p, opt, cfg, [{"sites": order[0]}])["optimizer"]
