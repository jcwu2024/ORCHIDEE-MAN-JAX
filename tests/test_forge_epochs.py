"""Test the reusable launcher without reading teacher observations or fitting a physical model."""

from argparse import Namespace

import jax.numpy as jnp
import pytest

from research.monthly_coarse_graining import forge_epochs as ep
from research.monthly_coarse_graining import forge_method, forge_start, forge_steps


def test_whole_station_exposure_and_subsequent_order(tmp_path):
    info = dict(dataset="data", source={}, device="cpu", backend="cpu", x64=True, jax="jax", optax="optax")
    for stage, epoch in ep.schedule([2, 2, 2]):
        c = ep.binding(info, "m96", stage, epoch, "prior", "schedule")
        other = ep.binding(info, "intraday", stage, epoch, "other", "schedule")
        assert c["order"] == other["order"] and len(c["order"][-1]) == 3
        assert len(c["order"]) == (46 if stage == "P" else 91)
        assert sorted(sum(c["order"], [])) == sorted(ep.spec.pool())
        if epoch:
            assert c["order"] != ep.spec.groups(stage, 0)[1]
        with pytest.raises(ValueError, match="sampling"):
            ep.read_batches(tmp_path, dict(c, epoch=1 - epoch), 0)
        with pytest.raises(ValueError, match="partial"):
            ep.totals([], c, 0, 0)
    for counts in ([0, 1, 1], [2, 0, 1], [2, -1, 1], [1, 1001, 0]):
        with pytest.raises(ValueError):
            ep.schedule(counts)
    for name in ("../old", "a/b", "a:b"):
        with pytest.raises(ValueError, match="campaign"):
            ep.layout(tmp_path, name)


def test_resume_across_and_inside_epochs(tmp_path, monkeypatch):
    # Tiny stand-in for the expensive physical step. Use the real Adam tree, save, load and batch audit.
    a = Namespace(root=tmp_path, name="sample", epochs=[2, 1, 1], arm="m96", dataset="data", initial="seed")
    (tmp_path / ep.spec.OUT.parent).mkdir(parents=True)
    info = dict(dataset="data", source={}, device="cpu", backend="cpu", x64=True, jax="jax", optax="optax")
    monkeypatch.setattr(ep.runtime, "start", lambda *_: (None, None, {}, dict(info)))
    monkeypatch.setattr(ep.runtime, "finish", lambda *_: None)
    monkeypatch.setattr(ep.spec, "pool", lambda: {str(i): i for i in range(11)})
    monkeypatch.setattr(ep.spec, "catalog", lambda *_: None)
    monkeypatch.setattr(ep.spec, "norm", lambda _: 1.0)
    monkeypatch.setattr(forge_method, "initialize", lambda _: {"x": jnp.array([1.0])})
    w = forge_method.initialize(a.arm)
    opt = forge_steps.optimizer("P").init(w)
    monkeypatch.setattr(forge_start, "exact", lambda *_: ((w, opt, None), dict(receipt="seed")))
    interrupted = []
    sequence = []

    def fake_batch(args, proc, device, data, cfg, p, moments, i, first, last):
        stage = args.stage
        if stage == "J" and i == 2 and not interrupted:
            interrupted.append(1)
            raise RuntimeError("gap")
        sequence.append((stage, cfg["epoch"], i, first, float(p["x"][0])))
        years, length, count, _, _ = ep.spec.STAGES[stage]
        size = length * count
        sites = cfg["order"][i - 1]
        records = []
        for offset in range(0, years * 365, size):
            p, moments, _, _ = forge_steps.commit_update(stage, p, moments, w, 1)
            records.append(
                dict(
                    begin=offset + 1,
                    end=offset + size,
                    segments=count,
                    attempted=True,
                    updated=True,
                    loss=[1.0] * len(sites),
                )
            )
        row = dict(
            config=cfg,
            batch=i,
            sites=sites,
            previous=last,
            initial=first,
            step=first + len(records),
            updates=len(records),
            records=records,
            read_s=0,
            wall_s=0,
            cpu_s=0,
            peak={"peak_mib": 1},
        )
        return p, moments, row

    monkeypatch.setattr(ep.fit, "fit_batch", fake_batch)
    ep.next_epoch(a)
    ep.next_epoch(a)
    with pytest.raises(RuntimeError, match="gap"):
        ep.next_epoch(a)
    ep.next_epoch(a)
    ep.next_epoch(a)
    ep.next_epoch(a)
    home = ep.layout(tmp_path, a.name) / a.arm
    assert [x[3] for x in sequence] == [0, 50, 100, 150, 0, 1, 2, 0, 1, 2]
    assert all(x[4] > y[4] for x, y in zip(sequence, sequence[1:]))
    parent = "seed"
    for name, steps, end in (("P-000", 100, 100), ("P-001", 100, 200), ("J-000", 3, 3), ("F-000", 3, 3)):
        row, pin = ep.store.sealed(home / name)
        s = row["summary"]
        assert row["config"]["parent"] == parent and s["full_update"] == 11
        assert s["step"] == steps and s["adam_end"] == end
        parent = pin
    a.epochs = [2, 2, 1]
    with pytest.raises(ValueError, match="different experiment"):
        ep.next_epoch(a)
    a.epochs = [2, 1, 1]
    with (home / "P-000/batch-001/state.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="digest"):
        ep.next_epoch(a)
