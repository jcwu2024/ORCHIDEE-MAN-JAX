"""Small checks for the shared training loader, optimizer and schedule."""

from collections import Counter
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_boundary as b
from research.monthly_coarse_graining import daily_fit as old
from research.monthly_coarse_graining import shared_data as data
from research.monthly_coarse_graining import shared_fit as train


def fake_sample(seed, n=4):
    rng = np.random.default_rng(seed)
    h = rng.random((n, 48))
    q = rng.normal(0.02, 0.001, (n, 48))
    t = rng.normal(295, 3, (n, 48, 11))
    target = b.Fields(h, q + rng.normal(0.0, 0.002, h.shape), h, t, rng.random(t.shape))
    return old.Sample(
        rng.random(47),
        rng.normal(size=(n, 48, 13)),
        q,
        rng.random((n, 8)),
        target,
        rng.random((n, 11)),
        rng.random((n, 11)),
    )


def test_population_normalizer_matches_stack():
    rows = [fake_sample(i) for i in range(6)]
    expected = old.normalize(rows)
    actual = data.normalize(iter(rows))
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-13), expected, actual)
    with pytest.raises(ValueError):
        data.normalize([])


def test_balanced_seed_and_last_batch():
    ds = SimpleNamespace(rows={"a": 1, "b": 2, "c": 3})
    seq = list(train.steps(ds, 2, 17, 4))
    assert seq == list(train.steps(ds, 2, 17, 4)) and seq != list(train.steps(ds, 2, 21, 4))
    for epoch in (1, 2):
        batches = [s for e, s in seq if e == epoch]
        assert [len(s) for s in batches] == [4, 4, 4, 3]
        assert Counter(k for s in batches for k in s) == Counter((s, a) for s in ds.rows for a in old.FIT_ARMS)
    with pytest.raises(ValueError):
        list(data.schedule(["a", "a"], 1, 1))


def test_admission_records_every_failure(monkeypatch, tmp_path):
    ordered = [("a", "train"), ("b", "train"), ("v", "validation"), ("t", "test")]
    monkeypatch.setattr(data, "selection", lambda _: (ordered, data.SELECTION))
    assert data.group_sites(tmp_path, "train") == ["a", "b"]
    with pytest.raises(ValueError, match="prefix"):
        data.group_sites(tmp_path, "test", 1)
    monkeypatch.setattr(data.panel, "terminal", lambda *a: False)
    with pytest.raises(ValueError, match="pending"):
        data.roster(tmp_path, "train")
    monkeypatch.setattr(data.panel, "terminal", lambda *a: True)
    dest = tmp_path / "label-receipts"
    dest.mkdir()
    for site in ("a", "b"):
        (dest / f"{site}.json").write_text(
            '{"status":"failed","case_receipt_sha256":"q","reason":"outside"}', encoding="utf8"
        )
    assert [r["site"] for r in data.roster(tmp_path, "train")["rows"]] == ["a", "b"]
    with pytest.raises(ValueError, match="usable"):
        data.Training(tmp_path, {}, "", 1, None)
    monkeypatch.setattr(data, "selection", lambda _: (ordered, "unexpected"))
    with pytest.raises(ValueError, match="unknown"):
        data.group_sites(tmp_path, "train")


def test_conditional_is_original_objective_with_batch_one(tmp_path):
    with jax.enable_x64(True):
        s = fake_sample(8)
        p = b.initialize(width=4, memory=4)
        norm = data.normalize([s])
        batched = jax.tree.map(lambda x: x[None], s)
        loss, (parts, miss) = train.conditional_objective(p, norm, s)
        expected, (terms, counts) = old.objective(p, norm, batched)
        np.testing.assert_allclose(loss, expected, rtol=1e-13)
        np.testing.assert_allclose(parts, terms[0], rtol=1e-13)
        np.testing.assert_array_equal(miss, counts)
        init, step = train.optimizer(0.001)
        m = init(p)
        p, m, _, _ = step(p, m, jax.tree.map(lambda x: x + 1, p))
        digest = train.save_tree(tmp_path / "mom.npz", m)
        loaded = train.load_tree(tmp_path / "mom.npz", digest, init(p))
        jax.tree.map(np.testing.assert_array_equal, loaded, m)
        with pytest.raises(ValueError):
            train.load_tree(tmp_path / "mom.npz", digest, p)
