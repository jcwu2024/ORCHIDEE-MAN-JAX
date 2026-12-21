"""Small integration checks for split, replay, mask and optimizer contracts."""

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_excess_fit as f


def test_split_precedes_flattening():
    packet = {
        k: np.broadcast_to(np.arange(2190)[None, :, None], (5, 2190, 2))
        for k in ("x", "physical", "target", "old", "lit")
    }
    train = {k: np.empty((1, 5, 1460, 2)) for k in ("x", "physical", "target")}
    test = {k: np.empty((1, 5, 730, 2)) for k in packet}
    f.split_site(train, test, 0, packet)
    for x in train.values():
        assert x.max() == 1459
    for x in test.values():
        assert x.min() == 1460 and x.max() == 2189


def test_schedule_and_replay():
    order = next(f.schedule(43))
    assert order.shape == (730, 1160)
    np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(846800))
    np.testing.assert_array_equal(order, next(f.schedule(43)))
    assert not np.array_equal(order, next(f.schedule(71)))


@pytest.mark.parametrize("mode", ["coupled", "direct"])
def test_epoch_preserves_order_and_uses_adam_clipping(tmp_path, mode):
    rng = np.random.default_rng(110)
    x = rng.standard_normal((48, 46)) * 4
    target = rng.random(48) * 20
    p = f.head.initialize(43)
    state = p, f.OPT.init(p)
    indices = rng.permutation(len(x)).reshape(4, 12)
    actual, log = f.epoch(state, x, target, indices, mode)
    assert int(actual[1][1][0].count) == 4
    assert log.shape == (4, len(f.FIELDS)) and np.max(log[:, 5]) > 1.0
    for i, ids in enumerate(indices):
        state, stats = f.step(state, x[ids], target[ids], mode)
        np.testing.assert_allclose(stats, log[i], rtol=1e-11, atol=1e-12)
    for v, expected in zip(jax.tree.leaves(actual), jax.tree.leaves(state), strict=True):
        np.testing.assert_allclose(v, expected, rtol=1e-11, atol=1e-12)
    record = f.save_npz(tmp_path / "weights.npz", f.weights(actual[0]))
    loaded = f.restore(tmp_path, record)
    for v, expected in zip(jax.tree.leaves(loaded), jax.tree.leaves(actual[0]), strict=True):
        np.testing.assert_array_equal(v, expected)
    with pytest.raises(ValueError):
        f.restore(tmp_path, dict(record, sha="changed"))


def test_live_predictions_use_only_forward_inputs():
    x = np.zeros((1, 5, 116, 2, 46))
    samples = {"x": x, "physical": np.full_like(x, 2)}
    p = f.head.initialize(43)
    y = f.predict(p, samples, "coupled")
    assert y.shape == (1, 5, 116, 2)
    np.testing.assert_allclose(y, 0.5 * np.log(2))
    assert not np.allclose(y, f.predict(p, samples, "physical"))
    samples["physical"][:] = np.nan
    np.testing.assert_array_equal(f.predict(p, samples, "coupled"), y)


def test_reject_loss_and_nonfinite_gradients():
    rows = np.zeros((f.N // f.BATCH, len(f.FIELDS)))
    f.audit_history(rows, "canopy")
    rows[1, 2] = 1.0
    with pytest.raises(AssertionError):
        f.audit_history(rows, "canopy")
    rows[1, 5] = np.nan
    with pytest.raises(ValueError):
        f.audit_history(rows, "direct")
