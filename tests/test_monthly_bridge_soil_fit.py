import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_soil_fit as f


def test_epoch_schedules_cover_every_day_exactly_and_repeat_per_seed():
    schedule = next(f.schedule(43))
    assert schedule.shape == (365, 5, 232)
    np.testing.assert_array_equal(np.sort(schedule.ravel()), np.arange(423400))
    assert f.fingerprint(schedule) == f.fingerprint(next(f.schedule(43)))
    assert f.fingerprint(schedule) != f.fingerprint(next(f.schedule(71)))


def test_weight_and_optimizer_roundtrip(tmp_path):
    p = f.state0(43)
    v = f.save_state(tmp_path / "state.npz", p)
    loaded = f.load_tree(tmp_path / "state.npz", v["sha"], p)
    assert v["weights"] == f.fingerprint(loaded[0])
    assert v["state"] == f.fingerprint(loaded)
    assert f.fingerprint(loaded[0]) != f.fingerprint(f.state0(71)[0])


def test_aggregate_rejects_inconsistent_objective():
    z = np.ones((f.STEPS, len(f.FIELDS)), dtype=np.float64)
    assert f.history(z)["clipped"] == 0
    z[7, 1] = 1.1
    with pytest.raises(AssertionError):
        f.history(z)


def test_balanced_initial_update_and_gradient_probes():
    from research.monthly_coarse_graining import bridge_soil_day as d

    with jax.experimental.enable_x64() if hasattr(jax.experimental, "enable_x64") else jax.enable_x64(True):
        state = f.state0(43)
        norm = d.normalization(dict(weather_center=[0.0] * 13, weather_divisor=[1.0] * 13))
        x = d.Dawn(
            jnp.zeros((2, 48, 13)),
            jnp.zeros((2, 8)),
            jnp.full((2, 11), 0.060),
            jnp.array([[0.0] + [0.1] * 10] * 2),
            jnp.full((2,), 0.6),
        )
        profile = jnp.full((2, 48, 11), 0.24)
        roots, h, g = jax.vmap(f.root_replay.day)(x.roots, profile)
        y = d.Target(h, g, profile, jnp.full((2, 11), 0.067), roots)
        v = f.control(state[0], norm, x, y, True)
        assert v["max_error"] < 1e-7
        batch = jax.tree.map(lambda t: t[None], (x, y))
        after, rec = jax.jit(f.update)(state, norm, batch, False)
        assert rec.shape == (1, len(f.FIELDS))
        assert np.isfinite(rec).all()
        assert f.fingerprint(after[0]) != f.fingerprint(state[0])
        np.testing.assert_array_equal(state[0]["context"][0][31:42], after[0]["context"][0][31:42])
