import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_fit as fit


def test_history_reconstructs_average_and_optional_contrasts():
    v = np.ones((3, len(fit.b.FIELDS)))
    v[:, -1] = 0
    v[:, -3] = [0.5, 1.1, 1.2]
    assert fit.history(v, "plain")["clipped"] == 2
    with pytest.raises(AssertionError):
        fit.history(v, "joint")
    v[:, 0] = 1.4
    assert np.isclose(fit.history(v, "response")["total"], 1.4)
    with pytest.raises(AssertionError):
        fit.history(v, "signal")
    v[0, -1] = 1
    with pytest.raises(ValueError):
        fit.history(v, "response")
    v[0, -1] = 0
    v[1, 1] = np.nan
    with pytest.raises(ValueError):
        fit.history(v, "joint")


def test_saved_moments_and_weights_must_belong_to_the_step(tmp_path):
    state = fit.b.state0(43)
    cp = fit.soil.save_state(tmp_path / "state01.npz", state)
    epoch = dict(epoch=1, checkpoint=cp)
    other = fit.read_state(tmp_path, epoch, 43, 0)
    jax.tree.map(np.testing.assert_array_equal, state, other)
    with pytest.raises(ValueError):
        fit.read_state(tmp_path, epoch, 43, 1)
    with pytest.raises(ValueError):
        fit.read_state(tmp_path, dict(epoch, epoch=2), 43, 0)
    with pytest.raises(ValueError):
        fit.read_state(tmp_path, dict(epoch, checkpoint=dict(cp, weights="other")), 43, 0)


def test_one_ordered_five_arm_window_with_no_holdout_in_training():
    shape = (1, 5, 1460, 48)
    one = np.ones((1, 5, 1460, 1))
    h = np.broadcast_to(one, shape)
    a = np.broadcast_to(one[..., None], (*shape, 11))
    plant = np.zeros((1, 5, 1460, 8))
    plant[:, :, ::365, -1] = 1
    plant[..., 0] = np.arange(1460)
    plant[..., 1] = np.arange(5)[:, None]
    soil = dict(
        plant=plant,
        weather=np.ones((1, 1460, 48, 13)),
        reset=np.ones((1, 11)),
        h=h,
        growth=h,
        profile=a,
        roots=np.ones((1, 5, 1460, 11)),
    )
    proposal = dict(wet=a, amount=a, h=h, growth=h, dq=h, gs=h, target_dq=h, transpir=h)
    x, y = fit.b.extract(soil, proposal, 0, 1095, 365)
    assert x.plant.shape == (365, 5, 8) and y.dq.shape == (365, 5, 48)
    np.testing.assert_array_equal(x.plant[:, 1, 0], np.arange(1095, 1460))
    np.testing.assert_array_equal(x.plant[10, :, 1], np.arange(5))
    with pytest.raises(ValueError):
        fit.b.extract(soil, proposal, 0, 1460, 365)
    with pytest.raises(ValueError):
        fit.b.extract(soil, proposal, 0, 1, 365)
