"""B17 checkpoint and control regressions without physical model inputs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_lag as lag
from research.monthly_coarse_graining import bridge_lag_control as control
from research.monthly_coarse_graining import bridge_lag_fit as fit
from research.monthly_coarse_graining import bridge_lag_objective as objective
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import rooted_boundary


def test_lag_checkpoint_includes_injection_and_adam(tmp_path):
    p = lag.initialize(rooted_boundary.initialize(43), 43)

    def scale(n):
        return net.Scale(np.zeros(n), np.ones(n))

    norm = net.Norm(scale(13), scale(()), scale(11))
    init, update = fit.shared_fit.optimizer(1e-4)
    g = jax.tree.map(jnp.ones_like, p)
    after, moments, _, _ = update(p, init(p), g)
    name, opt = fit.window_fit.ck_files(1)
    ck = dict(
        file=name,
        optimizer=opt,
        sha=fit.shared_fit.fit.save(tmp_path / name, after, norm),
        optimizer_sha=fit.shared_fit.save_tree(tmp_path / opt, moments),
    )
    record = dict(contract=dict(seed=43), rate=1e-4, checkpoints={"1": ck})
    loaded = fit.restore(tmp_path, record, 1)
    jax.tree.map(np.testing.assert_array_equal, loaded, (after, norm, moments))
    ck["optimizer_sha"] = "0" * 64
    with pytest.raises(ValueError):
        fit.restore(tmp_path, record, 1)


def test_control_distinguishes_original_and_projected_gradients():
    p = dict(
        m48=dict(a=jnp.array([0.12, 0.24])), lag=dict(read=jnp.ones(2), pool=jnp.ones(2), inject=jnp.zeros((1, 2)))
    )
    grad = jax.tree.map(jnp.zeros_like, p)
    grad["m48"]["a"] = jnp.array([0.35, 0.68])
    grad["lag"]["inject"] = jnp.ones((1, 2))
    init, update = fit.shared_fit.optimizer(1e-4)
    metrics = dict.fromkeys(
        ("original", "A", "B", "D", "smooth_B", "smooth_D", "loss", "scales", "cotangent_norm"), 0.0
    )
    row = dict(
        stats=[0.0] * 9,
        key=["s", "base"],
        years=6,
        parts=[0.0] * 15,
        loss=0.0,
        term=0.0,
        error=[0.0] * 6,
        trajectory=[0.0] * 6,
    )
    metrics.update(examples=[row])
    info = dict(obs=[np.arange(18.0).reshape(3, 6)], labels=[np.arange(18.0)], adj=np.ones(4))
    left = (metrics, grad["m48"], dict(info, grads=[grad["m48"]]))
    right = (metrics, grad, dict(info, grads=[grad]))
    check, new = control.compare(left, right, update, init(p["m48"]), p, init(p))
    assert check["max_abs"] < 1e-12 and np.all(new["lag"]["inject"] != 0)
    grad["lag"]["inject"] = jnp.zeros((1, 2))
    with pytest.raises(ValueError, match="missing B17"):
        control.compare(left, right, update, init(p["m48"]), p, init(p))


def test_unregistered_identity(tmp_path):
    with pytest.raises(ValueError):
        fit.location(tmp_path, "fit", "other", 43)
    with pytest.raises(ValueError):
        fit.location(tmp_path, "fit", "canopy", 17)
    with pytest.raises(ValueError):
        objective.kernels("other")
