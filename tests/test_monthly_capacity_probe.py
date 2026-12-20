"""Synthetic checks for the fixed capacity probe. No training NPZs are opened."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import capacity_probe as probe


def test_only_memory_is_changed():
    assert probe.network(48) == {"seed": 17, "width": 24, "memory": 48}
    assert probe.network(96) == {"seed": 17, "width": 24, "memory": 96}
    with pytest.raises(ValueError, match="fixed memory"):
        probe.network(64)


def test_fixed_projection_uses_only_final_year_observations():
    daily = np.broadcast_to(np.array([200.0, 2.0, 3.0, 4.0, 0.1, 0.2]), (730, 6)).copy()
    daily[365:, 0] = 2.0
    daily[-1, 2:4] = (40.0, 6.0)
    with jax.enable_x64():
        np.testing.assert_allclose(probe.projection(daily), 2.49, rtol=0, atol=1e-12)


def test_parameter_reverse_is_multiplier_gradient_and_matches_forward(monkeypatch):
    calls = []

    def trajectory(p, norm, site, column, params, days, *, remat):
        calls.append(remat)
        row = jnp.stack((params[0], 0.0, params[2], params[3], params[1], 0.0))
        return jnp.broadcast_to(row, (365, 6)), jnp.zeros(1)

    monkeypatch.setattr(probe, "trajectory", trajectory)
    with jax.enable_x64():
        args = (None, None, None, None, jnp.asarray([2.0, 3.0, 5.0, 7.0]), None)
        forward = probe.forecast(*args)[2]
        result = jax.value_and_grad(probe.parameter_value)(jnp.ones(4), *args)
        record = probe.reverse_values(result, float(forward))
        np.testing.assert_allclose(record["multiplier_gradient"], [2.0, 0.3, 0.05, 0.07], rtol=0, atol=1e-12)
        assert record["forward_abs_difference"] <= probe.ATOL
    assert calls == [False, True]


def fake_process():
    return NS(memory_info=lambda: NS(peak_wset=2**20))


def test_benchmark_keeps_warmup_and_three_identical_repeats():
    calls = []

    def build():
        calls.append("build")

        def call():
            calls.append("call")
            return np.array(1.0), {"kernel": 0}

        return call, {"compile": 0}

    result = probe.benchmark(build, lambda x: {"value": float(x)}, fake_process())
    assert result["status"] == "ok"
    assert calls == ["build", "call", "call", "call", "call"]
    assert len(result["samples"]) == 3
    assert result["warmup"]["output_sha256"] == result["samples"][2]["output_sha256"]
    assert result["process_peak_mib"] == 1.0


def test_failed_physics_retains_error_and_other_probe_can_run():
    def build():
        def call():
            raise ValueError("unsupported plant transition at 35088")

        return call, {"compile": 0}

    result = probe.benchmark(build, lambda x: {}, fake_process())
    assert result["status"] == "failed" and result["stage"] == "warmup"
    assert result["reason"].endswith("unsupported plant transition at 35088")
    assert result["samples"] == []


def test_projection_mismatch_preserves_all_four_finite_values_and_fails():
    def build():
        return lambda: ((np.array(1.0), np.ones(4)), {}), {}

    result = probe.benchmark(build, lambda x: probe.reverse_values(x, 2.0), fake_process(), compare_forward=True)
    assert result["status"] == "failed" and result["stage"] == "forward_value_comparison"
    assert len(result["samples"]) == 3
    assert result["samples"][2]["values"]["forward_abs_difference"] == 1.0


def test_original_adam_restarts_from_same_weights_for_each_call():
    def objective(p, norm, target):
        loss = jnp.sum((p["x"] * norm - target) ** 2)
        return loss, (loss[None], jnp.zeros(1))

    with jax.enable_x64():
        p = {"x": jnp.asarray([1.0, 2.0])}
        call, build = probe.build_training(objective, 0.002, p, jnp.asarray(1.0), (jnp.zeros(2),))
        a, _ = call()
        b, _ = call()
        assert probe.fingerprint(a) == probe.fingerprint(b)
        np.testing.assert_array_equal(p["x"], [1.0, 2.0])
        np.testing.assert_array_equal(a[1]["x"], [2.0, 4.0])
        assert build["rate"] == 0.002
        assert np.any(np.asarray(a[2][0]["x"]) != np.asarray(p["x"]))
