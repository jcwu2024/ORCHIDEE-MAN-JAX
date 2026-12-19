import numpy as np
import pytest

from research.monthly_coarse_graining import shared_gradient as gradient


def test_branch_count_detects_half_hour_exchange_with_equal_daily_count():
    def probe(supply):
        return gradient.Probe(
            np.zeros(78),
            supply.copy(),
            supply,
            supply.copy(),
            np.ones((2, 11), bool),
            np.zeros(2, bool),
            np.zeros(2, bool),
            0.1,
        )

    a = np.zeros((2, 48), bool)
    a[0, 2] = True
    b = np.zeros_like(a)
    b[0, 3] = True
    result = gradient.events(probe(a), probe(b))
    assert result["supply"] == {"changes": 2, "days": 1, "first_day": 1}
    assert not result["observed_fixed"]


def test_fd_and_vjp_evidence_preserves_missing_and_disagreement():
    jac = np.arange(312.0).reshape(78, 4) / 100
    sigma = np.full(78, 2.0)
    cotangent = np.linspace(0.5, 1.5, 78) / (78 * sigma)
    finite = np.stack((jac.copy(), jac.copy()))
    finite[0, :, 2] = np.nan
    finite[1, 0, 1] += 5
    result = gradient.agreement(jac, jac.T @ cotangent, finite, sigma, cotangent)
    assert result["reverse_ok"] and result["fd_missing"] == 78
    assert result["fd_misses"][0][2] is None and result["fd_misses"][1][1] == 1
    assert result["each_entry_any_step"]
    other = gradient.agreement(jac, jac.T @ cotangent + 0.1, finite, sigma, cotangent)
    assert not other["reverse_ok"]


def test_physical_fidelity_reports_sign_and_zero_reference():
    physical = np.ones((78, 4))
    physical[:, 3] = 0
    candidate = physical.copy()
    candidate[0, 0] = -1
    candidate[:, 1] *= 2
    result = gradient.fidelity(candidate, physical, np.ones(78))
    assert result["sign_disagreements"] == [1, 0, 0, 0]
    assert result["normalized_relative_l2"][1] == pytest.approx(1)
    assert result["normalized_relative_l2"][3] is None


def test_forecast_alignment_checks_every_field_and_prefix():
    actual = {"obs": np.ones((2, 6)), "clock": np.array([48, 96])}
    reference = {"obs": np.ones((3, 6)), "clock": np.array([48, 96, 144])}
    assert gradient.compare_forward(actual, reference)["exact"]
    reference["clock"][0] = 47
    with pytest.raises(AssertionError):
        gradient.compare_forward(actual, reference)


def test_executable_cache_uses_current_inputs(monkeypatch):
    calls = []

    def compile_fake(fn, *values):
        calls.append(values)
        return fn, {"compiled": True}

    monkeypatch.setattr(gradient, "compile_checked", compile_fake)
    proc = type("Process", (), {"memory_info": lambda self: type("Memory", (), {"peak_wset": 100})()})()
    cache = gradient.Cache(proc)
    func = lambda x: x * 2  # noqa: E731
    first, one = cache.build("model", func, np.array([1.0]))
    second, two = cache.build("model", func, np.array([7.0]))
    cache.build("model", func, np.array([1.0, 2.0]))
    assert not one["reused"] and two["reused"] and len(calls) == 2
    np.testing.assert_array_equal(first(np.array([1.0])), [2])
    np.testing.assert_array_equal(second(np.array([7.0])), [14])


def test_jvp_vjp_on_a_known_calibration_map():
    import jax
    import jax.numpy as jnp

    with jax.enable_x64():
        matrix = jnp.arange(312.0).reshape(78, 4) / 1000
        q = jnp.ones(4)
        weights = jnp.linspace(0.5, 1.5, 78) / 78
        fn = lambda z: matrix @ z  # noqa: E731
        jac = jax.jacfwd(fn)(q)
        rev = jax.grad(lambda z: jnp.vdot(weights, fn(z)))(q)
        np.testing.assert_allclose(np.asarray(jac).T @ weights, rev, atol=1e-12)
