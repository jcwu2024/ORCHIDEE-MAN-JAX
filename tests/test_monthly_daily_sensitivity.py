"""Sensitivity fidelity and hard-supply-event checks without a model run."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_sensitivity as d


def make_probe():
    n = d.PREFIX
    flags = np.zeros((n, 14), dtype=int)
    gate = np.zeros((n, 48), dtype=bool)
    supply = gate.copy()
    active = gate.copy()
    return d.Probe(np.ones(6), np.ones(6), np.asarray(0), flags, gate, supply, active, np.asarray(0.01))


def test_detect_supply_changes_even_when_daily_count_is_same():
    base = make_probe()
    other = make_probe()
    base.supply[4, 3] = True
    other.supply[4, 5] = True
    base.flags[4, 1] = other.flags[4, 1] = 1
    other.emitted_gate[4, 5] = True
    d.validate_probe(base)
    d.validate_probe(other)
    changed = d.branch_events(base, other)
    assert changed["days"] == 0 and changed["supply_count"] == 0
    assert changed["supply"] == {"intervals": 2, "days": 1, "first_day": 5, "first_half_hour": 4}
    assert changed["emitted_gate"]["intervals"] == 1
    other.flags[4, 1] = 0
    with pytest.raises(AssertionError):
        d.validate_probe(other)


def test_comparison_preserves_entry_sign_relative_and_known_zero():
    x = np.array([[2.0, 0.0, 0.5], [-1.0, 1e-12, 2.0]])
    y = np.array([[1.0, 0.0, -0.5], [-1.0, 0.0, 2.0]])
    report = d.numerical_comparison(x, y)
    assert report["entries_above_gate"] == 2
    assert report["sign_disagreements"] == 2
    assert report["relative_delta"][0] == [1.0, None, -2.0]
    assert report["relative_delta"][1][1] is None
    with pytest.raises(ValueError, match="shape"):
        d.numerical_comparison(x, y[:, :1])


def mock_record(baseline, slope):
    jacobian = np.ones((4, 6)) * slope
    prefix = {"GPP": baseline, "NPP": 2 * baseline, "resp_maint": 3 * baseline, "resp_growth": 4 * baseline}
    response = []
    for scale in d.VCMAX:
        change = (scale - 1) * slope
        response.append(
            dict(
                vcmax_scale=scale,
                features=[baseline + change] * 6,
                prefix_flux_sums={k: v + change for k, v in prefix.items()},
                prefix_zeros=int(scale == 0.9),
                events={},
            )
        )
    return dict(
        value=[baseline] * 6,
        jacobian=jacobian.tolist(),
        grad=(jacobian @ d.SCALE).tolist(),
        fd=np.repeat(jacobian[None], 2, axis=0).tolist(),
        steps=list(d.STEPS),
        response=response,
        branch_changes=[dict(h=h, axis=k, events=[{}, {}]) for h in d.STEPS for k in d.PARAMS],
    )


def test_fidelity_compares_actual_response_not_just_baseline_or_ad():
    candidate = mock_record(10.0, -2.0)
    reference = mock_record(20.0, 2.0)
    # Each model is locally AD/FD consistent, yet their physical sensitivities oppose.
    jvp = np.asarray(candidate["jacobian"])
    assert d.physical.assess(jvp, np.asarray(candidate["grad"]), np.asarray(candidate["fd"]))["fd_each_entry_any_step"]
    report = d.fidelity(candidate, reference)
    assert report["jacobian"]["sign_disagreements"] == 24
    assert report["vcmax"][0]["feature_response"]["sign_disagreements"] == 6
    assert report["vcmax"][2]["prefix_response"]["sign_disagreements"] == 4
    assert report["vcmax"][1]["feature_response"]["entries_above_gate"] == 0


def test_jvp_shape_and_scalar_vjp_projection(monkeypatch):
    matrix = jnp.arange(24.0, dtype=jnp.float64).reshape(4, 6) + 1

    def pretend_cached(q, *v, remat=False):
        obs = jnp.tile(q @ matrix, (d.PREFIX, 1))
        return None, SimpleNamespace(obs=obs)

    monkeypatch.setattr(d, "cached", pretend_cached)
    q = jnp.ones(4)
    (_, scores), (dots, rows) = d.jacobian(q)
    reverse = jax.grad(lambda x: d.projection(x, remat=True)[0])(q)
    np.testing.assert_allclose(scores, q @ matrix, rtol=1e-12)
    np.testing.assert_allclose(rows, matrix, rtol=1e-12)
    np.testing.assert_allclose(dots, matrix @ d.SCALE, rtol=1e-12)
    np.testing.assert_allclose(reverse, dots, rtol=1e-12)


def test_public_alignment_validates_discrete_fields_and_all_float_leaves():
    a = {"x": np.array([1.0, 2.0]), "clock": np.array([48, 96])}
    b = {"x": np.array([1.0, 2.0 + 1e-10]), "clock": np.array([48, 96])}
    assert not d.compare_arrays(a, b)["exact"]
    b["clock"][0] = 49
    with pytest.raises(AssertionError):
        d.compare_arrays(a, b)
    b["clock"][0] = 48
    b["x"][0] = 1.01
    with pytest.raises(AssertionError):
        d.compare_arrays(a, b)
