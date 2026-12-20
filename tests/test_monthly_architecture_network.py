import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import architecture_network as arch
from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import rooted_boundary


def inputs(days=2):
    rng = np.random.default_rng(42)
    norm = net.Norm(
        net.Scale(jnp.linspace(-0.2, 0.2, 13), jnp.linspace(0.8, 1.2, 13)),
        net.Scale(jnp.asarray(0.0), jnp.asarray(1.0)),
        net.Scale(jnp.zeros(11), jnp.ones(11)),
    )
    weather = jnp.asarray(rng.normal(size=(days, 48, 13)))
    old = jnp.asarray(rng.normal(size=48))
    features = jnp.asarray(rng.normal(size=31))
    return norm, weather, old, features


def exact_tree(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(x, y)


def test_only_declared_parameter_groups_change_and_count():
    original = rooted_boundary.initialize()
    control = arch.initialize("control")
    timescale = arch.initialize("timescale")
    attention = arch.initialize("attention")
    exact_tree(original, control)
    exact_tree(
        {k: v for k, v in original.items() if k != "input"}, {k: v for k, v in timescale.items() if k != "input"}
    )
    np.testing.assert_array_equal(timescale["input"][0], original["input"][0])
    np.testing.assert_array_equal(timescale["input"][1][:24], original["input"][1][:24])
    np.testing.assert_array_equal(timescale["input"][1][48:], original["input"][1][48:])
    exact_tree(
        {k: v for k, v in original.items() if k != "temporal"},
        {k: v for k, v in attention.items() if k != "transformer"},
    )
    assert "temporal" not in attention and "transformer" in attention
    assert [sum(x.size for x in jax.tree.leaves(p)) for p in (control, timescale, attention)] == [34512, 34512, 34680]
    exact_tree(attention, arch.initialize("attention"))
    with pytest.raises(ValueError, match="width 24"):
        arch.initialize("attention", memory=96)
    with pytest.raises(ValueError, match="unknown architecture"):
        arch.initialize("other")


def test_control_matches_original_and_timescale_encoder_matches_control():
    norm, weather, old, features = inputs()
    p = arch.initialize("control")
    expected = net.encode(p, norm, weather)
    code = arch.encode(p, norm, weather, variant="control")
    exact_tree(code, expected)
    np.testing.assert_array_equal(
        arch.remember(p, old, features, code.summary[0], variant="control"),
        net.remember(p, old, features, code.summary[0]),
    )
    exact_tree(arch.encode(arch.initialize("timescale"), norm, weather, variant="timescale"), expected)


def test_timescale_prior_and_paired_retention_equation():
    control = arch.initialize("control")
    p = arch.initialize("timescale")
    original_keep = jax.nn.sigmoid(control["input"][1][:48])
    fast, additional = jnp.split(jax.nn.sigmoid(p["input"][1][:48]), 2)
    np.testing.assert_allclose(
        jnp.concatenate((fast, fast + (1 - fast) * additional)), original_keep, rtol=1e-14, atol=1e-14
    )

    _, _, old, features = inputs()
    descriptor = jnp.arange(72, dtype=jnp.float64) / 72
    a, b, c = jnp.split(net.dense(p["input"], jnp.concatenate((features, descriptor))), 3)
    d, e, f = jnp.split(net.dense(p["hidden"], old), 3)
    fast, additional = jnp.split(jax.nn.sigmoid(a + d), 2)
    slow = fast + (1 - fast) * additional
    assert np.all(np.asarray(slow >= fast))
    keep = jnp.concatenate((fast, slow))
    expected = keep * old + (1 - keep) * jnp.tanh(c + jax.nn.sigmoid(b + e) * f)
    np.testing.assert_array_equal(arch.remember(p, old, features, descriptor, variant="timescale"), expected)

    def varied_bias(bias):
        changed = dict(p, input=(p["input"][0], bias))
        return jnp.sum(arch.remember(changed, old, features, descriptor, variant="timescale"))

    grad = jax.grad(varied_bias)(p["input"][1])
    assert np.all(np.isfinite(grad))
    assert np.all(np.abs(grad[:24]) > 0) and np.all(np.abs(grad[24:48]) > 0)


def test_attention_per_day_isolation_and_position_dependence():
    norm, weather, _, _ = inputs()
    p = arch.initialize("attention")
    combined = arch.encode(p, norm, weather, variant="attention")
    assert isinstance(combined, net.Code) and combined.rows.shape == (2, 48, 24) and combined.summary.shape == (2, 72)
    for i in range(2):
        individual = arch.encode(p, norm, weather[i], variant="attention")
        np.testing.assert_allclose(combined.rows[i], individual.rows, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(combined.summary[i], individual.summary, rtol=1e-12, atol=1e-12)
    changed = arch.encode(p, norm, weather.at[1].add(10), variant="attention")
    np.testing.assert_array_equal(combined.rows[0], changed.rows[0])
    np.testing.assert_array_equal(combined.summary[0], changed.summary[0])
    flipped = arch.encode(p, norm, weather[0, ::-1], variant="attention")
    assert not np.allclose(combined.summary[0], flipped.summary)
    np.testing.assert_allclose(
        combined.summary,
        (
            jnp.swapaxes(jax.nn.softmax(net.dense(p["attention"], combined.rows), axis=-2), -1, -2) @ combined.rows
        ).reshape(2, 72),
        rtol=1e-14,
        atol=1e-14,
    )


def test_rematerialized_block_map_agrees_and_supports_full_year_shape(monkeypatch):
    p = arch.initialize("attention")
    norm, weather, _, _ = inputs(days=4)
    shape = jax.eval_shape(
        lambda x: arch.encode(p, norm, x, variant="attention"),
        jax.ShapeDtypeStruct((365, 48, 13), weather.dtype),
    )
    assert shape.rows.shape == (365, 48, 24) and shape.summary.shape == (365, 72)
    direct = arch.encode(p, norm, weather, variant="attention")

    def loss(qkv_weight, x):
        transformer = dict(p["transformer"], qkv=(qkv_weight, p["transformer"]["qkv"][1]))
        return jnp.mean(arch.encode(dict(p, transformer=transformer), norm, x, variant="attention").summary ** 2)

    gradient = jax.grad(loss, argnums=(0, 1))
    direct_gradient = gradient(p["transformer"]["qkv"][0], weather)
    monkeypatch.setattr(arch, "DAYS_PER_BLOCK", 2)
    mapped = arch.encode(p, norm, weather, variant="attention")
    for a, b in zip(direct, mapped, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    mapped_gradient = gradient(p["transformer"]["qkv"][0], weather)
    for a, b in zip(direct_gradient, mapped_gradient, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        assert np.isfinite(b).all() and np.any(np.asarray(b) != 0)


@pytest.mark.parametrize("variant", arch.VARIANTS)
def test_finite_network_parameter_and_weather_gradients(variant):
    norm, weather, old, features = inputs()
    p = arch.initialize(variant)
    weather = weather[0]

    def loss(weights, x):
        code = arch.encode(weights, norm, x, variant=variant)
        state = arch.remember(weights, old, features, code.summary, variant=variant)
        return jnp.mean(code.rows**2) + jnp.mean(state**2)

    gradient, dx = jax.grad(loss, argnums=(0, 1))(p, weather)
    assert np.isfinite(dx).all() and np.any(np.asarray(dx) != 0)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(gradient))
    assert np.any(np.asarray(gradient["stem"][0]) != 0)
    assert np.any(np.asarray(gradient["input"][0]) != 0)
    if variant == "attention":
        assert np.any(np.asarray(gradient["transformer"]["qkv"][0]) != 0)
