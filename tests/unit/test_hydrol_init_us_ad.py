import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba.hydrol import HYDROL_INIT_RESTART_EXPVAL, hydrol_init_us_state


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_us_restart_selected_layers_keep_their_source_derivatives(dtype):
    value = np.full((2, 2, 1, 3), 0.25, dtype=dtype)
    value[..., 1] = HYDROL_INIT_RESTART_EXPVAL
    value[0, 0, 0, 2] = HYDROL_INIT_RESTART_EXPVAL  # partial layer is retained
    direction = jnp.arange(value.size, dtype=dtype).reshape(value.shape) / 10
    call = lambda x: hydrol_init_us_state(us=x, run_def_values={"US_INIT": "0.4"})
    ordinary = call(value)
    primal, tangent = jax.jvp(call, (jnp.asarray(value),), (direction,))
    expected = direction.at[..., 1].set(0)
    np.testing.assert_array_equal(primal.us, ordinary.us)
    np.testing.assert_array_equal(primal.humrelv, ordinary.humrelv)
    np.testing.assert_array_equal(tangent.us, expected)
    np.testing.assert_array_equal(tangent.humrelv, expected.sum(axis=3))
    _, pullback = jax.vjp(call, jnp.asarray(value))
    cotangent, = pullback(type(primal)(jnp.ones_like(primal.us), jnp.ones_like(primal.humrelv)))
    np.testing.assert_array_equal(cotangent, jnp.full_like(direction, 2).at[..., 1].set(0))


def test_us_restart_reads_config_only_for_a_whole_missing_layer():
    value = np.full((1, 2, 1, 2), 0.25)
    value[0, 0, 0, 0] = HYDROL_INIT_RESTART_EXPVAL
    # A partially missing layer must not trigger validation of the unused value.
    jax.jvp(lambda x: hydrol_init_us_state(us=x, run_def_values={"US_INIT": "bad"}).us,
            (jnp.asarray(value),), (jnp.ones_like(value),))
    value[..., 1] = HYDROL_INIT_RESTART_EXPVAL
    with pytest.raises((TypeError, ValueError)):
        jax.jvp(lambda x: hydrol_init_us_state(us=x, run_def_values={"US_INIT": "bad"}).us,
                (jnp.asarray(value),), (jnp.ones_like(value),))


def test_us_restart_all_missing_defaults_and_invalid_shape():
    value = jnp.full((1, 2, 1, 2), HYDROL_INIT_RESTART_EXPVAL)
    primal, tangent = jax.jvp(lambda x: hydrol_init_us_state(us=x),
                              (value,), (jnp.ones_like(value),))
    np.testing.assert_array_equal(primal.us, jnp.zeros_like(value))
    np.testing.assert_array_equal(tangent.us, jnp.zeros_like(value))
    with pytest.raises(ValueError):
        hydrol_init_us_state(us=jnp.ones((1, 2, 1, 0)))
    with pytest.raises(ValueError):
        hydrol_init_us_state(us=jnp.ones((1, 2, 1)))
