from functools import partial

import numpy as np
import pytest

from research.monthly_coarse_graining import check_order, checked_fit


@pytest.mark.parametrize("remat", [True, False])
def test_check_survives_reverse_ad_even_if_last_state_is_feasible(remat):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    fn = checked_fit.preserve_checks(partial(check_order.toy, remat=remat))
    grad = jax.jit(checkify.checkify(jax.value_and_grad(fn, has_aux=True)))
    err, _ = grad(jnp.array(1.0), jnp.array([1.0, -3.0, 6.0]))
    with pytest.raises(checkify.JaxRuntimeError, match="negative intermediate"):
        err.throw()
    ok, ((value, minimum), derivative) = grad(jnp.array(1.0), jnp.array([3.0, -1.0, 6.0]))
    ok.throw()
    np.testing.assert_array_equal([value, minimum, derivative], [8, 2, 8])


def test_preserves_nested_scan_error_and_valid_value_and_gradient():
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    def fn(weight, x):
        def month(carry, days):
            y, z = check_order.toy(weight, days, remat=True)
            return carry + y, z

        return jax.lax.scan(jax.checkpoint(month), jnp.zeros_like(weight), x)

    grad = jax.jit(checkify.checkify(jax.value_and_grad(checked_fit.preserve_checks(fn), has_aux=True)))
    w = jnp.array(2.0)
    x = jnp.array([[3.0, -1.0, 6.0], [0.0, 1.0, 1.0]])
    err, received = grad(w, x)
    err.throw()
    np.testing.assert_array_equal(received[0][1], [4.0, 0.0])
    assert float(received[0][0]) == 20 and float(received[1]) == 10
    err, _ = grad(w, x.at[1, 1].set(-1.0))
    assert "negative intermediate" in err.get()
