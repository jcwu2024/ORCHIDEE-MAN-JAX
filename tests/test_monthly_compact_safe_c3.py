import jax
import jax.numpy as jnp
import numpy as np
import test_monthly_compact_exchange as exchange_cases

from research.monthly_coarse_graining.compact_exchange import ExchangeInputs
from research.monthly_coarse_graining.compact_exchange import exchange as original
from research.monthly_coarse_graining.compact_safe_c3 import exchange

sample = exchange_cases.sample
template = exchange_cases.template


def numeric(result):
    # The activity flag is a discrete source branch. All other outputs,
    # including each layer's CI, participate in the floating-point VJP.
    return jnp.concatenate([jnp.ravel(value) for value in result[:-1]])


def test_safe_exchange_inactive_and_batch_gradient(template):
    x = sample()
    rows = (
        x,
        x._replace(swdown=0.0),
        x._replace(humrel=0.0),
        x._replace(swdown=0.0, humrel=0.0),
        x._replace(swdown=0.0, vcmax=0.0),
        x._replace(temp_sol=285.0, qair=0.03),
        x._replace(u=0.0, v=0.0),
        x._replace(lai=0.0, veget=0.0, qsintveg=0.0, qsintmax=0.0),
    )
    with jax.enable_x64():
        matrix = jnp.asarray(rows)

        def f(t, row):
            return numeric(exchange(t, ExchangeInputs(*row)))

        forward = jax.jit(exchange)
        baseline = jax.jit(original)
        local_jac = jax.jit(jax.jacrev(f, argnums=1))
        scalar_gradients = []
        for row in rows:
            actual = forward(template, row)
            expected = baseline(template, row)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)
            jacobian = np.asarray(local_jac(template, jnp.asarray(row)))
            assert np.isfinite(jacobian).all()
            scalar_gradients.append(jacobian.sum(axis=0))

        # This really differentiates the vmapped function, so the nonselected
        # active expression is evaluated for the dormant lanes. Its cotangent
        # must be zero and its intermediates finite.
        def batch(t, values):
            return jax.vmap(f, in_axes=(None, 0))(t, values).sum()

        batch_grad = jax.jit(jax.grad(batch, argnums=1))(template, matrix)
        np.testing.assert_allclose(batch_grad, np.array(scalar_gradients), atol=2e-10, rtol=1e-10)
        assert np.isfinite(batch_grad).all()
        batched = jax.jit(jax.vmap(exchange, in_axes=(None, 0)))(
            template, jax.tree.map(jnp.asarray, ExchangeInputs(*matrix.T))
        )
        ref = jax.jit(jax.vmap(original, in_axes=(None, 0)))(
            template, jax.tree.map(jnp.asarray, ExchangeInputs(*matrix.T))
        )
        jax.tree.map(np.testing.assert_array_equal, batched, ref)


def test_inactive_template_and_ca_gradients(template):
    x = sample()._replace(humrel=0.0, swdown=0.0)
    with jax.enable_x64():

        def output(t, row):
            y = exchange(t, row)
            return y.rstruct + y.cimean + y.leaf_ci.sum()

        dt, dx = jax.jit(jax.grad(output, argnums=(0, 1), allow_int=True))(template, x)
        for value in jax.tree.leaves(dt):
            v = np.asarray(value)
            if v.dtype.kind == "f":
                assert np.isfinite(v).all()
        assert dt.parameters["rstruct_const"] == 1
        assert dx.ca == 21
        assert dx.vcmax == 0 and dx.humrel == 0
