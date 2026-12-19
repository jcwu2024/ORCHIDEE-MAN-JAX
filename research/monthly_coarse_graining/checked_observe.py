"""Reuse the monthly observer, carrying scan errors through parameter derivatives.

No training data are needed. Strict rooted dynamics are the default. The
audited signed daily carbon domain is an explicit opt-in for development.
"""

from . import hybrid_observe
from .checked_fit import preserve_checks
from .delivery_capture import verify


class Observer(hybrid_observe.Observer):
    def __init__(self, module, values, years):
        import jax
        import jax.numpy as jnp

        super().__init__(module, values, years)
        observe = preserve_checks(self._observe)

        def matrix(q, *inputs):
            def direction(v):
                return jax.jvp(lambda z: observe(z, *inputs), (q,), (v,))

            return jax.vmap(direction, out_axes=(None, -1))(jnp.eye(4, dtype=q.dtype))

        def objective(q, index, target, sigma, *inputs):
            residual = (observe(q, *inputs).reshape(-1)[index] - target) / sigma
            return 0.5 * jnp.vdot(residual, residual)

        self._observe = observe
        self._matrix = matrix
        self._loss = jax.value_and_grad(objective)


def from_rooted(prepared, *, signed=False):
    """Reuse only rooted inputs and encoded climate, never evaluations or derivatives."""
    from . import rooted_model, signed_rooted

    verify(isinstance(prepared.values[1], rooted_model.State), "requires the rooted daily state")
    return Observer(signed_rooted if signed else rooted_model, prepared.values, prepared.years)


def load(bundle, ident, physics, years=None, *, signed=False):
    prepared, record = hybrid_observe.load(bundle, ident, physics, years)
    verify(record["bundle"]["backend"] == "rooted", "requires a rooted numeric bundle")
    return from_rooted(prepared, signed=signed), dict(record, signed_daily_carbon=bool(signed), guarded=True)
