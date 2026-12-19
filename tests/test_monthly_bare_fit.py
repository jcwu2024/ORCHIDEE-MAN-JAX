"""No same-step teacher injection into the dry-column experiment."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bare_fit as model
from research.monthly_coarse_graining import dry_fit, dry_model


def test_shift_boundaries_and_mask_gradient():
    with jax.enable_x64():
        values = jnp.zeros((366, 48))
        valid = jnp.zeros_like(values, dtype=bool)
        # The first entry comes from the checkpoint, not a forecast.
        for day, step in ((0, 0), (0, 10), (1, 0), (365, 0)):
            values = values.at[day, step].set(0.025)
            valid = valid.at[day, step].set(True)
        target = model.Observed(values, valid)

        def fn(z):
            return model.limit_term(z, target)

        (loss, mae), g = jax.value_and_grad(fn, has_aux=True)(jnp.zeros_like(values))
        np.testing.assert_allclose((loss, mae), (0.125, 0.025))
        np.testing.assert_array_equal(np.flatnonzero(g), [9, 47, 365 * 48 - 1])
        np.testing.assert_allclose(np.array(g)[g != 0], -0.5 / model.BETA_SCALE / 3.0)
        assert g[-1, -1] == 0


def test_empty_mask_and_bad_clock_shape():
    values = jnp.ones((1, 48))
    valid = jnp.zeros_like(values, dtype=bool)
    loss, mae = model.limit_term(values, model.Observed(values, valid))
    assert float(loss) == float(mae) == 0.0
    for bad, mask in ((values[:, :47], valid), (values, values), (values, valid[:, :47])):
        with pytest.raises(ValueError):
            model.limit_term(bad, model.Observed(values, mask))


def test_only_loss_changes_and_control_matches_dry(monkeypatch):
    with jax.enable_x64():

        def trace(site, state, params, days, p, norm, *, restrict):
            assert restrict
            z = jnp.zeros(2)
            d = NS(
                obs=jnp.ones((2, 6)) * p,
                min_step_mm=z - 1,
                negative_steps=z,
                water_residual=z,
                carbon=NS(balance=z),
                transpir=z,
                wet=z,
                bare=z,
                ground=z,
                canopy_balance=z,
                soil_mm=z,
                runoff=z,
                drainage=z,
                dry_steps=z,
                blocked_steps=z,
                step_balance=z,
            )
            return d, NS(limit=jnp.full((2, 48), p), prediction=p), p

        monkeypatch.setattr(dry_model, "loss_trace", trace)
        monkeypatch.setattr(model.joint, "carbon_terms", lambda x, t: jnp.mean(x, axis=0))
        monkeypatch.setattr(model.fit, "loss_terms", lambda x, *_: jnp.array([x**2]))
        monkeypatch.setattr(model.flux_fit, "losses", lambda y, f, w: jnp.array([f * 0.5]))
        monkeypatch.setattr(model.ledger_fit, "column_terms", lambda d, c: jnp.ones(4))
        target = NS(obs=jnp.ones((2, 6)), end=None, moisture=None, roots=None)
        a = (None, None, None, None, None, target, None, None)
        kw = dict(weight=1.0, emphasis=0.75)
        labels = model.Observed(jnp.zeros((2, 48)), jnp.ones((2, 48), dtype=bool))

        def old(p):
            return dry_fit.objective(p, *a, restrict=True, **kw)[0]

        def new(p, flag):
            return model.objective(p, *a, labels, supervise=flag, **kw)[0]

        p = 0.025
        np.testing.assert_array_equal(jax.value_and_grad(old)(p), jax.value_and_grad(new)(p, False))
        loss, g = jax.value_and_grad(new)(p, True)
        np.testing.assert_allclose([loss - old(p), g - jax.grad(old)(p)], [0.125, 10.0])
