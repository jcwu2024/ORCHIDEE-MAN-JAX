"""Properties of the learned daily discharge and signed soil integration."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import flux_boundary, ledger_fit
from research.monthly_coarse_graining import ledger_decoder as dec
from research.monthly_coarse_graining import ledger_model as model


def test_allocation_conserves_without_creating_water_and_has_bounded_slope():
    with jax.enable_x64():
        amounts = jnp.linspace(-100.0, 960.0, 1283)
        scores = jnp.linspace(-1.4, 3.2, dec.KNOTS + 1)
        z, r, d = jax.vmap(lambda a: dec.partition(a, 820.0, scores))(amounts)
        np.testing.assert_allclose(z + r + d, amounts, atol=1e-12)
        assert np.all(r >= 0) and np.all(d >= 0)
        np.testing.assert_array_equal(z[amounts < 0], amounts[amounts < 0])
        assert np.all((z[amounts >= 0] >= 0) & (z[amounts >= 0] <= 820))
        for series in (z, r + d):
            slopes = np.diff(series) / np.diff(amounts)
            assert slopes.min() >= -1.0e-11 and slopes.max() <= 1.0 + 1.0e-11
        with pytest.raises(ValueError, match="release scores"):
            dec.partition(1.0, 820, scores[:-1])


def test_partition_continuous_sensitivities_away_from_knots():
    with jax.enable_x64():
        x = jnp.linspace(-0.7, 0.8, dec.KNOTS + 2).at[0].set(350.8)
        v = jnp.cos(jnp.arange(len(x)))

        def f(a):
            z, r, d = dec.partition(a[0], 820.0, a[1:])
            return z - r + 3.0 * d

        tangent = jax.jvp(f, (x,), (v,))[1]
        np.testing.assert_allclose(tangent, jax.grad(f)(x) @ v, atol=1e-13)
        np.testing.assert_allclose(tangent, (f(x + 1e-5 * v) - f(x - 1e-5 * v)) / 2e-5, atol=2e-8)


def test_zero_feedback_extension_and_calibration_validation():
    with jax.enable_x64():
        z = np.linspace(1.0, 800.0, 200)
        q = 0.05 * np.maximum(z - 300, 0)
        water = ledger_fit.Target(z - q, 0.1 * q, 0.9 * q)
        info = ledger_fit.initialize_release([(water, 820)])
        logits = np.asarray(info["logits"])
        assert info["days"] == len(z) and np.isfinite(logits).all()
        assert float(jax.nn.sigmoid(logits[-1])) == pytest.approx(0.1)
        base = flux_boundary.extend(net.initialize(width=6, memory=8))
        p = dec.extend(base, 17, logits)
        for water0 in (0.0, 350.0, 820.0):
            actual = dec.condition(p, water0, 820)
            jax.tree.map(np.testing.assert_array_equal, base, {k: actual[k] for k in base})
        with pytest.raises(ValueError, match="training water data"):
            ledger_fit.initialize_release([(water._replace(runoff=-q), 820)])
        with pytest.raises(ValueError, match="missing training release"):
            ledger_fit.initialize_release([])
        with pytest.raises(ValueError, match="column training arm"):
            ledger_fit.read(None, "abc", "unseen")


def test_column_update_keeps_deficit_for_loss_and_rejects_it_in_forecast(monkeypatch):
    with jax.enable_x64():
        site = NS(water=NS(dz=np.r_[0.0, np.full(10, 200.0)]))
        np.testing.assert_allclose(dec.storage(site, jnp.ones(11) * 0.18), 360.0)
        old = NS(limit=jnp.array(1.0), store=0.0, plant=NS(veget=0.5), humrel=jnp.array(1.0), qsurf=jnp.array(0.01))
        state = model.State(old, jnp.array(1.0), jnp.array(0.0))
        h = jnp.ones(48)
        y = NS(prediction=NS(end=net.Fields(h, h * 0.01, None, None, None)), limit=h)
        f = NS(bare=jnp.zeros(48), transpir=h * 0.0625)
        d = model.flux.Record(**{n: jnp.array(48 if n == "clock" else 0.0) for n in model.flux.Record._fields})
        new = NS(store=0.0, memory=jnp.zeros(6))
        monkeypatch.setattr(model.flux, "advance", lambda *a, **kw: (new, (d, y, f)))
        monkeypatch.setattr(dec, "condition", lambda p, *a: p)
        p = dict(release=(jnp.zeros((10, dec.KNOTS + 1)), jnp.zeros(dec.KNOTS + 1)))

        def run(training):
            end, rec = model._advance(site, state, None, None, p, None, training=training)
            return end.soil_mm, rec

        err, (end, rec) = checkify.checkify(lambda: run(True))()
        err.throw()
        assert float(end) == float(rec.soil_mm) == -2.0
        assert float(rec.water_residual) == 0.0
        target = ledger_fit.Target(jnp.zeros(()), 0.0, 0.0)
        assert float(ledger_fit.column_terms(rec, target)[-1]) > 0.0
        err, _ = checkify.checkify(lambda: run(False))()
        with pytest.raises(checkify.JaxRuntimeError, match="soil water deficit"):
            err.throw()
