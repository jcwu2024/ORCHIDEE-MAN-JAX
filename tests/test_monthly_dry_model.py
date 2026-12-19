"""Water support and timing of the warm-column dry experiment."""

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_monthly_ledger_run import water_fields

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import dry_assess, dry_model
from research.monthly_coarse_graining import flux_boundary as flux
from research.monthly_coarse_graining import ledger_decoder as dec


def test_mandatory_overflow_and_nonnegative_limited_discharge():
    with jax.enable_x64():
        a = jnp.array([-1.25, 0.0, 1.0, 114.0, 350.0, 819.0, 820.0, 821.0, 1000.0])
        k = jnp.linspace(0.0, 820.0, dec.KNOTS)
        probabilities = jax.nn.softmax(jnp.linspace(-1.0, 2.0, dec.KNOTS))
        for weight in (0.0, 1 / 48, 0.5, 1.0):
            runoff, drain = jax.vmap(lambda x: dry_model.settle(x, 820.0, k, probabilities, 0.25, weight))(a)
            assert np.all(runoff >= 0.0) and np.all(drain >= 0.0)
            soil = a - runoff - drain
            assert soil[0] == a[0] and np.all(soil[1:] >= 0.0) and np.all(soil <= 820.0 + 1e-12)
            assert np.all(np.diff(soil) >= -1e-12) and np.all(np.diff(soil) <= np.diff(a) + 1e-12)
            if not weight:
                np.testing.assert_array_equal(runoff, np.maximum(a - 820.0, 0.0))
                np.testing.assert_array_equal(drain, np.zeros_like(a))


def test_learned_timing_splits_daily_curve_at_same_availability():
    with jax.enable_x64():
        dz = jnp.r_[0.0, jnp.full(10, 200.0)]
        site = NS(water=NS(dz=dz))
        base = flux.extend(net.initialize(width=6, memory=8))
        p = dry_model.extend(dec.extend(base, 17, jnp.linspace(-1.0, 1.0, dec.KNOTS + 1)))
        assert np.all(p["release_time"] == 0.0)
        rows = jnp.sin(jnp.arange(48 * 6).reshape(48, 6))

        def series(time):
            apply = dry_model.discharge(site, dict(p, release_time=time), jnp.ones(8), jnp.ones(4), rows)
            return jax.vmap(lambda i: apply(i, 500.0))(jnp.arange(48))

        r, d, z = series(jnp.arange(6.0))
        _, qr, qd = dec.partition(500.0, dec.capacity(site), p["release"][1])
        assert np.std(r) > 0 and np.all(~z)
        np.testing.assert_allclose([r.sum(), d.sum()], [qr, qd], atol=1e-12)
        x = jnp.arange(6.0) * 0.1
        v = jnp.arange(6.0) - 1.0

        def value(time):
            return series(time)[0][3]

        tangent = jax.jvp(value, (x,), (v,))[1]
        np.testing.assert_allclose(tangent, jax.grad(value)(x) @ v, atol=1e-12)
        np.testing.assert_allclose(tangent, (value(x + 1e-5 * v) - value(x - 1e-5 * v)) / 2e-5, rtol=1e-7)


def test_end_stress_is_current_and_next_inlet_is_shifted_across_days():
    with jax.enable_x64():
        a = jnp.ones(48)
        b = jnp.ones((48, 11))
        f = net.Fields(0.2 * a, 0.011 * a, 0.3 * a, 293.0 * b, 0.4 * b)
        y = flux.Boundary(net.DecoderOutput(f, a, a, b, b), 295.0 * a, 0.03 * a)
        closed = (jnp.arange(48) % 2) == 1
        z = dry_model.restrict_ends(y, closed)
        e = z.prediction.end
        for v in (e.humrel, e.growth, e.shumdiag, z.limit):
            assert np.all(v[closed] == 0) and np.all(v[~closed] > 0.0)
        for v, w in ((f.qsurf, e.qsurf), (f.stempdiag, e.stempdiag), (y.temperature, z.temperature)):
            np.testing.assert_array_equal(v, w)
        inp = net.inlet(e, e.humrel[-1], e.qsurf[-1])
        assert inp.humrel[0] == 0.0 and inp.humrel[1] == 0.2 and inp.humrel[2] == 0.0
        np.testing.assert_array_equal(inp.growth, e.growth)
        np.testing.assert_array_equal(inp.shumdiag, e.shumdiag)


def test_strict_audit_rejects_transient_deficits_and_control_gate_changes():
    with jax.enable_x64():
        f, s, t, site, days = water_fields()
        z = f["soil_mm"]
        f.update(
            dry_steps=np.array([0, 0, 3]),
            blocked_steps=np.array([0, 0, 1]),
            negative_steps=np.zeros(3, dtype=int),
            min_step_mm=z - 0.01,
            max_step_mm=z + 0.01,
            step_balance=np.zeros(3),
        )
        r = dry_assess.audit(f, s, t, site, days, True)
        assert r["mineral"]["blocked_steps"] == 1
        with pytest.raises(ValueError, match="control disabled"):
            dry_assess.audit(f, s, t, site, days, False)
        f["min_step_mm"][0] = -1.0
        with pytest.raises(ValueError, match="half-hour soil domain"):
            dry_assess.audit(f, s, t, site, days, True)
