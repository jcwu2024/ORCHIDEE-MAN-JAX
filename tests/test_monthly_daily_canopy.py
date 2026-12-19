from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import test_monthly_compact_exchange as exchange_cases

from research.monthly_coarse_graining.compact_driver import Atmosphere
from research.monthly_coarse_graining.compact_safe_c3 import exchange
from research.monthly_coarse_graining.daily_canopy import evaluate

sample = exchange_cases.sample
template = exchange_cases.template


class HeatInputs(NamedTuple):
    veget_max: object


class SiteInputs(NamedTuple):
    exchange: object
    heat: HeatInputs
    salt: object
    arjv: object


class PlantInputs(NamedTuple):
    lai: object
    veget: object
    vcmax: object
    temp_growth: object


def inputs(template):
    x = sample()
    site = SiteInputs(template, HeatInputs(jnp.array([[0.0, x.veget_max]])), x.control_salinity, x.arjv)
    plant = PlantInputs(x.lai, x.veget, x.vcmax, x.temp_growth)

    def v(value):
        return jnp.full(48, value)

    sw = jnp.r_[v(x.swdown)[:16], jnp.zeros(16), v(x.swdown)[:8], jnp.zeros(8)]
    h = jnp.r_[v(x.humrel)[:32], jnp.zeros(16)]
    air = Atmosphere(v(2), v(10), v(x.u), v(x.v), v(x.qair), v(x.t2m), v(x.pb), v(0), v(380), sw, v(x.ca))
    return x, site, plant, air, h, v(x.qsurf)


def test_daily_vector_matches_source_with_dry_dark_and_independent_wet_state(template):
    with jax.enable_x64():
        x, site, plant, air, h, q = inputs(template)
        call = jax.jit(evaluate)
        y = call(site, plant, air, x.control_inudate, h, q)

        def native(sw, supply, humidity, storage):
            return exchange(
                template,
                x._replace(
                    swdown=sw,
                    humrel=supply,
                    qsurf=humidity,
                    qsintveg=storage,
                    q_cdrag=x.q_cdrag * (1 + storage),
                    evap_bare_lim=storage,
                ),
            )

        reference = jax.jit(jax.vmap(native))(air.swdown, h, q, jnp.linspace(0, 0.2, 48))
        np.testing.assert_allclose(y.gpp, reference.gpp, atol=1e-13, rtol=1e-12)
        np.testing.assert_allclose(y.gsmean, reference.gsmean, atol=1e-13, rtol=1e-12)
        np.testing.assert_array_equal(y.assimilate, reference.assimilate)
        np.testing.assert_array_equal(y.gpp[16:], 0)
        np.testing.assert_array_equal(y.gsmean[16:], 0)
        assert y.assimilate[:16].all() and not y.assimilate[16:].any()


def test_daily_parameter_and_state_reverse_matches_directional_forward(template):
    with jax.enable_x64():
        x, site, plant, air, h, q = inputs(template)

        def loss(parameters, water, humidity):
            vc, arjv, salt, tide, lai, veget, growth = parameters
            current_site = site._replace(arjv=arjv, salt=salt)
            current_plant = plant._replace(vcmax=vc, lai=lai, veget=veget, temp_growth=growth)
            y = evaluate(current_site, current_plant, air, tide, water, humidity)
            return y.gpp.sum() + y.gsmean.sum()

        p = jnp.array([plant.vcmax, site.arjv, site.salt, x.control_inudate, plant.lai, plant.veget, plant.temp_growth])
        value, gradients = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(p, h, q)
        assert np.isfinite(value)
        assert all(np.isfinite(v).all() for v in gradients)
        np.testing.assert_array_equal(gradients[1][16:], 0)
        np.testing.assert_array_equal(gradients[2][16:], 0)
        direction = (jnp.linspace(0.05, 0.1, len(p)), jnp.full_like(h, 0.001), jnp.full_like(q, 0.0001))
        _, tangent = jax.jvp(loss, (p, h, q), direction)
        reverse = sum(jnp.vdot(a, b) for a, b in zip(gradients, direction, strict=True))
        np.testing.assert_allclose(tangent, reverse, rtol=1e-10, atol=1e-11)

        # Actually differentiate a vmapped daily function on a mixed batch.
        def batch(water, humidity):
            return jax.vmap(lambda a, b: loss(p, a, b))(water, humidity).sum()

        dwater, dhumidity = jax.jit(jax.grad(batch, argnums=(0, 1)))(
            jnp.stack((h, jnp.zeros_like(h))),
            jnp.stack((q, q)),
        )
        assert np.isfinite(dwater).all() and np.isfinite(dhumidity).all()
        np.testing.assert_allclose(dwater[0], gradients[1], rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(dhumidity[0], gradients[2], rtol=1e-10, atol=1e-11)
        np.testing.assert_array_equal(dwater[1], 0)
        np.testing.assert_array_equal(dhumidity[1], 0)
