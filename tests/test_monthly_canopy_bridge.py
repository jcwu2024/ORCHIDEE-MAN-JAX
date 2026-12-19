from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import test_monthly_compact_exchange as exchange_cases

from jax_orchidee.sechiba import enerbil as en
from research.monthly_coarse_graining import canopy_bridge, daily_canopy
from research.monthly_coarse_graining.compact_driver import Atmosphere
from research.monthly_coarse_graining.compact_safe_c3 import exchange

sample = exchange_cases.sample
template = exchange_cases.template


class Heat(NamedTuple):
    veget_max: object


class Water(NamedTuple):
    interception_capacity: object
    throughfall: object


class Site(NamedTuple):
    exchange: object
    heat: object
    water: object
    salt: object
    arjv: object


class Plant(NamedTuple):
    lai: object
    veget: object
    vcmax: object
    temp_growth: object


def inputs(template):
    original = sample()
    site = Site(template, Heat(jnp.array([[0.0, 1.0]])), Water(0.1, 0.3), original.control_salinity, original.arjv)
    plant = Plant(original.lai, original.veget, original.vcmax, original.temp_growth)

    def vector(x):
        return jnp.full(48, x)

    sw = jnp.r_[vector(500.0)[:16], jnp.zeros(16), vector(500.0)[:16]]
    h = jnp.r_[vector(0.7)[:32], jnp.zeros(16)]
    qair = vector(0.012).at[8:12].set(0.03)
    air = Atmosphere(vector(2.0), vector(10.0), vector(original.u), vector(original.v), qair,
                     vector(original.t2m), vector(original.pb), vector(0.1), vector(380.0), sw, vector(original.ca))
    q = vector(original.qsurf)
    ts = vector(original.temp_sol)
    store = jnp.linspace(0.0, 0.12, 48)
    prior = vector(original.rstruct)
    drag = vector(original.q_cdrag)
    supply = vector(0.2).at[32:].set(0.0)
    energy = vector(0.1).at[8:12].set(-0.02).at[20:].set(0.)
    return original, site, plant, air, h, q, ts, store, prior, drag, supply, energy


def test_bridge_c3_resistance_and_transpiration_source(template):
    with jax.enable_x64():
        x, site, plant, air, h, q, ts, store, prior, drag, limit, energy = inputs(template)
        y = jax.jit(canopy_bridge.evaluate)(site, plant, air, x.control_inudate, h, q)
        plain = daily_canopy.evaluate(site, plant, air, x.control_inudate, h, q)
        for name in plain._fields:
            np.testing.assert_allclose(getattr(y, name), getattr(plain, name), atol=1e-13, rtol=1e-12)
        speed = jnp.maximum(template.min_wind, jnp.sqrt(air.u ** 2 + air.v ** 2))
        boundary = jax.jit(canopy_bridge.boundary_from_state)(site, plant, air, h, ts, store, prior, speed * drag, limit, energy)
        result = jax.jit(canopy_bridge.transpiration)(site, plant, air, h, y, boundary)

        def at(sw, supply, humidity, qa, temp, water, rstruct, cd, bare_limit):
            return exchange(template, x._replace(
                swdown=sw, humrel=supply, qsurf=humidity, qair=qa, temp_sol=temp, qsintveg=water,
                qsintmax=site.water.interception_capacity * plant.veget * plant.lai, rstruct=rstruct,
                q_cdrag=cd, evap_bare_lim=bare_limit,
                rau=en.sechiba_air_density_from_pb_temp_air(jnp.atleast_1d(x.pb), jnp.atleast_1d(x.t2m))[0],
            ))

        source = jax.jit(jax.vmap(at))(air.swdown, h, q, air.qair, ts, store, prior, drag, limit)
        for name in ("gpp", "gsmean", "rveget", "rstruct", "assimilate"):
            np.testing.assert_allclose(getattr(y, name), getattr(source, name), atol=1e-12, rtol=1e-11)
        np.testing.assert_allclose(y.resistance, source.rveget + source.rstruct, atol=1e-12, rtol=1e-11)
        for name in ("vbeta1", "vbeta2", "vbeta3", "vbeta3pot", "vbeta4", "vbeta", "cresist"):
            np.testing.assert_allclose(getattr(result, name), getattr(source, name), atol=1e-12, rtol=1e-11)
        np.testing.assert_allclose(boundary.vbeta23, source.vbeta23, atol=1e-12)
        xxtemp = (1 - source.vbeta1) * energy
        np.testing.assert_allclose(result.transpir, xxtemp * source.vbeta3, atol=1e-12)
        np.testing.assert_array_equal(result.transpir[8:12], 0.0)  # warm dew suppression
        np.testing.assert_array_equal(result.transpir[16:], 0.0)
        np.testing.assert_array_equal(y.rveget[~y.assimilate], 1.0e20)


def test_canopy_bridge_finite_jvp_vjp_at_closed_gates(template):
    with jax.enable_x64():
        x, site, plant, air, h, q, ts, store, prior, drag, limit, energy = inputs(template)
        speed = jnp.maximum(template.min_wind, jnp.sqrt(air.u ** 2 + air.v ** 2))

        def loss(water, humidity, storage, exchange_amount):
            y = canopy_bridge.evaluate(site, plant, air, x.control_inudate, water, humidity)
            boundary = canopy_bridge.boundary_from_state(site, plant, air, water, ts, storage, prior,
                                                          speed * drag, limit, exchange_amount)
            z = canopy_bridge.transpiration(site, plant, air, water, y, boundary)
            return jnp.sum(y.gpp + y.gsmean + jnp.where(y.assimilate, y.resistance * 1e-3, 0.0) + z.transpir)

        value = (h, q, store, energy)
        directions = tuple(jnp.full_like(v, 0.001) for v in value)
        fn = jax.jit(loss)
        _, tangent = jax.jvp(fn, value, directions)
        gradients = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*value)
        assert np.isfinite(tangent) and all(np.isfinite(v).all() for v in gradients)
        np.testing.assert_allclose(tangent, sum(jnp.vdot(a, b) for a, b in zip(gradients, directions, strict=True)),
                                   rtol=1e-10, atol=1e-10)
        for grad in gradients:
            np.testing.assert_array_equal(grad[16:], 0.0)

        z = jnp.zeros(48)
        dry = (z, z, z, z)
        _, dry_tangent = jax.jvp(fn, dry, directions)
        dry_grad = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*dry)
        assert np.isfinite(dry_tangent) and all(np.isfinite(v).all() for v in dry_grad)
        np.testing.assert_array_equal(dry_tangent, 0.0)
        for g in dry_grad:
            np.testing.assert_array_equal(g, 0.0)


def test_conditional_store_and_zero_exchange_betas(template):
    with jax.enable_x64():
        _, site, plant, air, *_ = inputs(template)
        wet = jnp.full(48, 0.02)
        final, entered = jax.jit(canopy_bridge.recover_store)(site, plant, air, 0.01, wet)
        expected = []
        store = 0.01
        for _ in range(48):
            expected.append(store)
            store = min(store - 0.02 + plant.veget * (1 - site.water.throughfall) * 0.1,
                        site.water.interception_capacity * plant.veget * plant.lai)
        np.testing.assert_allclose(entered, expected, atol=1e-14)
        np.testing.assert_allclose(final, store, atol=1e-14)
        beta = canopy_bridge.recover_effective_betas(jnp.array([0., -0.2, 0.1]), jnp.array([0., -0.1, 0.04]),
                                                      jnp.array([0., -0.02, 0.03]), jnp.array([0., 0., 0.01]))
        np.testing.assert_array_equal(beta.identifiable, [False, True, True])
        np.testing.assert_allclose(beta.wet, [0., 0.5, 0.4])


def test_exact_full_store_fraction_retains_quotient_derivative(template):
    with jax.enable_x64():
        _, site, plant, air, h, _, ts, _, prior, drag, limit, energy = inputs(template)
        plant = plant._replace(lai=3.054498912105067, veget=1.0)
        capacity = jnp.asarray(site.water.interception_capacity * plant.veget * plant.lai)
        store = jnp.full(48, capacity)
        drag = jnp.maximum(template.min_wind, jnp.sqrt(air.u ** 2 + air.v ** 2)) * drag

        def fraction(s):
            return canopy_bridge.boundary_from_state(site, plant, air, h, ts, s, prior, drag, limit, energy).zqsvegrap

        value, derivative = jax.jvp(jax.jit(fraction), (store,), (jnp.ones_like(store),))
        reverse = jax.jit(jax.grad(lambda s: fraction(s).sum()))(store)
        np.testing.assert_array_equal(value, 1.0)
        np.testing.assert_allclose(derivative, 1.0 / capacity, rtol=1e-14)
        np.testing.assert_allclose(reverse, derivative, rtol=1e-14)
