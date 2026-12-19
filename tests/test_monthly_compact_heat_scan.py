"""Parity of the scanned warm heat recurrence with the two-column source."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.parameters.vertical_soil import vertical_soil_init
from research.monthly_coarse_graining import compact_heat as original
from research.monthly_coarse_graining import compact_heat_scan as scanned


def inputs():
    grid = vertical_soil_init()
    dz1 = 1.0 / np.diff(grid.znt)
    dz5 = (grid.zlt[:-1] - grid.znt[:-1]) * dz1
    static = original.CompactHeatStatic(
        jnp.array([2]), jnp.linspace(1200.0, 12.0, 32)[None, :], jnp.array([[0., 1.]]),
        jnp.asarray(grid.dlt), jnp.asarray(dz1), jnp.asarray(grid.zlt), jnp.asarray(grid.znt), jnp.asarray(dz5), 1800.,
    )
    ptn = jnp.broadcast_to(296.0 + 1.5 * jnp.exp(-static.znt[None, :, None]), (1, 32, 2))
    cgrnd = ptn[:, 1:, :] * .5
    dgrnd = jnp.full_like(cgrnd, .5)
    state = original.CompactHeatState(
        ptn, cgrnd, dgrnd, jnp.full((1, 3), 148.), jnp.full((1, 3), .5), jnp.full((1,), .5),
        jnp.full_like(ptn, 1.8e6), jnp.array([296.]), jnp.array([65000.]), jnp.array([-20.]),
        jnp.full_like(ptn, .38), jnp.full((1, 2), 65000.), jnp.full((1, 2), -20.), ptn[:, :11, 1],
    )
    mc = .22 + .05 * jnp.exp(-static.znt[None, :11] / .3)
    tmc = mc * static.dlt[:11][None, :] * 1000.
    pft_mc = mc[..., None] * static.veget_max[:, None, :]
    pft_tmc = jnp.broadcast_to(tmc[..., None], pft_mc.shape)
    moisture = original.CompactHeatMoisture(mc / .45, mc, mc, tmc, pft_mc, pft_mc, pft_tmc)
    snow = dict(snowrho=jnp.full((1, 3), 50.), snowtemp=jnp.full((1, 3), 273.15), snowdz=jnp.zeros((1, 3)))
    return state, moisture, jnp.array([298.]), jnp.array([1000.]), static, snow


def allclose(reference, actual):
    for want, got in zip(jax.tree.leaves(reference), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(want, got, rtol=2e-11, atol=2e-8)


def test_scanned_heat_equivalence_and_proposal():
    state, moisture, ts, pb, static, snow = inputs()
    factors = scanned.prepare_factors(static)
    one = checkify.checkify(original.compact_heat_step)
    two = checkify.checkify(scanned.compact_heat_step)
    for _ in range(2):
        e, want = one(state, moisture, ts, pb, static, **snow)
        e.throw()
        e, got = two(state, moisture, ts, pb, static, **snow, factors=factors)
        e.throw()
        allclose(want, got)
        state = got.next_state
    # Same live state, no prepared factors and a precise source property
    # proposal. Preserve the original candidate-property interface.
    e, want = one(state, moisture, ts, pb, static, **snow)
    e.throw()
    p = original.HeatMaterialProposal(want.pcapa[..., 1], want.pkappa[..., 1])
    e, got = two(state, moisture, ts, pb, static, **snow, material_proposal=p)
    e.throw()
    allclose(want, got)


def test_shadow_is_inactive_and_wet_memory_is_retained():
    state, moisture, ts, pb, static, snow = inputs()
    state = state._replace(
        cgrnd=state.cgrnd.at[..., 0].add(.07),
        shum_ngrnd_permalong=state.shum_ngrnd_permalong.at[..., 0].add(.02),
    )
    e, want = checkify.checkify(original.compact_heat_step)(state, moisture, ts, pb, static, **snow)
    e.throw()
    e, got = checkify.checkify(scanned.compact_heat_step)(state, moisture, ts, pb, static, **snow)
    e.throw()
    allclose(want.ptn_pftmean, got.ptn_pftmean)
    allclose(want.next_state.soilcap, got.next_state.soilcap)
    allclose(want.next_state.soilflx, got.next_state.soilflx)
    allclose(want.next_state.shum_ngrnd_permalong, got.next_state.shum_ngrnd_permalong)
    assert not np.array_equal(want.next_state.ptn[..., 0], want.next_state.ptn[..., 1])
    np.testing.assert_array_equal(got.next_state.ptn[..., 0], got.next_state.ptn[..., 1])


def test_scanned_heat_jvp_and_guard():
    state, moisture, ts, pb, static, snow = inputs()

    def evaluate(fn):
        def run(q, state, moisture, ts, pb, static, snow):
            live = moisture._replace(mc_layh=moisture.mc_layh + .01 * q[1], mcl_layh=moisture.mcl_layh + .01 * q[1])
            result = fn(state, live, ts + q[0], pb, static, **snow)
            return result.next_state

        def direction(q, state, moisture, ts, pb, static, snow):
            return jax.jvp(lambda z: run(z, state, moisture, ts, pb, static, snow), (q,), (jnp.ones(2),))

        error, result = jax.jit(checkify.checkify(direction))(jnp.zeros(2), state, moisture, ts, pb, static, snow)
        error.throw()
        return result

    allclose(evaluate(original.compact_heat_step), evaluate(scanned.compact_heat_step))
    invalid = {**snow, "snowdz": snow["snowdz"].at[0, 0].set(.01)}
    error, _ = checkify.checkify(scanned.compact_heat_step)(state, moisture, ts, pb, static, **invalid)
    assert "zero snow depth" in error.get()
