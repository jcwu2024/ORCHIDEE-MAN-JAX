"""Local conservation, gates and differentiation of the 13-component ledger."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining.causal_water import support
from research.monthly_coarse_graining.water_ledger import encode, settle, weights


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def grid():
    return jnp.r_[0.0, 2000.0 * (2.0 ** jnp.arange(10)) / 1023.0]


def entry(mc, dz):
    return support(jnp.broadcast_to(mc, (11,)), jnp.r_[0.0, jnp.full(10, 0.1)], dz, False)[0]


def candidate(alpha=0.0, interfaces=None, drain=0.0, b=0.5):
    if interfaces is None:
        interfaces = jnp.zeros(10)
    return jnp.r_[alpha, interfaces, drain, b]


def test_layered_infiltration_and_stage_labels():
    dz = grid()
    h = weights(dz)
    soil = entry(0.2, dz)
    net = 4.0
    proposal = candidate(alpha=0.6, interfaces=jnp.linspace(-0.02, 0.03, 10), drain=0.07, b=0.5)
    out = settle(dz, soil, net, 0.05, proposal, 0.1, 0.4)
    capacity = np.asarray(h) * (hy.USDA_MCS[1] - np.asarray(soil.mc))
    delta = np.zeros(11)
    delta[0] = min(net, capacity[0])
    wanted = 0.6 * (net - delta[0])
    for i in range(1, 10):
        delta[i] = min(wanted, capacity[i])
        wanted -= delta[i]
    np.testing.assert_allclose(h * (out.after_infilt - soil.mc), delta, atol=1e-13)
    np.testing.assert_allclose(out.runoff, net - delta.sum(), atol=1e-13)
    assert out.after_infilt[-1] == soil.mc[-1]
    np.testing.assert_allclose(out.sink, soil.us * (0.05 / soil.us.sum()), atol=1e-13)
    assert out.feasible
    assert out.balance == pytest.approx(0.0, abs=1e-11)

    labels = encode(dz, soil.mc, net, out.sink, out.after_infilt, out.before_corrections, out.drain_used, 0.05, 0.1)
    np.testing.assert_allclose(labels.proposal, proposal, atol=1e-12)
    assert labels.alpha_mask and labels.b_mask
    assert labels.balance == pytest.approx(0.0, abs=1e-12)
    # A residual on the bottom node cannot be hidden in the ten interfaces.
    bad = encode(
        dz,
        soil.mc,
        net,
        out.sink,
        out.after_infilt,
        out.before_corrections.at[-1].add(0.0001),
        out.drain_used,
        0.05,
        0.1,
    )
    np.testing.assert_array_equal(bad.proposal, labels.proposal)
    assert bad.balance - labels.balance == pytest.approx(h[-1] * 0.0001)


def test_dry_top_extracts_once_and_bare_limit_gates():
    dz = grid()
    wet = entry(0.2, dz)
    outputs = [settle(dz, wet, -0.02, 0.1, candidate(b=b), 0.2, 0.4) for b in (0.0, 0.5, 3.0)]
    assert [o.limit for o in outputs] == pytest.approx([0.0, 0.2, 1.0])
    for out in outputs:
        np.testing.assert_array_equal(out.soil.mc, outputs[0].soil.mc)
        np.testing.assert_array_equal(out.after_infilt, wet.mc)
        assert out.balance == pytest.approx(0.0, abs=1e-11)
    assert outputs[0].before_corrections[0] == pytest.approx(wet.mc[0] - 0.02 / weights(dz)[0])

    # Texture 2 has equal wilting and residual thresholds. The half-beta band is empty.
    dry = entry(hy.USDA_MCR[1], dz)
    for rsoil, expected in ((False, 0.0), (True, 0.2)):
        out = settle(dz, dry, 0.0, 0.0, candidate(), 0.2, 0.4, do_rsoil=rsoil)
        assert out.limit == pytest.approx(expected)
    for evapot, frac in ((0.0, 0.4), (0.2, 0.001)):
        assert settle(dz, wet, 0.0, 0.0, candidate(), evapot, frac).limit == 0.0

    out = settle(dz, dry, 0.0, 0.0, candidate(), 0.0, 0.4)
    labels = encode(dz, dry.mc, 0.0, out.sink, out.after_infilt, out.before_corrections, 0.0, 0.0, 0.0)
    assert not labels.alpha_mask and not labels.b_mask
    np.testing.assert_array_equal(labels.proposal, jnp.zeros(13))


def test_saturation_drainage_under_residual_and_infeasibility():
    dz = grid()
    w = weights(dz)
    wet = entry(hy.USDA_MCS[1] - 0.001, dz)
    out = settle(dz, wet, 5.0, 0.0, candidate(alpha=1.0), 0.2, 0.4)
    assert out.runoff > 0.0
    assert out.after_infilt[-1] == wet.mc[-1]
    assert np.all(out.soil.mc <= hy.USDA_MCS[1])
    assert out.balance == pytest.approx(0.0, abs=1e-11)

    # Move water upward across one interface. Excess saturation becomes drainage.
    out = settle(dz, wet, 0.0, 0.0, candidate(interfaces=jnp.r_[-0.1, jnp.zeros(9)]), 0.2, 0.4)
    assert out.drain > 0.0
    assert out.drain_used == 0.0
    assert out.balance == pytest.approx(0.0, abs=1e-11)

    dry = entry(hy.USDA_MCR[1] - 0.001, dz)
    out = settle(dz, dry, 0.0, 0.0, candidate(), 0.2, 0.4)
    assert out.feasible and out.under
    assert (out.soil.mc < hy.USDA_MCR[1]).all()
    assert out.limit == 0.0
    np.testing.assert_array_equal(out.soil.us, 0.0)
    assert out.balance == pytest.approx(0.0, abs=1e-11)

    # Demand larger than the entire column is preserved and reported infeasible.
    demand = float(w @ wet.mc) + 1.0
    out = settle(dz, wet, -0.02, demand, candidate(drain=0.1), 0.2, 0.4)
    assert not out.feasible
    assert out.sink.sum() == pytest.approx(demand)
    assert out.drain_used == 0.0
    assert out.balance == pytest.approx(0.0, abs=1e-11)


def test_jit_and_jvp_conservation():
    dz = grid()
    h = weights(dz)
    soil = entry(0.2, dz)
    base = candidate(alpha=0.4, drain=0.1, b=0.5)

    def solve(proposal):
        out = settle(dz, soil, -0.01, 0.03, proposal, 0.2, 0.4)
        return out.soil.mc, out.limit

    # A downward interfacial movement redistributes exactly the same water.
    def directional(proposal):
        return jax.jvp(solve, (proposal,), (jnp.zeros(13).at[1].set(1.0),))

    (_, _), (dmc, dbeta) = jax.jit(directional)(base)
    np.testing.assert_allclose(dmc[:2], [-1 / h[0], 1 / h[1]], atol=1e-12)
    np.testing.assert_allclose(dmc[2:], 0.0, atol=1e-12)
    assert h @ dmc == pytest.approx(0.0, abs=1e-12)
    assert dbeta == 0.0
    grad = jax.grad(lambda proposal: solve(proposal)[1])(base)
    np.testing.assert_allclose(grad[-1], 0.4, atol=1e-12)


def test_pressure_at_residual_is_exact_and_conservative():
    from research.monthly_coarse_graining.water_ledger import _exact_floor

    dz = grid()
    r = hy.USDA_MCR[1]
    one = jnp.ones(1)
    # Strong deficits cause cancellation if the corrected value is formed as x + (r - x).
    mc = jnp.array([-0.09537, -0.0203109, -0.13, 0.02, 0.032, *([0.24] * 6)])
    profiles = jnp.stack([mc, jnp.full_like(mc, r - 0.001), mc.at[-1].set(-0.01)])
    patched, under = jax.jit(jax.vmap(_exact_floor, in_axes=(0, None)))(profiles, dz)
    source = hy.hydrol_soil_smooth_under_mcr(
        mc=profiles,
        mcr=one * r,
        dz_mm=dz,
        zmaxh_m=2.0,
        mask_soiltile=jnp.ones(3),
        soil_tile_index=4,
    )
    np.testing.assert_array_equal(under, source.is_under_mcr)
    np.testing.assert_allclose(patched, source.mc, rtol=0.0, atol=2e-15)
    np.testing.assert_array_equal(patched[0, :5], jnp.full(5, r))
    assert not under[0] and under[1]
    np.testing.assert_allclose((patched - profiles) @ weights(dz), 0.0, atol=1e-12)


def test_saturation_follows_configured_freeze_switch_even_without_ice():
    dz = grid()
    soil = entry(hy.USDA_MCS[1] - 0.001, dz)
    proposal = candidate(interfaces=jnp.r_[-0.1, jnp.zeros(9)])

    def run(flag):
        return settle(dz, soil, 0.0, 0.0, proposal, 0.2, 0.4, exact_floor=True, ok_freeze_cwrr=flag)

    source, legacy = run(True), run(False)
    np.testing.assert_array_equal(source.soil.mc, legacy.soil.mc)
    assert source.runoff == pytest.approx(legacy.drain) and source.runoff > 0
    assert source.drain == legacy.runoff == 0.0
    assert abs(source.balance) < 1e-11
