"""A/B/C state and AD controls on a smooth, shortened two-site sequence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("optax")

from research.monthly_coarse_graining.causal_water import Soil
from research.monthly_coarse_graining.decoder_learning import Sample, Truth, loss
from research.monthly_coarse_graining.horizon_water import connections, objective, prepare
from research.monthly_coarse_graining.water_decoder import Dawn, Day, init


def record(n, seed):
    rng = np.random.default_rng(seed)
    days = (n, 3)
    dz = np.r_[0, 2000 * 2.0 ** np.arange(10) / 1023]
    root = np.broadcast_to(np.r_[0.0, np.full(10, 0.1)], (n, 11)).copy()
    moisture = np.full_like(root, 0.22)
    dawn = Dawn(Soil(moisture, root, root * 0.8), np.full(n, 0.3))
    x = np.ones(days)
    inputs = Day(rng.normal(size=(*days, 13)), -0.001 * x, 0.003 * x, 0.1 * x, 0.2 * x, x)
    mask = np.ones((*days, 13), dtype=bool)
    mask[..., 0] = False
    mask[0, 0, 0] = True
    target = Truth(np.full(mask.shape, 0.004), mask, np.full((*days, 11), 0.21), 0.7 * x, 0.1 * x, x, x)
    f = dict(inlet_mc=np.full((*days, 11), 0.22), sink=np.zeros((*days, 11)), dz=np.broadcast_to(dz, (*days, 11)))
    f.update(ok_freeze_cwrr=np.ones(days, bool), frozen=np.zeros((*days, 11)))
    return Sample(dawn, inputs, target), f


def test_split_precedes_normalization_and_no_site_crossing():
    records = [record(6, 12), record(2, 34)]
    a = prepare(records, lengths=(4, 2), span=2)
    for x in jax.tree.leaves(records[0][0]):
        if x.dtype.kind == "f":
            x[4:] = np.nan
    b = prepare(records, lengths=(4, 2), span=2)
    jax.tree.map(np.testing.assert_array_equal, a, b)
    np.testing.assert_array_equal(b[-1].first, [True, False, True])
    np.testing.assert_array_equal(b[-1].samples.days.weather[-1], records[1][0].days.weather)
    with pytest.raises(ValueError, match="whole blocks"):
        prepare(records, lengths=(4, 2), span=3)
    with pytest.raises(ValueError, match="group"):
        connections(a[-1], "D")
    records[0][1]["ok_freeze_cwrr"][0, 0] = False
    with pytest.raises(ValueError, match="OK_FREEZE"):
        prepare(records, lengths=(4, 2), span=2)


def test_gradient_boundaries_and_matched_loss():
    with jax.enable_x64():
        p = init(17, True)
        _, norm, dz, blocks = prepare([record(4, 12), record(2, 34)], lengths=(4, 2), span=2)
        sample = blocks.samples
        links = {k: connections(blocks, k) for k in "ABC"}
        f = jax.jit(jax.value_and_grad(objective, has_aux=True), static_argnames="remat")
        (a, ta), ga = f(p, norm, dz, sample, links["A"])
        (b, tb), gb = f(p, norm, dz, sample, links["B"])
        (c, tc), gc = f(p, norm, dz, sample, links["C"])
        checked = f(p, norm, dz, sample, links["C"], remat=True)

        def close(x, y):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-11)

        jax.tree.map(close, checked, ((c, tc), gc))
        # Independent comparison with the original vmap short-window loss, including rare masks.
        ref, _ = jax.jit(loss, static_argnames="paper_ledger")(p, norm, dz, sample, paper_ledger=True)
        close(a, ref)
        jax.tree.map(np.testing.assert_array_equal, (b, tb), (c, tc))
        jax.tree.map(np.testing.assert_array_equal, ta.starts, sample.dawn)
        jax.tree.map(lambda x, y: close(x[1], y[0]), tc.starts, tc.ends)
        jax.tree.map(lambda x, y: close(x[[0, 2], ...], y[[0, 2], ...]), ta.ends, tc.ends)
        # Treat each predicted initial state as fixed for the truncated gradient.
        (fixed, _), gf = f(p, norm, dz, sample._replace(dawn=tb.starts), links["A"])
        close(fixed, b)
        jax.tree.map(close, gb, gf)
        assert np.linalg.norm(gc["out"][1] - gb["out"][1]) > 1e-8
        assert np.linalg.norm(ga["out"][1] - gb["out"][1]) > 1e-8

        # Late states respond to an early input only in C. No connection reaches site 2.
        def through(net, link):
            s = sample._replace(days=sample.days._replace(net=net))
            _, t = objective(p, norm, dz, s, link)
            return t.ends.soil.mc[:, 0]

        change = jnp.zeros_like(sample.days.net).at[0, -1, -1].set(1.0)

        @jax.jit
        def slope(link):
            return jax.jvp(lambda x: through(x, link), (sample.days.net,), (change,))[1]

        for k in "ABC":
            deriv = slope(links[k])
            assert abs(deriv[0]) > 0.1 and deriv[2] == 0
            assert (abs(deriv[1]) > 1e-5) if k == "C" else (deriv[1] == 0)
