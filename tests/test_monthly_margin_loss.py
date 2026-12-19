"""Post- versus pre-correction water supervision must not change predictions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining.margin_loss import LossScale, extra, margin, targets
from research.monthly_coarse_graining.water_ledger import _exact_floor


def test_only_available_prefix_defines_support_and_scaling():
    with jax.enable_x64():
        dz = np.r_[0.0, np.full(10, 200.0)]
        wet = hy.USDA_MCW[1] + 0.25 * hy.USDA_PCENT[1] * (hy.USDA_MCF[1] - hy.USDA_MCW[1])
        mc = np.full((2, 48, 11), wet)
        f = dict(raw_mc=mc.copy(), final_mc=mc.copy(), inlet_roots=np.ones_like(mc), dz=np.broadcast_to(dz, mc.shape))
        f["inlet_roots"][0, 3, 4] = 0
        f["raw_mc"][0, 2, :] = 0.05

        def get():
            return targets([(None, f)], dz, lengths=(1,), span=1)

        ref, scale, meta = get()
        assert scale.count == 48 * 10 - 1 and scale.knee == pytest.approx(0.25)
        assert not ref.eligible[0, 0, :, 0].any() and not ref.eligible[0, 0, 3, 4]
        assert (ref.raw[0, 0, 2] < 0).all() and meta["raw_below_zero"] == 10
        for key in ("raw_mc", "final_mc", "inlet_roots"):
            f[key][1] = np.nan
        ref2, scale2, meta2 = get()
        jax.tree.map(np.testing.assert_array_equal, ref, ref2)
        assert scale == scale2 and meta == meta2
        f["final_mc"][0] = 0.2
        with pytest.raises(ValueError, match="transition range"):
            get()


def test_raw_loss_has_gradient_at_a_corrected_plateau():
    with jax.enable_x64():
        dz = jnp.array([0.0] + [200.0] * 10)
        x = jnp.full(11, 0.1).at[2:6].set(0.055)
        mask = jnp.arange(11) == 3
        label = jnp.arcsinh(margin(jnp.full(11, 0.06), dz) / 0.1)
        scale = LossScale(0.1, 1.0, 1)

        def cost(value, post):
            mc = x.at[3].set(value)
            if post:
                mc, _ = _exact_floor(mc, dz)
            return extra(mc, dz, scale, mask, label)

        assert jax.grad(cost)(0.055, True) == 0
        analytic = jax.grad(cost)(0.055, False)
        assert analytic < 0
        fd = (cost(0.055 + 1e-7, False) - cost(0.055 - 1e-7, False)) / 2e-7
        np.testing.assert_allclose(analytic, fd, rtol=1e-6)
