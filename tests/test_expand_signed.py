"""Synthetic occupied PFT14 transitions. No weather archive or site access."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import expand_signed


def example(gpp, root, reserve, clock=96, previous=None):
    import jax
    import jax.numpy as jnp

    from research.monthly_coarse_graining import carbon_pilot as pilot
    from research.monthly_coarse_graining import negative_gpp

    with jax.enable_x64():
        entry = np.zeros(21)
        entry[:12] = [500, 2, 3, 2, 2, root, 2, reserve, 1, 1, 1, 1]
        entry[13] = 400
        entry[17] = 1
        if previous is not None:
            entry = previous.copy()
        lai = entry[0] * 0.0153
        parts = entry[:12] * [0.00235, 0.000119, 0.000119, 0, 0, 0.00167, 0.000119, 0.000119, 0.000119, 0.000119, 0, 0]
        parts[0] *= (0.3 * lai + 1.4 * (1 - np.exp(-0.5 * lai))) / lai
        if clock == 48:
            parts[:] = 0
        params = jnp.array([0.25, 30.0])
        if gpp < 0:
            new, budget = negative_gpp.negative_day(jnp.array(entry), gpp, jnp.array(parts), jnp.array(1.0), params)
        else:
            new, budget = pilot.day(jnp.array(entry), jnp.array([gpp, *parts, 1.0]), params)
        fields = {
            "clock": [clock],
            "obs": np.array([[gpp, budget.npp, *pilot.biomass(new), budget.maintenance, budget.growth]]),
            "gpp": np.full((1, 48), gpp / 48),
            "carbon": np.asarray(new)[None],
            "carbon.available_carbon": np.array([max(0.0, gpp - min(parts.sum(), 0.8 * gpp))]),
            "carbon.resource": np.ones(1),
            "carbon.death": np.array([budget.dead.sum()]),
            "carbon.turnover": np.array([budget.turnover.sum()]),
            "carbon.valid": np.ones(1, dtype=bool),
            "stempdiag": np.full((1, 48, 11), 273.15),
        }
    return fields, entry, 30.0


def audit(*args):
    return expand_signed.audit(*args, air=np.full((1, 48), 273.15), slope=0.04, weights=np.ones(11) / 11)


@pytest.mark.parametrize(
    "gpp, root, reserve, clock",
    [
        (0.0, 2.0, 0.0, 48),
        (0.0, 2.0, 0.0, 96),
        (-0.1, 2.0, 0.0, 96),
        (-0.1, 2.0, 10.0, 96),
        (8.0, 2.0, 0.0, 96),
        (8.0, 0.0, 0.0, 96),
    ],
)
def test_synthetic(gpp, root, reserve, clock):
    args = example(gpp, root, reserve, clock)
    report = audit(*args)
    json.dumps(report, allow_nan=False)
    assert report["closed"], report
    assert report["negative_gpp"]["days"] == int(gpp < 0)
    assert report["negative_root"]["days"] == int(gpp > 0)
    assert report["root_floor"]["days"] == int(gpp > 0 and root == 0)
    assert report["reserve_floor"]["days"] == int(gpp <= 0 and reserve == 0 and clock > 48)
    assert expand_signed.audit(*args)["closed"]


def test_unbalanced_root_and_invalid_are_separate():
    args = example(8.0, 2.0, 0.0)
    args[0]["carbon"] = args[0]["carbon"].copy()
    args[0]["carbon"][0, 5] += 0.001
    args[0]["carbon.valid"][0] = False
    result = audit(*args)
    assert not result["closed"]
    assert result["first_failure_clock"]["root"] == 96
    assert result["invalid"]["days"] == 1


def test_partial_leaf_renewal_across_consecutive_days():
    # Masked rows of the first cohort and fresh leaf mass refer to the same days.
    prior, rows = None, []
    for clock, value in zip((96, 144, 192, 240), (8.0, 0.0, -0.01, 5.0), strict=True):
        fields, old, residence = example(value, 2.0, 0.0, clock, previous=prior)
        if prior is None:
            origin = old
        rows.append(fields)
        prior = fields["carbon"][0]
    data = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    result = expand_signed.audit(
        data, origin, residence, air=np.full((4, 48), 273.15), slope=0.04, weights=np.ones(11) / 11
    )
    assert result["closed"]
    assert result["negative_gpp"]["days"] == 1
    assert result["negative_root"]["days"] == 2


@pytest.mark.parametrize(
    "gpp, root, reserve",
    [
        (-0.000001, 0.5, 4.0),
        (-0.1, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.1, 0.5, 0.0),
        (8.0, 2.0, 0.0),
        (8.0, 0.0, 0.0),
    ],
)
def test_npp_stage_against_physical_kernel(gpp, root, reserve):
    """Hold allocation and demand fixed. Compare the stocks before mortality."""
    import jax
    import jax.numpy as jnp

    from jax_orchidee.stomate.carbon_kernels import npp_closed_update
    from research.monthly_coarse_graining import carbon_pilot, negative_gpp

    with jax.enable_x64():
        _, entry, residence = example(gpp, root, reserve)
        state = jnp.asarray(entry)
        params = jnp.array([0.25, residence])
        parts = jnp.array([0.1, 0.01, 0.02, 0.0, 0.0, 0.0, 0.001, 0.0, 0.01, 0.02, 0.0, 0.0])
        f = carbon_pilot.fractions(state[0], state[12], 1.0, params[0])
        assert f[5] == pytest.approx(-0.073125)
        if gpp < 0:
            _, budget = negative_gpp.negative_day(state, gpp, parts, jnp.array(1.0), params)
        else:
            _, budget = carbon_pilot.day(state, jnp.array([gpp, *parts, 1.0]), params)
        physical = npp_closed_update(
            jnp.zeros((1, 14, 12, 1)).at[0, 13, :, 0].set(state[:12]),
            jnp.zeros((1, 14)).at[0, 13].set(gpp),
            jnp.zeros((1, 14, 12)).at[0, 13].set(f),
            jnp.zeros((1, 14, 12)).at[0, 13].set(parts),
            jnp.zeros((1, 14), dtype=bool).at[0, 13].set(True),
            jnp.full(14, 0.28),
            min_stomate=1e-8,
        )
        np.testing.assert_allclose(budget.dead * (365 * residence), physical.biomass[0, 13, :, 0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(budget.allocation, physical.bm_alloc[0, 13, :, 0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            [budget.maintenance, budget.growth, budget.npp],
            [physical.resp_maint[0, 13], physical.resp_growth[0, 13], physical.npp[0, 13]],
            atol=1e-12,
            rtol=0,
        )
