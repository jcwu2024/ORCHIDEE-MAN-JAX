"""Focused tests of failure localization and the unchanged carbon predicates."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import panel_domain as d
from research.monthly_coarse_graining.compact_carbon import CompactCarbonForcing, CompactCarbonState


def test_first_invalid_clock_is_the_first_rejected_day():
    invalid = np.array([True, True, False, False])
    clocks = np.array([35088, 35136, 35184, 35232])
    report = d.first_invalid(invalid, clocks, 35040)
    assert report == dict(index=2, day=3, clock=35184, year_offset=0, day_of_year=3)
    with pytest.raises(AssertionError):
        d.first_invalid(invalid, clocks + 48, 35040)
    with pytest.raises(ValueError, match="no daily carbon"):
        d.first_invalid(np.ones(4, dtype=bool), clocks, 35040)


def sample():
    x = jnp.concatenate((jnp.ones(12), jnp.ones(5), jnp.full(4, 0.25)))
    state = CompactCarbonState(
        x,
        jnp.asarray(0.8),
        jnp.ones(11) * 298,
        jnp.full(11, 0.8),
        jnp.asarray(298.0),
        0.0153 * x[0],
        jnp.asarray(50.0),
        jnp.asarray(24.85),
        jnp.asarray(30.0),
        jnp.asarray(0.02),
        jnp.asarray(False),
    )
    forcing = CompactCarbonForcing(
        jnp.zeros(48), jnp.full(48, 298.0), jnp.full(48, 0.8), jnp.full((48, 11), 298.0), jnp.full((48, 11), 0.8)
    )
    params = jnp.array([50.0, 0.001, 0.2, 99.0])
    geometry = SimpleNamespace(root_weights=jnp.full(11, 1 / 11))
    diag = SimpleNamespace(
        gpp=jnp.asarray(0.0),
        agb=jnp.asarray(1.0),
        bgb=jnp.asarray(1.0),
        balance=jnp.asarray(0.0),
        resource=jnp.asarray(0.8),
    )
    return state, forcing, params, geometry, diag


def failed(state, forcing, params, geometry, new, diag):
    return {k for k, v in d.tree_fields(d.validity(state, forcing, params, geometry, new, diag)).items() if not bool(v)}


def test_depleted_leaf_failure_is_distinguished_from_gpp_and_forcing():
    state, forcing, params, geo, diag = sample()
    assert not failed(state, forcing, params, geo, state, diag)
    new = state._replace(carbon=state.carbon.at[0].set(0.99e-8))
    assert failed(state, forcing, params, geo, new, diag) == {"end_stock.leaf_positive", "end_stock.original"}
    diag.gpp = jnp.asarray(-1e-9)
    assert failed(state, forcing, params, geo, new, diag) == {
        "end_stock.leaf_positive",
        "end_stock.original",
        "nonnegative_daily_gpp",
    }
    diag.gpp = jnp.asarray(0.0)
    forcing = forcing._replace(vegstress=forcing.vegstress.at[0].set(1.1))
    assert failed(state, forcing, params, geo, new, diag) == {
        "end_stock.leaf_positive",
        "end_stock.original",
        "vegstress_max",
    }


def test_zero_change_comparison_checks_exact_discrete_and_bounded_float():
    a = {"float": np.array([0.1, 2.0]), "flag": np.array([True, False])}
    b = {"float": np.array([0.1 + 1e-10, 2.0]), "flag": a["flag"].copy()}
    assert not d.compare_trees(a, b, "prefix")["exact"]
    b["flag"][0] = False
    with pytest.raises(AssertionError):
        d.compare_trees(a, b, "prefix")
    b["flag"][0] = True
    b["float"][1] += 0.01
    with pytest.raises(AssertionError):
        d.compare_trees(a, b, "prefix")


def test_historical_gate_events_include_prior_drought_and_later_supply():
    h = dict(
        clock=np.arange(1, 5) * 48,
        entry_leaf=np.array([2.0, 1.0, 0.5, 1e-8]),
        end_leaf=np.array([1.0, 0.5, 1e-8, 0.9e-8]),
        lai=np.array([0.03, 0.015, 0.0075, 1e-10]),
        gpp=np.array([0.2, 0.0, 0.0, 0.0]),
        active=np.array([1, 0, 0, 0]),
        supplied=np.array([1, 0, 0, 2]),
        light=np.array([2, 2, 2, 2]),
        temp_growth=np.full(4, 25.0),
        growth_water=np.array([0.3, 0.0, 0.0, 0.95]),
    )
    result = d.historical_events(h)
    assert result["last_assimilating"]["day"] == 1
    assert result["first_after_last_assimilation"]["water_available"] == 0
    assert result["first_below_c3_lai_gate"]["day"] == 3
    assert result["last"]["water_available"] == 2
