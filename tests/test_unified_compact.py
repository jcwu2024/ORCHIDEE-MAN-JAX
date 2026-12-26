"""Single-path routing, state and trajectory invariants. No site data."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics import domain, phase_pair, scope, unified
from research.monthly_coarse_graining import teacher50_store as store


def annual():
    return np.full(365, 284.0), np.full((1, 32, 2), 285.0), np.zeros(11)


def test_soil_phase_band_is_not_a_cold_air_test():
    low, t, ice = annual()
    low[20] = 273.2574
    domain.phase_extent(low, t, ice, 1962)
    low[20] = 273.15
    with pytest.raises(domain.OutOfDomain) as exc:
        domain.phase_extent(low, t, ice, 1962)
    assert exc.value.event.reason == "soil_at_or_below_zero"
    assert exc.value.event.details["day"] == 21
    low[20] = np.nan
    with pytest.raises(ValueError):
        domain.phase_extent(low, t, ice, 1962)


@pytest.mark.parametrize("what", ["thermal", "hydro"])
def test_unverified_frozen_december_rejects_the_site(what):
    low, t, ice = annual()
    if what == "thermal":
        t[0, 1, 0] = 274.15
    else:
        ice[0] = 1e-9
    with pytest.raises(domain.OutOfDomain) as exc:
        domain.phase_extent(low, t, ice, 1962)
    assert exc.value.event.clock == 35040


def test_fixed_train_campaign_scope():
    assert set(scope.D5).isdisjoint(scope.D6)
    assert len(set(scope.PANEL)) == 7
    assert {scope.campaign(site) for site in scope.PANEL} == {"", "expand_837c9fb5"}
    with pytest.raises(ValueError):
        scope.campaign("unlisted")
    events = unified.preflight(NS(site="221.0-087.0", forcing=lambda: ([], {})))[0]
    assert events[0].reason == "outside_unified_panel"


def test_forcing_exit_skips_candidate_and_reads_whole_native(tmp_path):
    event = domain.Event("forcing", "snowfall", 500)
    days = np.zeros((18250, 10))
    days[:, 6] = days[0, 7] = 1.0
    case = NS(
        site="249.0-113.0",
        identity="example",
        forcing=lambda: ([event], {}),
        full=lambda: domain.Series("full_jax", "example", 1, 876000, days),
    )
    report = dict(identity=case.identity, first_clock=1, last_clock=876000)
    unified.fallback(case, tmp_path, unified.preflight(case)[0], report)
    pin = store.seal(tmp_path, report)
    result = unified.selected(tmp_path, pin)
    assert result.engine == "full_jax" and not report["passed"]
    np.testing.assert_array_equal(result.days, days)
    with pytest.raises(ValueError):
        unified.selected(tmp_path, "0" * 64)


def test_growth_uses_both_opening_stocks_and_the_1995_boundary():
    base = np.zeros((18250, 10))
    trial = base.copy()
    trial[35 * 365 - 1 :, 2:4] = [1.0, -1.0]
    result = phase_pair.growth(base, trial)
    assert result["windows"]["late"]["net_change_bias"] == [0.0, 0.0]
    assert result["windows"]["early"]["net_change_bias"] == [1.0, -1.0]
    assert result["increment_delta"][34] == [1.0, -1.0]
    assert result["max_abs_increment"] == [1.0, 1.0]
