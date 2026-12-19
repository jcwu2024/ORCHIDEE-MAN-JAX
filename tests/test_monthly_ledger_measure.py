from types import SimpleNamespace

import numpy as np

from research.monthly_coarse_graining import ledger_measure as measure


def test_physical_label_reconstruction_separates_raw_flux_from_actual_sink():
    dz = np.full(11, 2000.0 / 11)
    weight = 0.5 * (dz + np.r_[dz[1:], 0.0])
    mc = np.full(11, 0.2)
    start = mc @ weight
    fast = SimpleNamespace(soil=SimpleNamespace(soil=SimpleNamespace(mc=mc, us=np.zeros(11)), store=0.2))
    rain = np.zeros((2, 48))
    rain[:, 0] = 5.0
    case = SimpleNamespace(
        site=SimpleNamespace(water=SimpleNamespace(dz=dz)),
        days=SimpleNamespace(air=SimpleNamespace(precip_rain=rain)),
        state=SimpleNamespace(fast=fast, plant=SimpleNamespace(carbon=np.ones(21))),
    )
    wet, bare, transpir, humrel = (np.zeros((2, 48)) for _ in range(4))
    wet[:, 0] = [1.0, 2.0]
    bare[:, 0] = [2.0, 3.0]
    transpir[0, :2] = [3.0, 1.0]
    transpir[1, :2] = [2.0, 4.0]
    humrel[0, 1] = 0.3
    humrel[1, 0] = 0.3
    us = np.zeros((2, 11))
    us[0, 0] = 0.3
    ground = np.array([3.9, 2.9])
    ae = np.array([1.5, -0.5])
    uptake = np.array([1.0, 2.0])
    runoff, drainage = np.array([0.2, 0.1]), np.array([0.4, 0.7])
    stock = start + np.cumsum(ground - ae - uptake - runoff - drainage)
    z = {
        "moisture": np.broadcast_to(stock[:, None] / weight.sum(), (2, 11)),
        "store": np.array([0.3, 0.4]),
        "wet": wet,
        "bare": bare,
        "transpir": transpir,
        "humrel": humrel,
        "us": us,
        "next_humrel": np.array([0.3, 0.0]),
        "ledger.runoff": runoff,
        "ledger.drainage": drainage,
        "ledger.soil": np.full(2, 1e-12),
        "ledger.canopy": np.full(2, 2e-13),
        "clock": np.array([48, 96]),
        "obs": np.zeros((2, 6)),
        "carbon.live_carbon": np.full(2, 12.0),
        "carbon.death": np.zeros(2),
        "carbon.turnover": np.zeros(2),
    }
    result, info = measure.source_water(case, z)
    np.testing.assert_allclose(result["ground"], ground, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["uptake"], uptake, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["soil_ae"], ae, rtol=0, atol=1e-12)
    assert info["source_reconstruction"]["transpir_minus_gated_uptake_mm"] == 7.0
    assert info["source_reconstruction"]["max_daily_ae_residual_bound_mm"] == 48 * (1e-12 + 2e-13)


def test_negative_storage_is_preserved_and_prefix_exposes_each_contribution():
    ref = {k: np.zeros(3) for k in measure.FLOWS}
    ref.update(soil_mm=np.array([5.0, 5.0, 5.0]), store=np.zeros(3))
    actual = {k: v.copy() for k, v in ref.items()}
    actual["soil_mm"] = np.array([3.0, -1.0, -2.0])
    actual["soil_ae"] = np.array([1.0, 2.0, 0.0])
    actual["uptake"] = np.array([0.0, 2.0, 1.0])
    actual["runoff"] = np.array([1.0, 0.0, 0.0])
    domain = measure.storage_domain(actual["soil_mm"], [48, 96, 144], 4.0, 5.0)
    assert domain["negative_days"] == 2 and domain["first_negative_clock"] == 96
    assert domain["below_mcr_days"] == 3 and domain["negative_sum_deficit_mm_days"] == 3.0
    cross = measure.crossing(ref, actual, dict(soil_mm=5.0, store=0.0), domain["first_negative_index"])
    assert cross["complete_days_before"] == 1 and cross["previous_mm"] == 3.0
    assert cross["before"]["soil_ae"]["error"] == 1.0
    assert cross["through"]["uptake"]["error"] == 2.0
    assert cross["available_before_release_mm"] == -1.0


def test_strict_success_comparison_retains_numeric_discrepancies():
    a = dict(clock=np.array([48, 96]), water=np.array([10.0, 20.0]))
    b = {k: v.copy() for k, v in a.items()}
    assert measure.compare_fields(a, b)["all_exact"]
    b["water"][0] += 1e-7
    result = measure.compare_fields(a, b)
    assert not result["passed"] and result["max_abs"] > 1e-8
