"""Lightweight tests of clock zero, day-one establishment and the paired audit."""

import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import bridge_cold_continuation as tail
from research.monthly_coarse_graining import bridge_cold_input as inputs
from research.monthly_coarse_graining import bridge_cold_model as cold
from research.monthly_coarse_graining import bridge_cold_native as native
from research.monthly_coarse_graining import bridge_cold_results as results
from research.monthly_coarse_graining import bridge_cold_run as runner
from research.monthly_coarse_graining import compact_carbon as cc
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining.compact_driver import Atmosphere
from research.monthly_coarse_graining.delivery_capture import sha


def empty():
    return cc.CompactCarbonState(
        jnp.zeros(21), 0.0, jnp.zeros(11), jnp.zeros(11), jnp.array(300.0), 0.0, 0.0, 0.0, 30.0, 1.0, jnp.asarray(True)
    )


def test_wind_changes_exactly_one_sample_and_preserves_encoder_input():
    v = jnp.array([2.0, 4.0, 6.0])
    air = Atmosphere(**{k: v for k in Atmosphere._fields})._replace(zlevuv=v * 5, v=-v)
    x = cold.first_wind(air)
    k = np.log(2.0 / 999999.0) / np.log(10.0 / 999999.0)
    np.testing.assert_allclose(x.u, [2 * k, 4.0, 6.0], rtol=1e-14)
    np.testing.assert_array_equal(x.v, -x.u)
    np.testing.assert_array_equal(x.zlevuv, [2.0, 20.0, 30.0])
    np.testing.assert_array_equal(air.u, v)
    np.testing.assert_array_equal(air.zlevuv, [10.0, 20.0, 30.0])
    for name in set(air._fields) - {"u", "v", "zlevuv"}:
        np.testing.assert_array_equal(getattr(air, name), getattr(x, name))


@pytest.mark.parametrize(
    ("clock", "end", "annual", "initial", "ok"),
    [
        (0, 48, True, 0.0, True),
        (35040, 35088, True, 0.0, False),
        (0, 48, False, 0.0, False),
        (0, 47, True, 0.0, False),
        (0, 48, True, 1.0, False),
    ],
)
def test_source_entry_rejects_warm_carbon_and_any_clock_offset(clock, end, annual, initial, ok):
    plant = empty()._replace(carbon=empty().carbon.at[0].set(initial))
    col = SimpleNamespace(clock=jnp.asarray(clock), plant=plant, inundation=1.0)
    day = SimpleNamespace(end_clock=jnp.asarray(end), new_year=jnp.asarray(annual))
    err, _ = checkify.checkify(lambda: cold.check_origin(col, day))()
    assert (err.get() is None) == ok


def test_inaugural_cohort_is_external_carbon_once_and_has_no_gpp():
    plant = empty()
    grid = cc.geometry_from_diaglev(np.linspace(0.01, 2.0, 11))
    # Synthetic stocks, no downloaded state or training records required.
    seed = jnp.array(
        [30.0, 25.0, 15.0, 40.0, 15.0, 30.0, 1.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    )
    weather = cc.CompactCarbonForcing(
        jnp.zeros(48), jnp.full(48, 300.0), jnp.full(48, 0.8), jnp.full((48, 11), 302.0), jnp.full((48, 11), 0.7)
    )
    params = jnp.array([65.0, 0.03, 0.25, 40.0])
    first = checkify.checkify(cold.establish)
    err, (end, diag, obs) = first(plant, seed, weather, params, grid)
    err.throw()
    np.testing.assert_array_equal(obs[jnp.array([0, 1, 4, 5])], 0.0)
    assert bool(diag.valid) and end.lai > 0 and not end.firstcall_season and diag.turnover > 0
    initial = float(seed[:12].sum())
    np.testing.assert_allclose(diag.death, initial / (365 * 40), rtol=0, atol=1e-12)
    np.testing.assert_allclose(diag.live_carbon + diag.turnover + diag.death, initial, rtol=0, atol=1e-12)
    np.testing.assert_allclose(audit.stocks({"column.plant.carbon": np.asarray(end.carbon)}), obs[2:4])
    assert "cold pre-prescribe flux" in first(end, seed, weather, params, grid)[0].get()
    assert (
        "cold pre-prescribe flux"
        in first(plant, seed, weather._replace(gpp=weather.gpp.at[10].set(0.1)), params, grid)[0].get()
    )
    invalid = seed.at[17].set(0.5).at[18].set(0.5)
    assert "prescribed first cohort" in first(plant, invalid, weather, params, grid)[0].get()


def test_ledger_closes_from_zero_and_rejects_second_establishment():
    fields = {
        "clock": np.array([48, 96]),
        "obs": np.zeros((2, 6)),
        "carbon.live_carbon": np.array([9.0, 8.0]),
        "carbon.death": np.array([0.3, 0.1]),
        "carbon.turnover": np.array([0.7, 0.9]),
    }
    table = runner.ledger(fields, 10.0)
    np.testing.assert_array_equal(table[:, 7], [10.0, 0.0])
    hybrid_run.audit(table, 0.0)
    np.testing.assert_array_equal(audit.suffix_ledger(fields)[:, 7], 0.0)
    table[1, 7] = 10.0
    with pytest.raises(ValueError, match="carbon"):
        hybrid_run.audit(table, 0.0)


def test_annual_receipt_matches_packet_sum_and_independently_checks_continuous_ledger():
    packet, ledger = 853.4809431932985, 853.4809431932983
    days = np.zeros((1, 10))
    days[0, 6] = packet
    record = dict(previous_carbon=packet, **hybrid_run.audit(days, packet))
    proof = audit.annual_closure(days, record, packet, ledger)
    assert record["closure"]["live_gC"] == 0.0
    assert proof["continuous"]["live_gC"] == proof["packet_minus_ledger_gC"] == packet - ledger > 0
    with pytest.raises(ValueError, match="initial carbon"):
        audit.annual_closure(days, dict(record, previous_carbon=ledger), packet, ledger)
    with pytest.raises(ValueError, match="annual native closure"):
        audit.annual_closure(days, dict(record, closure=proof["continuous"]), packet, ledger)
    with pytest.raises(AssertionError):
        audit.annual_closure(days, record, packet, ledger + 2e-10)


def test_no_historic_state_or_damaged_receipt_can_enter_the_new_input_loader(tmp_path):
    src = tmp_path / "case"
    src.mkdir()
    (src / "run.json").write_bytes(b"{}")
    (src / "complete.json").write_text(json.dumps({"report": "different"}), encoding="utf8")
    with pytest.raises(ValueError, match="cold input receipt"):
        inputs.load(tmp_path, src, native.SITES[0], full=False)
    with pytest.raises(ValueError, match="site|origin"):
        tail.predecessor(src, 1962, {"site": native.SITES[0]}, {"inputs": {"site": "other"}})
    with pytest.raises(ValueError, match="scope"):
        audit.entry(tmp_path, "outside")
    with pytest.raises(ValueError, match="file identity"):
        audit.checked(src / "run.json", sha(b"different"))


def test_diagnostic_preserves_the_absolute_and_exact_zero_gpp_gates():
    x = np.zeros((3, 10))
    y = x.copy()
    y[0, 1] = 1.0e-8
    assert audit.ten(x, y)["passed"]
    y[1, 0] = 1.0e-14
    y[2, 6] = 1.1e-8
    r = audit.ten(x, y)
    assert r["first_failed_day"] == 2 and r["extreme_day"] == 3
    assert r["zero_mismatch"] == r["over_days"] == 1 and not r["passed"]
    y[1, 0] = np.nan
    with pytest.raises(ValueError, match="daily values"):
        audit.ten(x, y)


def test_noleap_annual_stock_flux_and_signed_window_arithmetic():
    x = np.zeros((730, 10))
    x[:, :2] = [2.0, 1.0]
    x[[364, 729], 2:4] = [[30.0, 5.0], [20.0, 7.0]]
    y = results.annual(x)
    np.testing.assert_array_equal(y, [[30.0, 5.0, 730.0, 365.0], [20.0, 7.0, 730.0, 365.0]])
    z = results.window(y, y + np.array([[3.0, 0.0, 0.0, 0.0], [-5.0, 0.0, 0.0, 0.0]]))
    assert z["AGB_mae"] == 4 and z["AGB_bias"] == 1 and z["AGB_last"] == 5
    assert results.date365(1964, 60) == "1964-03-01"
    assert results.date365(1961, 18250) == "2010-12-31"
    assert results.date365(1963, 12045) == "1995-12-31"
    with pytest.raises(ValueError, match="whole noleap"):
        results.annual(x[:-1])
    with pytest.raises(ValueError, match="annual pair"):
        results.window(y, y[:1])


def test_first_two_years_are_not_in_old_means_and_reference_is_matched():
    series = {}
    for key, year in results.START.items():
        days = 365 * (2011 - year)
        x = np.zeros((days, 10))
        x[:, 2] = dict(physical=1, hybrid=4, native=1, old_physical=5, old_hybrid=3)[key]
        if year == 1961:
            x[:730, 2] += 1000.0
        series[key] = x
    t = {k: [] for k in ("annual", "windows", "summary")}
    results.trajectory("toy", series, 2010, t)
    assert t["annual"][1]["old_physical_AGB"] is None
    assert t["annual"][2]["old_physical_AGB"] == 5
    row = t["summary"][0]
    assert row["AGB_new_mae"] == 3 and row["AGB_old_mae"] == 2
    assert row["AGB_change_2010"] == 1 and row["AGB_error_2010"] == 3
    assert all(x["first"] >= 1963 for x in t["windows"] if "old" in x["reference"])


def test_stock_shift_distinguishes_carry_from_new_growth_and_losses():
    previous = {"column.plant.carbon": np.zeros(21)}
    old = np.zeros((17520, 10))
    new = np.zeros((18250, 10))
    new[729, 6] = 5
    new[730, [1, 8, 9]] = [9, 3, 1]
    new[-1, 6] = 10
    row = results.balance("toy", "hybrid", new, old, previous)
    assert row["initial_live"] == row["net_after_1962"] == 5
    assert row["final_live"] == 10 and row["residual"] == 0
    new[-1, 6] -= 1
    with pytest.raises(ValueError, match="paired carbon difference"):
        results.balance("toy", "hybrid", new, old, previous)


def test_plot_pairing_preserves_every_common_year_and_both_references():
    from research.monthly_coarse_graining.bridge_cold_figure import extract

    t = {k: [] for k in ("annual", "windows", "summary")}
    series = {}
    for key, first in results.START.items():
        x = np.zeros((365 * (2011 - first), 10))
        x[:, 2:4] = dict(physical=1, hybrid=4, native=1, old_physical=5, old_hybrid=3)[key]
        series[key] = x
    for site in native.SITES:
        results.trajectory(site, series, 2010, t)
    data = [{k: "" if v is None else str(v) for k, v in row.items()} for row in t["annual"]]
    values = extract(data, t["summary"])
    assert len(values) == 3 * 2 * 48
    assert values[0][-3:] == (1.0, 3.0, -2.0)
    assert (values[0][2], values[-1][2]) == (1963, 2010)
    with pytest.raises(ValueError, match="annual coverage"):
        extract(data[:-1] + [data[0]], t["summary"])
