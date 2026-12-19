import copy

import numpy as np
import pytest

from research.monthly_coarse_graining import bare_generalize as generalize
from research.monthly_coarse_graining.bare_readback import final_cursor


def test_extrapolation_is_exact_training_tail_including_physical_failures():
    rows = [dict(site=str(i), status="failed" if i in (6, 18) else "admitted") for i in range(32)]
    full = dict(selection="fixed", group="train", prefix=None, rows=rows)
    prefix = dict(selection="fixed", group="train", prefix=8, rows=rows[:8])
    tail = generalize.tail_roster(full, prefix)
    assert [r["site"] for r in tail["rows"]] == [str(i) for i in range(8, 32)]
    assert tail["rows"][10]["status"] == "failed"
    changed = copy.deepcopy(prefix)
    changed["rows"][2]["status"] = "failed"
    with pytest.raises(ValueError, match="exact leading subset"):
        generalize.tail_roster(full, changed)
    wrong = dict(prefix, group="validation")
    with pytest.raises(ValueError, match="training partition"):
        generalize.tail_roster(full, wrong)


def test_abs_relative_and_zero_counts_keep_the_planned_denominators():
    def arm(percent):
        return dict(
            status="ok",
            diagnostics=dict(
                periods={
                    "all": {
                        "days": 2190,
                        "metrics": {"GPP": {"percent": percent}},
                        "physical_zeros": 10,
                        "predicted_zeros": 8,
                        "missed_zeros": 3,
                        "false_zeros": 1,
                    }
                }
            ),
            closure=dict(water_mm=1e-12),
            mineral=dict(
                min_step_mm=3.0,
                dry_steps=2,
                blocked_steps=1,
                below_mcr_days=7,
                cumulative_water_residual_mm=-2e-12,
                cumulative_soil_residual_mm=1e-12,
            ),
            samples=[dict(cpu_s=0.5, wall_s=0.7)],
        )

    result = generalize.summarize_arms([arm(-20.0), arm(None), dict(status="failed")], planned=4, admitted=3)
    assert result["successful"] == 2 and result["model_failed"] == 1 and result["physical_failed"] == 1
    assert result["gpp_abs_relative"] == dict(
        n=2, defined=1, undefined=1, mean_abs_percent=20.0, median_abs_percent=20.0, max_abs_percent=20.0
    )
    assert result["zeros"]["missed_zeros"] == 6 and result["zeros"]["denominator_days"] == 4380


def test_long_halves_and_supply_error_use_exact_calendar_and_signed_counts():
    assert generalize.period_bounds(48 * 365) == dict(first24=(0, 8760), last24=(8760, 17520))
    with pytest.raises(ValueError, match="48-year"):
        generalize.period_bounds(20 * 365)
    source = np.array([0, 20, 48, 7], dtype=np.uint8)
    forecast = np.array([3, 8, 48, 0], dtype=np.uint8)
    result = generalize.compare_supply(source, forecast)
    assert result["difference"] == -16 and result["differing_days"] == 3
    assert result["physical_zero_supply_days"] == result["forecast_zero_supply_days"] == 1
    assert result["daily_count_mae"] == 5.5
    summary = generalize.percent_period(dict(physical=dict(GPP=20.0, NPP=0.0), error=dict(GPP=-4.0, NPP=2.0)))
    assert summary["relative_percent"] == dict(GPP=-20.0, NPP=None)


def test_strict_ledger_final_clock_is_nested_in_canopy_state():
    final = {"column.canopy.clock": np.array(96), "column.soil_mm": np.array(180.0)}
    final_cursor(final, np.array([48, 96]))
    with pytest.raises(ValueError, match="final canopy cursor"):
        final_cursor(final, np.array([48, 97]))
