import jax
import numpy as np

from research.monthly_coarse_graining import train_supply_cross as cross


def test_gate_threshold_amount_and_true_closed_values_remain_distinct():
    raw = np.array([0.0, 0.8, 0.2, 0.1, 0.0, 1e-8, 0.7, 0.0])
    amount = np.array([0.4, 0.8, 0.2, 0.1, 0.6, 1e-8, 0.7, 1e-10])
    truth = np.array([0.5, 0.3, 0.0, -1e-9, 1e-8, 0.2, 1e-10, 0.8])
    with jax.enable_x64():
        np.testing.assert_array_equal(cross.replace_supply(raw, amount, truth, 0), raw)
        np.testing.assert_array_equal(
            cross.replace_supply(raw, amount, truth, 1), [0.0, 0.3, 0.2, 0.1, 0.0, 1e-8, 0.7, 0.0]
        )
        np.testing.assert_array_equal(
            cross.replace_supply(raw, amount, truth, 2), [0.4, 0.8, 0.0, -1e-9, 1e-8, 1e-8, 1e-10, 1e-10]
        )
        np.testing.assert_array_equal(cross.replace_supply(raw, amount, truth, 3), truth)


def test_entries_shift_at_day_seams_and_preserve_restart():
    end = np.arange(96.0).reshape(2, 48)
    expected = np.arange(-1.0, 95.0).reshape(2, 48)
    np.testing.assert_array_equal(cross.entries(end, -1.0), expected)


def test_confusion_uses_source_threshold_and_keeps_darkness_distinct():
    truth = np.array([[0.0, 0.5, 1e-8, 0.1], [0.1, 0.0, 1e-9, 0.4]])
    raw = np.array([[0.1, 0.0, 1e-9, 0.1], [0.1, 0.0, 0.7, 0.0]])
    used = truth.copy()
    light = np.array([[0.0, 10.0, 0.0, 10.0], [10.0, 0.0, 10.0, 10.0]])
    amount = np.array([[np.nan, 0.3, 1e-9, 0.1], [0.1, 0.4, 0.7, 0.1]])
    summary, daily = cross.supply_stats(truth, raw, amount, used, light)
    np.testing.assert_array_equal(daily["raw.all"], [[1, 1, 1, 1], [1, 1, 1, 1]])
    assert summary["gate"]["raw.daylight"]["intervals"] == dict(both_open=2, both_closed=0, false_open=1, missed_open=2)
    assert summary["gate"]["raw.daylight"]["error_days"] == 2
    assert summary["gate"]["used.all"]["error_days"] == 0
    assert summary["amount"]["all"]["raw_common_open"]["count"] == 2
    assert summary["amount"]["all"]["raw_common_open"]["mae"] == 0
    assert summary["amount"]["all"]["latent_true_open"]["count"] == 4
    assert summary["amount"]["all"]["latent_true_open"]["invalid"] == 0
    assert summary["magnitude"]["truth"]["tiny_positive"] == 2
    assert summary["magnitude"]["latent"]["nonfinite"] == 0
