import pytest

from research.monthly_coarse_graining.batch_teacher_budget import inventory, row, scenarios


def test_batches_sum_without_double_counting():
    rows = scenarios()
    for key in ("attempted_arms", "new_controls", "bytes_low", "bytes_high", "files_low", "files_high"):
        assert sum(item[key] for item in rows[:3]) == rows[3][key]
    assert rows[3]["attempted_arms"] == 240
    assert rows[5]["attempted_arms"] == 280


def test_48_year_scenario_recomputes_full_five_arms():
    result = row("old", 0, 1, 48)
    assert result["new_controls"] == 0
    assert result["attempted_arms"] == 5
    assert result["bytes_low"] == 2 * 280_685_716
    assert result["cpu_hours_high"] > result["cpu_hours_low"]


def test_staged_extension_has_no_duplicate_controls_and_preserves_old_costs():
    new24, _, direct, second = scenarios()[3:]
    assert second["new_controls"] == 0
    assert new24["source_days"] + second["source_days"] - direct["source_days"] == 48 * 5 * 24 * 365
    assert direct["bytes_low"] < new24["bytes_low"] + second["bytes_low"]
    assert new24["cpu_hours_low"] == round(
        (1914.55 + 2.5 + 109.33 + 0.23 + 716.62 + 5.23 + 2156.44 + 1.28) * 8 / 3600, 3
    )
    with pytest.raises(ValueError):
        row("invalid", -1, 0, 24)


def test_inventory_rejects_unregistered_training_catalog(tmp_path):
    p = tmp_path / "catalog"
    p.mkdir()
    (p / "training.tsv").write_bytes(b"site\tarm\tyears")
    with pytest.raises(ValueError, match="changed training"):
        inventory(tmp_path)
