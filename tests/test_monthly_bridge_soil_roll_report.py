from research.monthly_coarse_graining import bridge_soil_roll_report as r


def station_table():
    data = {}
    for seed in (43, 71):
        for site in ("a", "b"):
            for mode, level, response in (
                ("carry", 5, 5),
                ("masked", 5, 5),
                ("old", 5, 5),
                ("daily", 4, 4),
                ("roll", 3, 3),
                ("paired", 3, 2),
            ):
                data[mode, seed, "free", "late", site] = dict(
                    level=float(level), response=float(response), zero_response=2.5
                )
    return data


def test_registered_comparisons_choose_paired_and_allow_equal_level():
    rows = r.comparisons(station_table(), expected=2, minimum=2)
    result = r.decisions(rows, expected=2)
    assert result["multiday"] and result["paired_response"] and result["paired_level_nonincrease"]
    assert result["selected_for_carbon_feedback"] == "paired"
    assert result["above_zero_response"] == dict(daily=False, roll=False, paired=True)


def test_missing_station_and_conflicting_seeds_block_decisions():
    data = station_table()
    del data["paired", 71, "free", "late", "a"]
    data["roll", 43, "free", "late", "a"]["response"] = 7
    rows = r.comparisons(data, expected=2, minimum=2)
    result = r.decisions(rows, expected=2)
    assert not result["multiday"]
    assert not result["paired_response"] and not result["paired_level_nonincrease"]
    assert result["selected_for_carbon_feedback"] == "daily"
