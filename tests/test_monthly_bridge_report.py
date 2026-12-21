import csv

import numpy as np

from research.monthly_coarse_graining.bridge_report import aggregate, metric_stats, paired, raw_score, read_rows


def row(site, seed, arm, value, mode="short"):
    return dict(
        mode=mode, site=site, cohort="other50", seed=seed, arm=arm, value=value, steps=0 if value is None else 2
    )


def test_station_weight_and_missing_denominator():
    rows = [
        row("a", 43, "base", 1),
        row("a", 43, "vc90", 3),
        row("a", 71, "base", 6),
        row("a", 71, "vc90", None),
        row("b", 43, "base", 10),
        row("c", 43, "base", None),
    ]
    assert metric_stats(rows, "value") == (7, 2, 4)
    assert metric_stats([rows[-1]], "value") == (None, 0, 0)
    report = next(
        x
        for x in aggregate(rows, counts=("steps",))
        if x["cohort"] == "all58" and x["seed"] == "both" and x["arm"] == "all"
    )
    assert report["sites"] == 3 and report["rows"] == 6
    assert report["value"] == 7 and report["value_sites"] == 2 and report["value_rows"] == 4
    assert report["steps_pooled"] == 8


def test_paired_same_seed_and_opposite_change():
    rows = [
        row("a", 43, "base", 2),
        row("a", 71, "base", 2),
        row("b", 43, "base", 2),
        row("a", 43, "base", 1, "extended"),
        row("a", 71, "base", 3, "extended"),
        row("b", 43, "base", None, "extended"),
    ]
    report = next(
        x
        for x in paired(rows, "test", ("value",))
        if x["cohort"] == "all58" and x["seed"] == "both" and x["arm"] == "base"
    )
    assert report["sites"] == 1 and report["rows"] == 2
    assert report["delta"] == 0 and report["stations_equal"] == 1
    assert report["rows_lower"] == 1 and report["rows_higher"] == 1
    assert report["paired_seed_sites"] == 1 and report["opposite_seed_sign"] == 1


def test_empty_and_zero_are_different_on_read(tmp_path):
    p = tmp_path / "values.tsv"
    with p.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(("site", "seed", "steps", "h_bias"))
        writer.writerow(("a", 43, 0, ""))
        writer.writerow(("b", 71, 1, 0))
    assert read_rows(p) == [dict(site="a", seed=43, steps=0, h_bias=None), dict(site="b", seed=71, steps=1, h_bias=0.0)]


def test_raw_score_shared_level_error_has_zero_response_error():
    ref = {arm: np.ones((2190, 6)) for arm in ("base", "vc90", "vc110", "slow_minus", "slow_plus")}
    forecast = {arm: a + 0.5 for arm, a in ref.items()}
    assert raw_score(ref, forecast) == (0.5, 0.0)
    assert raw_score(ref, ref) == (0.0, 0.0)
