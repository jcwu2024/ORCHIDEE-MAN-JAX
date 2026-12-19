import csv
from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import transfer_figure as tf


def records():
    rows = {}
    for i, arm in enumerate(tf.ARMS):
        for n in (0, 1):
            tag = f"{arm}-noise{n}"
            rows["s", tag] = dict(
                status="ok",
                site="s",
                tag=tag,
                noise=n,
                arm=arm,
                reference="fixed",
                expected=[1.0 if not i else 1.1] * 4,
                baseline={"objective": float(i * 10)},
                fitted={"objective": float(i * 10 + n)},
                relative_parameter_error=[-2, n, 4 * n, -1],
            )
    return dict(main=rows, metric=deepcopy(rows))


def test_station_medians_and_independent_no_change_groups():
    table = records()
    table["metric"]["s", "base-noise0"]["relative_parameter_error"][0] = -8.0
    item = tf.short_result("s", table)
    assert item["changed_pairs"] == 8 and item["control_pairs"] == 2
    assert item["loss_main"] == 25.5 and item["loss_base"] == 25
    assert (item["deviation_base"], item["deviation_main"], item["deviation_metric"]) == (0, 4, 8)
    table["main"]["s", "mix2-noise1"]["status"] = "failed"
    item = tf.short_result("s", table)
    assert item["changed_pairs"] == 7 and item["loss_metric"] is None and item["deviation_metric"] == 8
    table["main"]["s", "base-noise1"]["status"] = "failed"
    assert tf.short_result("s", table)["deviation_base"] is None


def test_invalid_or_unpaired_scores_cannot_enter_figure():
    table = records()
    t = table["metric"]["s", "mix2-noise0"]
    t["baseline"]["objective"] = 21
    with pytest.raises(ValueError, match="same clean"):
        tf.short_result("s", table)
    t["baseline"]["objective"] = 20
    t["fitted"]["objective"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        tf.short_result("s", table)


def test_forecast_keeps_zero_separate_from_failed_and_missing(tmp_path):
    data = {k: k != "metric" for k in tf.forward_run.ARMS}
    ledger = {"arms": {k: {"physical": {"status": "ok" if ok else "failed"}} for k, ok in data.items()}}
    win = dict(
        days=15330,
        observations=1092,
        physical=dict(base={"rms_in_sigma": 2.4}, main={"rms_in_sigma": 0.0}, metric=None),
    )
    row = {"availability": {"physical": data}, "windows": {tf.deployment.WINDOW: win}}
    item = tf.long_result(ledger, row)
    assert item["future_metric"] is None and item["future_main"] == 0
    path = tmp_path / "scores.csv"
    tf.write_table(path, [item])
    with path.open(encoding="utf-8-sig") as stream:
        record = next(csv.DictReader(stream))
    assert record["future_metric"] == "" and record["future_main"] == "0.0"
    data["truth"] = False
    ledger["arms"]["truth"]["physical"]["status"] = "failed"
    with pytest.raises(ValueError, match="paired future"):
        tf.long_result(ledger, row)
    win["physical"] = dict.fromkeys(tf.SERIES)
    assert tf.long_result(ledger, row)["future_base"] is None


def test_ticks_include_origin_and_maximum_without_pseudocount():
    for limit in [0.000025, 0.5, 1.5, 12, 2500, 1.5e6]:
        for root in (False, True):
            ticks = tf.tick_values(limit, root)
            assert ticks[0] == 0 and np.all(np.diff(ticks) > 0)
            assert ticks[-1] >= limit * (1 - 1e-12)


def test_forecast_axis_covers_all_positive_values_and_keeps_real_zeros_linear():
    limits, ticks = tf.forecast_log_axis([0.213, 1.8, 113.337])
    assert limits[0] < 0.213 < 113.337 < limits[1]
    np.testing.assert_allclose(ticks, [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
    limits, ticks = tf.forecast_log_axis([0.7, 0.7])
    assert limits[0] < 0.7 < limits[1] and len(ticks) >= 2
    assert tf.forecast_log_axis([1, 0, 10]) is None
    assert tf.forecast_log_axis([]) is None
