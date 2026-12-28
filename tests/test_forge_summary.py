"""D10 aggregation tests with no model, drive or GPU dependencies."""

import numpy as np
import pytest

from research.monthly_coarse_graining import forge_figure as figure
from research.monthly_coarse_graining import forge_summary as summary
from research.monthly_coarse_graining import forge_timing as timing


def test_annual_cost_counts_real_tail_and_real_interval():
    rows = [
        dict(task=task, stage=stage, batch=n, cpu_hot_s=t, gpu_hot_s=t + 1)
        for task, stage, n, t in (
            ("segment", "P", 3, 100),
            ("interval", "P", 3, 1),
            ("interval", "P", 8, 2),
            ("interval", "J", 3, 3),
            ("interval", "J", 4, 4),
        )
    ]
    assert timing.estimate(rows, "P", 363, 8) == dict(cpu_hot_s=50 * (45 * 2 + 1), gpu_hot_s=50 * (45 * 3 + 2))
    assert timing.estimate(rows, "J", 363, 4) == dict(cpu_hot_s=90 * 4 + 3, gpu_hot_s=90 * 5 + 4)
    assert timing.estimate(rows, "J", 8, 4)["cpu_hot_s"] == 8
    with pytest.raises(ValueError, match="untimed shape"):
        timing.estimate(rows, "J", 362, 4)


def test_reject_unstable_repetitions():
    ok = dict(pass_1e8=True)
    record = dict(
        warm=[dict(wall_s=n, pack_s=0.1, transfer_s=0.2) for n in (2, 4, 1)],
        stability=[ok, ok, ok],
        first=dict(wall_s=10),
        runtime=dict(cpus=[2]),
        median_s=2,
        read_s=12,
        hot=dict(peak_mib=300),
    )
    checked = timing.timing(record, True)
    assert checked["hot_s"] == 2
    assert checked["read_s"] == 12
    record["stability"][1] = dict(pass_1e8=False)
    with pytest.raises(ValueError, match="unstable update"):
        timing.timing(record, True)


def test_annual_mean_over_sites_and_five_year_window():
    physical = np.zeros((2, 50, 6))
    simulated = physical.copy()
    simulated[0, :, 0] = np.arange(1, 51)
    simulated[1, :, 0] = -2 * np.arange(1, 51)
    simulated[1, :, 1] = 3
    rows = list(summary.years(physical, simulated))
    assert len(rows) == 50 and rows[-1]["year"] == 2010
    assert rows[-1]["mae_AGB"] == 75 and rows[-1]["bias_AGB"] == -25
    assert "net5_mae_AGB" not in rows[3]
    assert rows[4]["net5_mae_AGB"] == rows[49]["net5_mae_AGB"] == 7.5
    assert rows[4]["net5_mae_BGB"] == 1.5 and rows[5]["net5_mae_BGB"] == 0
    assert sum("net5_mae_BGB" in x for x in rows) == 46
    with pytest.raises(ValueError, match="development axes"):
        list(summary.years(physical[:1], simulated))


def test_gain_figure_pairs_by_name_and_rejects_missing_sites():
    annual, stations = [], []
    for i, name in enumerate(figure.ENDPOINTS):
        meta = dict(reference="compact", mode="strict", model=name)
        annual.extend(
            dict(**meta, year=y, common="2", scope="D10", mae_AGB="3", mae_BGB="1") for y in range(1961, 2011)
        )
        for site in ("a", "b") if i % 2 else ("b", "a"):
            stations.append(
                dict(**meta, site=site, common_D10="1", late_net_abs_AGB=str(int(site == "b")), late_net_abs_BGB="1")
            )
    ids, _, gain = figure.matched(annual, stations, "compact", "strict")
    assert ids == ["a", "b"]
    np.testing.assert_array_equal(gain["intraday-J"], gain["m96-J"])
    stations[-1]["site"] = "c"
    with pytest.raises(ValueError, match="unpaired predictions"):
        figure.matched(annual, stations, "compact", "strict")
