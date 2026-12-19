"""Daily audit retains signed flux errors and root/supply switches."""

import csv

import numpy as np
import pytest

from research.monthly_coarse_graining.margin_audit import _daily, check_conditional_csv, file_sha


def test_daily_switches_signed_totals_and_cumulative():
    n = 2
    shape = (n, 48)
    base = {
        k: np.zeros(shape)
        for k in ("bare", "wet", "transpir", "gpp", "drain", "runoff", "swdown", "humrel", "under", "tmcint")
    }
    base.update(istp=np.arange(1, 97).reshape(shape), roots=np.zeros((*shape, 11)), final_mc=np.zeros((*shape, 11)))
    base["swdown"][:] = 1
    base["humrel"][:] = 0.3
    alt = {k: v.copy() for k, v in base.items()}
    alt["bare"][0, :2] = (1, -0.5)
    alt["bare"][1, 0] = -0.25
    alt["humrel"][1, 0] = 0
    alt["roots"][1, -1, 1] = 1
    alt["under"][1, 0] = 1
    alt["tmcint"][1, -1] = -3
    keys = ("GPP", "NPP", "resp_maint", "resp_growth", "AGB", "BGB", "biomass")
    original = [{k: 0 for k in keys} for _ in range(n)]
    learned = [dict(row) for row in original]
    learned[1]["NPP"] = 2
    result = _daily(base, alt, original, learned, "109", "P")
    assert result[0]["bare_gap"] == pytest.approx(0.5)
    assert result[1]["bare_cumulative_gap"] == pytest.approx(0.25)
    assert result[1]["missed_light_steps"] == 1
    assert result[1]["wrong_root_end"] == result[1]["under_steps"] == 1
    assert result[1]["end_storage_gap_mm"] == -3 and result[1]["NPP_gap"] == 2


def test_file_sha_reads_actual_bytes(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    assert file_sha(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_conditional_csv_checks_all_seeds_and_medians(tmp_path):
    trials = {}
    rows = []
    for seed in (17, 41, 83):
        for group, value in zip("CPR", (1.0, 2.0, 4.0), strict=True):
            key = f"feedback_{seed}_{group}"
            trials[key] = {
                "109": {
                    p: {"days": d, "mc_rmse": value}
                    for p, d in (("fit", 84), ("rewet", 17), ("later", 264), ("full", 365))
                },
                "359": {"full": {"days": 7, "mc_rmse": value}},
            }
            for site, periods in trials[key].items():
                for period, data in periods.items():
                    rows.append(dict(trial=key, site=site, period=period, status="scored", **data))
    pairs = [
        dict(group=f"{group}-C", site=site, period=period, seed=seed, status="scored", mc_rmse=gap)
        for group, gap in (("P", 1), ("R", 3))
        for site, periods in (("109", ("fit", "rewet", "later", "full")), ("359", ("full",)))
        for period in periods
        for seed in (17, 41, 83, "median")
    ]
    for name, data in (("trials.csv", rows), ("paired.csv", pairs)):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    check_conditional_csv(tmp_path, trials)
    pairs[-1]["mc_rmse"] = 99
    with (tmp_path / "paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    with pytest.raises(ValueError, match="conditional pair"):
        check_conditional_csv(tmp_path, trials)
