import pytest

from research.monthly_coarse_graining import batch_compare as compare

DEV = tuple(f"d{i}" for i in range(7))
MAIN = tuple(f"t{i}" for i in range(8))


def models():
    return {
        key: {metric: dict.fromkeys(DEV if metric in compare.DEV_METRICS else MAIN, 1.0) for metric in compare.METRICS}
        for key in compare.model_grid()
    }


def row(tables, table, metric, *, seed=17, experiment="A5", task="expanded", backend="strict", site=None):
    return next(
        r
        for r in tables[table]
        if r["family"] == "m48"
        and r["experiment"] == experiment
        and r["task"] == task
        and r["backend"] == backend
        and r["metric"] == metric
        and (table == "robust" or r["seed"] == seed)
        and (table != "sites" or r["site"] == site)
    )


def test_registered_baselines_new_evidence_and_separate_decisions():
    data = models()
    for seed, d, t in ((17, 0.8, 1.2), (43, 0.7, 0.4), (71, 1.2, 0.3)):
        extended = data["m48", "expanded", seed, "extended", "strict"]
        extended["D"] = dict.fromkeys(DEV, d)
        extended["T"] = dict.fromkeys(MAIN, t)
        extended["AGB"] = dict.fromkeys(MAIN, 0.5)
        data["m48", "expanded", seed, "more", "strict"]["D"] = dict.fromkeys(DEV, 2.0)
    result = compare.tables(data, development=DEV, main=MAIN)
    first = row(result, "pairs", "D")
    assert first["reference_mode"] == "short" and first["candidate_mode"] == "extended"
    assert first["before_mean"] == 1.0 and first["after_mean"] == pytest.approx(0.8)
    assert first["relative_pct"] == pytest.approx(-20)
    assert first["dev_eligible"] and not first["time_eligible"] and not first["joint_eligible"]
    assert first["evidence"] == "prior"
    new = row(result, "pairs", "T", seed=43)
    assert new["dev_eligible"] and new["time_eligible"] and new["joint_eligible"]
    assert new["evidence"] == "new"
    assert row(result, "pairs", "D", seed=71)["joint_eligible"] is False
    assert row(result, "pairs", "D", backend="signed")["dev_eligible"] is False
    more = row(result, "pairs", "D", experiment="A2")
    assert more["evidence"] == "new" and more["after_mean"] == 2.0
    assert more["relative_pct"] == 100.0
    stock = row(result, "pairs", "AGB")
    assert stock["unit"] == "Mg dry matter ha-1" and stock["delta_mean"] == -0.5 and stock["relative_pct"] == -50
    robust = row(result, "robust", "D")
    assert robust["dev_prior17_eligible"] and not robust["time_prior17_eligible"]
    assert robust["new_seeds_expected"] == robust["time_new_complete_seeds"] == 2
    assert robust["dev_new_favorable_count"] == robust["joint_new_favorable_count"] == 1
    assert robust["time_all_new_favorable"] and not robust["time_all_three_favorable"]
    assert robust["negative_seeds"] == 2 and robust["positive_seeds"] == 1 and robust["direction_flip"]
    assert row(result, "robust", "D", experiment="A2")["new_seeds_expected"] == 3


def test_missing_site_and_site_first_three_seed_mean():
    data = models()
    for seed in compare.SEEDS:
        info = data["m48", "expanded", seed, "extended", "strict"]
        info["D"] = dict.fromkeys(DEV, 0.5)
        info["T"] = dict.fromkeys(MAIN, 0.5)
    data["m48", "expanded", 17, "extended", "strict"]["D"]["d0"] = 10.0
    for seed in (43, 71):
        del data["m48", "expanded", seed, "extended", "strict"]["D"]["d0"]
    del data["m48", "expanded", 43, "extended", "strict"]["A"]["d1"]
    del data["m48", "expanded", 71, "extended", "strict"]["T"]["t0"]
    for info in data.values():
        info["B"].pop("d6")
    tables = compare.tables(data, development=DEV, main=MAIN)
    partial = row(tables, "pairs", "D", seed=43)
    assert partial["expected"] == 7 and partial["n"] == partial["after_available"] == 6 and partial["lost"] == 1
    assert not partial["dev_complete"] and not partial["dev_eligible"]
    b = row(tables, "pairs", "B", seed=17)
    assert b["expected"] == b["known_sites"] == 7 and b["n"] == 6
    missing = row(tables, "sites", "B", seed=17, site="d6")
    assert missing["status"] == "missing_both" and missing["delta"] is None
    t = row(tables, "pairs", "T", seed=71)
    assert t["n"] == 7 and t["time_T_majority"] and not t["time_complete"] and not t["joint_eligible"]
    aggregate = row(tables, "pairs", "D", seed=None)
    assert aggregate["aggregation"] == "three_seed_site_mean" and aggregate["n"] == 6
    assert aggregate["delta_mean"] == -0.5
    assert aggregate["dev_eligible"] is aggregate["time_eligible"] is aggregate["joint_eligible"] is None
    omitted = row(tables, "sites", "D", seed=None, site="d0")
    assert omitted["before_seed_count"] == 3 and omitted["after_seed_count"] == 1
    assert omitted["status"] == "reference_only" and omitted["delta"] is None


def test_majorities_protection_leave_one_out_and_zero_baseline():
    data = models()
    short = data["m48", "core29", 17, "short", "strict"]
    more = data["m48", "core29", 17, "more", "strict"]
    more["D"] = dict.fromkeys(DEV, 1.1)
    more["D"]["d0"] = 0.0
    more["T"] = dict.fromkeys(MAIN, 0.2)
    more["A"] = dict.fromkeys(DEV, 1.1)
    short["BGB"] = dict.fromkeys(MAIN, 0.0)
    tables = compare.tables(data, development=DEV, main=MAIN)
    select = dict(experiment="A2", task="core29")
    pair = row(tables, "pairs", "D", **select)
    assert pair["dev_D_lower"] and not pair["dev_D_majority"] and not pair["dev_A_protected"]
    assert pair["dev_unstable"] and pair["loo_flip_count"] == 1
    assert pair["time_eligible"] and not pair["joint_eligible"]
    station = row(tables, "sites", "D", site="d0", **select)
    assert station["delta"] == -1.0 and station["leave_one_out_delta"] == pytest.approx(0.1)
    stock = row(tables, "pairs", "BGB", **select)
    assert stock["delta_mean"] == 1.0 and stock["relative_pct"] is None


def test_full_grid_and_output_rows_are_flat_and_stable():
    data = models()
    assert len(data) == 120
    result = compare.tables(data, development=DEV, main=MAIN)
    assert len(result["pairs"]) == 24 * 6 * 4
    assert len(result["sites"]) == 24 * 4 * (3 * 7 + 3 * 8)
    assert len(result["robust"]) == 24 * 6
    for rows in result.values():
        assert all(tuple(r) == tuple(rows[0]) for r in rows)
        assert all(v is None or isinstance(v, (str, int, float, bool)) for r in rows for v in r.values())


def test_invalid_keys_values_or_station_domain_are_rejected():
    data = models()
    key = "m48", "expanded", 17, "more", "strict"
    del data[key]
    with pytest.raises(ValueError, match="model grid"):
        compare.tables(data)
    data = models()
    del data[key]["AGB"]
    with pytest.raises(ValueError, match="metric grid"):
        compare.tables(data)
    data = models()
    for bad in (float("nan"), float("inf"), -1.0):
        data[key]["AGB"][MAIN[0]] = bad
        with pytest.raises(ValueError, match="invalid station"):
            compare.tables(data)
    data = models()
    data[key]["D"]["replacement"] = data[key]["D"].pop(DEV[0])
    with pytest.raises(ValueError, match="changed reference"):
        compare.tables(data)
    with pytest.raises(ValueError, match="registered station"):
        compare.tables(models(), main=MAIN[:-1])


def test_all_failed_retains_registered_stations_and_no_decision():
    data = {k: {m: {} for m in compare.METRICS} for k in compare.model_grid()}
    result = compare.tables(data, development=DEV, main=MAIN)
    assert all(r["n"] == 0 and r["delta_mean"] is None for r in result["pairs"])
    assert all(r["joint_eligible"] in (False, None) for r in result["pairs"])
    assert all(r["status"] == "missing_both" for r in result["sites"])
    assert row(result, "robust", "T")["new_seeds_expected"] == 2
    assert row(result, "robust", "T")["missing_seeds"] == 3
    assert not row(result, "robust", "T")["time_all_new_favorable"]
    unknown = compare.tables(data)
    assert all(r["site"] is None and r["status"] == "no_reported_sites" for r in unknown["sites"])
