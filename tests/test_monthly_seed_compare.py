import pytest

from research.monthly_coarse_graining import seed_compare as compare

DEV = tuple(f"d{i}" for i in range(7))
FUTURE = tuple(f"t{i}" for i in range(8))


def models(tasks=("expanded",)):
    return {
        (family, task, seed): {
            backend: dict(
                planned=8,
                by_site={s: dict(A=1.0, B=1.0, D=1.0) for s in DEV},
                future=dict.fromkeys(FUTURE, 1.0),
            )
            for backend in compare.analysis.BACKENDS
        }
        for family in compare.FAMILIES
        for task in tasks
        for seed in compare.SEEDS
    }


def pair(tables, metric, seed, contrast="m96_minus_m48_expanded", backend="strict"):
    return next(
        r
        for r in tables["repeat_pairs"]
        if (r["contrast"], r["backend"], r["metric"], r["seed"]) == (contrast, backend, metric, seed)
    )


def robust(tables, metric, contrast="m96_minus_m48_expanded", backend="strict"):
    return next(
        r for r in tables["repeat_robust"] if (r["contrast"], r["backend"], r["metric"]) == (contrast, backend, metric)
    )


def station(tables, site, metric, seed, contrast="m96_minus_m48_expanded", backend="strict"):
    return next(
        r
        for r in tables["repeat_sites"]
        if (r["contrast"], r["backend"], r["site"], r["metric"], r["seed"]) == (contrast, backend, site, metric, seed)
    )


def test_original_judgment_and_seed_mixing_with_missing_sites():
    data = models()
    for seed, d in ((17, 0.8), (43, 1.2), (71, 0.9)):
        info = data["m96", "expanded", seed]["strict"]
        for site in info["by_site"]:
            info["by_site"][site] = dict(A=0.9, B=0.9, D=d)
        if seed == 71:
            del info["by_site"]["d0"]
            del info["future"]["t0"]
        if seed == 17:
            info["future"] = dict.fromkeys(FUTURE, 1.5)
    for seed in compare.SEEDS:
        for site in DEV:
            data["timescale", "expanded", seed]["strict"]["by_site"][site] = dict(A=0.9, B=0.9, D=0.8)
    tables = compare.tables(data)
    a = pair(tables, "D", 17)
    assert a["dev_eligible"] and a["n"] == 7 and a["improved"] == 7
    assert a["delta_mean"] == pytest.approx(-0.2)
    # Future prediction worsens but is not part of the original development rule.
    assert pair(tables, "T", 17)["dev_eligible"]
    assert pair(tables, "T", 17)["worse"] == 8
    assert pair(tables, "D", 43)["dev_eligible"] is False
    c = pair(tables, "D", 71)
    assert c["n"] == 6 and c["before_available"] == 7 and c["after_available"] == 6
    assert c["dev_eligible"] is False and c["dev_complete"] is False and c["lost"] == 1

    aggregate = pair(tables, "D", None)
    assert aggregate["aggregation"] == "three_seed_site_mean"
    assert aggregate["n"] == 6 and aggregate["dev_eligible"] is None
    assert aggregate["delta_mean"] == pytest.approx((0.8 + 1.2 + 0.9) / 3 - 1)
    missing = station(tables, "d0", "D", None)
    assert missing["status"] == "reference_only"
    assert missing["before_seed_count"] == 3 and missing["after_seed_count"] == 2
    assert missing["delta"] is None and missing["after"] is None

    report = robust(tables, "D")
    assert report["complete_seeds"] == 2 and report["missing_seeds"] == 0
    assert report["direction_flip"] and not report["all_three_direction_consistent"]
    assert report["dev_favorable_count"] == 1 and report["dev_decision_flip_complete"]
    assert not report["dev_all_three_favorable"]
    assert report["delta_min"] == pytest.approx(-0.2) and report["delta_max"] == pytest.approx(0.2)
    assert robust(tables, "D", "timescale_minus_m48_expanded")["dev_all_three_favorable"]


def test_station_first_means_are_not_the_mean_of_partial_seed_scores():
    data = models()
    for s in DEV:
        for seed in compare.SEEDS:
            data["attention", "expanded", seed]["strict"]["by_site"][s]["D"] = 0.8
    data["attention", "expanded", 17]["strict"]["by_site"]["d0"]["D"] = 5.0
    del data["attention", "expanded", 43]["strict"]["by_site"]["d0"]
    del data["attention", "expanded", 71]["strict"]["by_site"]["d0"]
    tables = compare.tables(data)
    contrast = "attention_minus_m48_expanded"
    deltas = [pair(tables, "D", seed, contrast)["delta_mean"] for seed in compare.SEEDS]
    average = pair(tables, "D", None, contrast)
    assert average["delta_mean"] == pytest.approx(-0.2)
    assert average["delta_mean"] != pytest.approx(sum(deltas) / 3)


def test_leave_one_station_flip_and_site_values_use_window_analysis():
    data = models()
    info = data["m96", "expanded", 17]["strict"]["by_site"]
    for k in DEV:
        info[k]["D"] = 1.1
    info["d0"]["D"] = 0.0
    tables = compare.tables(data)
    summary = pair(tables, "D", 17)
    assert summary["delta_mean"] < 0 and summary["unstable"]
    assert summary["loo_flip_count"] == 1 and summary["dev_unstable"]
    assert summary["dev_D_majority"] is False
    row = station(tables, "d0", "D", 17)
    assert row["before"] == 1 and row["after"] == 0 and row["delta"] == -1
    assert row["leave_one_out_delta"] == pytest.approx(0.1)
    assert robust(tables, "D")["loo_unstable_seeds"] == 1


def test_density_comparisons_grid_and_plain_table_fields():
    data = models(("core29", "expanded"))
    for seed in compare.SEEDS:
        for s in DEV:
            data["m96", "core29", seed]["signed"]["by_site"][s]["A"] = 2.0
    tables = compare.tables(data)
    summary = pair(tables, "A", 17, "m96_expanded_minus_core29", "signed")
    assert summary["reference_task"] == "core29" and summary["candidate_task"] == "expanded"
    assert summary["reference_family"] == summary["candidate_family"] == "m96"
    assert summary["delta_mean"] == -1.0
    assert len(tables["repeat_pairs"]) == 10 * 2 * 4 * 4
    assert len(tables["repeat_robust"]) == 10 * 2 * 4
    for rows in tables.values():
        assert rows
        assert all(tuple(row) == tuple(rows[0]) for row in rows)
        assert all(v is None or isinstance(v, (str, int, float, bool)) for row in rows for v in row.values())


def test_missing_grid_and_changed_site_domain_are_rejected():
    data = models()
    del data["m96", "expanded", 43]
    with pytest.raises(ValueError, match="model grid"):
        compare.tables(data)
    data = models(("core29",))
    with pytest.raises(ValueError, match="task grid"):
        compare.tables(data)
    data = models()
    del data["m48", "expanded", 17]["signed"]
    with pytest.raises(ValueError, match="backend grid"):
        compare.tables(data)
    data = models()
    info = data["m96", "expanded", 71]["strict"]
    info["by_site"]["replacement"] = info["by_site"].pop("d0")
    with pytest.raises(ValueError, match="changed reference"):
        compare.tables(data)
    data = models()
    info = data["m96", "expanded", 71]["strict"]
    info["future"]["t0"] = float("nan")
    with pytest.raises(ValueError, match="invalid station"):
        compare.tables(data)


def test_all_failed_still_produces_three_nonempty_tables():
    data = models()
    for info in (item for backends in data.values() for item in backends.values()):
        info["by_site"] = {}
        info["future"] = {}
    tables = compare.tables(data)
    assert all(tables.values())
    assert all(r["n"] == 0 and r["delta_mean"] is None for r in tables["repeat_pairs"])
    assert all(r["dev_eligible"] in (False, None) for r in tables["repeat_pairs"])
    assert all(r["site"] is None and r["status"] == "no_reported_sites" for r in tables["repeat_sites"])
    summary = robust(tables, "T")
    assert summary["missing_seeds"] == 3 and summary["delta_min"] is None
    assert not summary["dev_all_three_favorable"]
