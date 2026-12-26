"""D6 readout controls. Synthetic arrays only."""

import csv

import numpy as np
import pytest

from research.monthly_coarse_graining import expand_results as result


def test_first_temperature_crossing_is_not_the_coldest_interval():
    from research.monthly_coarse_graining import expand_cold

    profiles = np.full((48, 1, 32, 2), 280.0)
    profiles[12, 0, 2, 1] = 274.0
    profiles[14, 0, 0, 1] = 267.0
    event = expand_cold.interval(59, profiles, profiles[0], 274.0)
    assert (event["date"], event["interval"], event["minimum_K"]) == ("1962-03-01", 13, 274.0)
    assert event["clock"] == 424 * 48 + 13
    assert event["affected"] == [dict(level=3, pft=14, K=274.0)]
    profiles[10, 0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        expand_cold.interval(59, profiles, profiles[0], 274.0)


def test_growth_is_not_a_terminal_bias():
    ref = np.column_stack([np.arange(1, 51), np.arange(2, 102, 2)])
    pred = ref.copy()
    pred[34] = [40, 60]
    pred[35:] += (5, -1)
    out = result.windows(ref, pred)
    assert out["full"]["net_change_abs"].tolist() == [5, 1]
    assert out["late"]["net_change_reference"].tolist() == [15, 30]
    assert out["late"]["net_change_prediction"].tolist() == [15, 39]
    assert out["late"]["net_change_abs"].tolist() == [0, 9]
    assert out["late"]["bias"].tolist() == [5, -1]
    assert out["early"]["net_change_abs"].tolist() == [5, 10]
    with pytest.raises(ValueError, match="50 finite"):
        result.windows(ref[:-1], pred[:-1])


def test_keep_rejection_and_unattempted_stations_in_denominator(tmp_path):
    rows = []
    daily = np.zeros((50, 6))
    for i in range(8):
        values, calls = {}, {}
        if i != 0:
            for mode in ("strict", "signed"):
                if i == 1 and mode == "strict":
                    calls[mode] = dict(status="failed", reason="checked failure")
                else:
                    calls[mode] = dict(status="ok")
                    values[mode] = daily + i
        rows.extend(result.scores(str(i), "new" if i < 6 else "old", daily, values, calls))
    with pytest.raises(ValueError, match="denominator"):
        list(result.aggregate(rows[1:]))
    grouped = list(result.aggregate(rows))
    assert len(grouped) == 12
    strict, signed = [r for r in grouped if r["span"] == "full" and r["cohort"] == "new"]
    assert (strict["registered"], strict["attempted"], strict["success"]) == (6, 5, 4)
    assert signed["success"] == 5
    assert strict["mae_AGB"] == 3.5 and signed["mae_BGB"] == 3
    assert result.write(tmp_path, "TEST", rows)["rows"] == 48
    with (tmp_path / "EXPAND_TEST.tsv").open(encoding="utf8") as f:
        table = list(csv.DictReader(f, delimiter="\t"))
    assert all(r["mae_BGB"] == "" for r in table if r["status"] != "ok")
    with pytest.raises(FileExistsError):
        result.write(tmp_path, "TEST", rows)


def test_missing_arm_is_not_graded_as_a_match():
    params = [4.0, 3.0, 2.0, 1.0]
    planned = ("base", "vcmax25_minus")
    record = dict(
        params=params,
        annual=np.zeros((50, 6)),
        closure={},
        signed=dict(
            days=18250,
            passed=True,
            counts={},
            totals={},
            minimum_gpp=0,
            minimum_root=0,
            max_abs={"live": 0},
            first={"negative_root": None},
        ),
    )
    ledger = dict(available=["base"], planned=planned, arms=dict(base=record), columns=list(result.score.CARBON))
    weather = dict(paper=dict(arjv=3.7, parameter_readback=params))
    base, absent = result.arm_rows("local", planned, weather, ledger, False)
    assert base["native_test"] == "fail" and base["compact"] == "pass"
    assert absent["compact"] == "absent" and absent["native_test"] == "untested"
    assert "AGB_2010" not in absent and absent["vcmax25"] == 3.6


def test_no_primary_score_cannot_be_replaced_with_a_supplement(tmp_path):
    stock = np.zeros((50, 6))
    primary, extra = [], []
    for i in range(8):
        field = (str(i), "new" if i < 6 else "old", stock)
        primary.extend(result.scores(*field, {}, {}))
        forecasts = {"strict": stock + 1, "signed": stock + 2} if i == 0 else {}
        calls = {m: dict(status="ok") for m in forecasts}
        extra.extend(result.scores(*field, forecasts, calls, supplement=True))
    assert {r["status"] for r in primary} == {"not_admitted"}
    assert {r["status"] for r in extra} == {"outside_supplement", "ok"}
    empty = list(result.aggregate(primary))
    assert all(r["attempted"] == r["success"] == 0 for r in empty)
    result.write(tmp_path, "GROUPS", empty)
    assert not any(row.endswith(b"\t") for row in (tmp_path / "EXPAND_GROUPS.tsv").read_bytes().splitlines())
    with (tmp_path / "EXPAND_GROUPS.tsv").open(encoding="utf8") as f:
        assert all(r["mae_AGB"] == r["net_change_abs_BGB"] == "" for r in csv.DictReader(f, delimiter="\t"))
    for r in result.aggregate(extra):
        assert r["attempted"] == r["success"] == int(r["cohort"] == "new")
        if r["success"]:
            assert r["mae_BGB"] == (1 if r["mode"] == "strict" else 2)
    with pytest.raises(ValueError, match="incomplete modes"):
        list(result.scores(*field, {}, {"strict": dict(status="ok")}))
    with pytest.raises(ValueError, match="missing stock"):
        list(result.scores(*field, {}, {m: dict(status="ok") for m in result.score.MODES}))


def test_an_annual_state_failure_is_not_overruled_by_carbon():
    days = np.zeros((18250, 10))
    records = {}
    detail = result.audit.ten(days[:365], days[:365])
    key = "column.fast.rstruct"
    for y in result.YEARS:
        bad = y == "1968"
        records[y] = dict(
            pin=y,
            native=[0, 0],
            compact=[0, 0],
            daily=detail,
            january=dict(beyond=0, failed={}),
            state=dict(beyond=int(bad), failed={key: {}} if bad else {}),
            passed=not bad,
        )
    stage = ("input", "labels", "physical", "native", "control")
    pins = {k: k for k in stage}
    series = result.hybrid_run.audit(days, 0)
    q = dict(
        through=2010,
        full=True,
        annual=records,
        compact_closure={},
        inputs=pins["input"],
        **pins,
        origin={"step1": dict(beyond=0), "day1": dict(beyond=0)},
        daily=result.audit.ten(days, days),
        native_carbon=series,
        compact_carbon=series,
        invalid_years=[1968],
        passed=False,
        native_match=False,
        max_abs_year_end=[0, 0],
        january=dict(beyond=0, peak_scaled=0),
        december=dict(beyond=1, peak_scaled=1.3, max_abs={key: 2e-8, "column.plant.carbon": 0}),
    )
    source = dict(
        pairs=q,
        native=dict(years={y: y for y in result.YEARS}),
        control=dict(passed=True, trace=dict(bits_different=0)),
    )
    outcome = result.paired(days, days, source, pins)
    assert not outcome["pair_ok"] and outcome["daily_ok"]
    assert outcome["bad_years"] == "1968" and outcome["state_fail"] == key
    q["passed"] = True
    with pytest.raises(ValueError, match="D5 admission"):
        result.paired(days, days, source, pins)


def test_reusable_list_is_nominal_only_and_independent_of_network_success():
    site = dict(site="S", usda=5, block="1/2", cohort="new", eligible=1, pair_ok=1)
    base = dict(
        site="S",
        arm="base",
        native_test="pass",
        compact="pass",
        evidence="paired_base",
        days=18250,
        arjv=4,
        **dict.fromkeys(result.labels.AXES, 1.0),
    )
    arms = [dict(base, arm="vcmax25_plus", native_test="untested", evidence="compact_only"), base]
    storage = [dict(site="S", batch="data-S-01", index="x", cache_pin="cache")]
    pins = {k: k for k in ("input", "native", "pairs", "ledger", "cache")}
    row = result.paired_base(site, arms, storage, pins)
    assert (row["arm"], row["last"], row["pairs_pin"], row["index"]) == ("base", 2010, "pairs", "x")
    with pytest.raises(ValueError, match="detached cache"):
        result.paired_base(site, arms, storage, dict(pins, cache="wrong"))
    with pytest.raises(ValueError, match="not an admitted"):
        result.paired_base(dict(site, eligible=0), arms, storage, pins)
    with pytest.raises(ValueError, match="not an admitted"):
        result.paired_base(site, [dict(base, native_test="untested")], storage, pins)
