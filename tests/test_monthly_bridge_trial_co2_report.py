from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_trial_co2_report as r


def groups_fixture():
    return dict(
        long=[f"long-{i}" for i in range(8)], short=[r.trial.LONG_DIAGNOSTIC, *(f"short-{i}" for i in range(11))]
    )


def station_fixture(groups):
    rows = []
    for group, sites in groups.items():
        for name, seed, backend, factor, channel, site in product(
            ("high20", "blend20"), r.SEEDS, r.BACKENDS, r.FACTORS, r.OBS, sites
        ):
            good = len(sites) // 2 + int(factor == "1.2")
            response = (1.0 if name == "blend20" and sites.index(site) < good else 3.0) if factor != "1.0" else None
            rows.append(
                dict(
                    group=group,
                    kind=name,
                    seed=seed,
                    backend=backend,
                    factor=factor,
                    channel=channel,
                    unit="test",
                    site=site,
                    teacher_status="admitted",
                    zero_control=True,
                    physical_status="admitted",
                    model_status="ok",
                    base_model_status="ok",
                    physical_verified=True,
                    physical_change=1.0 if factor != "1.0" else None,
                    zero_mae=2.0 if factor != "1.0" else None,
                    threshold=0.1,
                    absolute_mae=3.0,
                    response_mae=response,
                    training_years=24 if group == "long" or site == r.trial.LONG_DIAGNOSTIC else 6,
                )
            )
    return rows


def test_primary_and_secondary_two_group_separate_gates():
    stations = station_fixture(groups_fixture())
    comparisons = (("blend20", "high20"), ("blend20", "zero"), ("high20", "zero"))
    pairs = r.pair_sites(stations, comparisons)
    summaries = r.b23.pair_summary(pairs)
    gates, stable, combined = r.gates(summaries, comparisons)
    row = next(x for x in combined if x["comparison"] == "blend20_vs_high20" and x["factor"] == "1.2")
    assert row["stable"] and row["primary"] and row["long_stable"] and row["short_stable"]
    lower = next(x for x in combined if x["comparison"] == "blend20_vs_high20" and x["factor"] == "1.1")
    assert not lower["stable"] and not lower["primary"]
    zero = next(
        x
        for x in pairs
        if x["comparison"] == "blend20_vs_zero"
        and x["site"] == r.trial.LONG_DIAGNOSTIC
        and x["factor"] == "1.2"
        and x["metric"] == "response_mae"
    )
    assert zero["before"] == 2.0 and zero["baseline_training_years"] is None
    assert zero["candidate_training_years"] == 24 and zero["diagnostic_years"] == 6
    assert len(stable) == len(comparisons) * 2 * 2
    assert len(gates) == len(stable) * 4


def test_missing_strict_entry_is_not_replaced_by_signed_success():
    stations = station_fixture(groups_fixture())
    row = next(
        x
        for x in stations
        if (x["kind"], x["seed"], x["backend"], x["group"], x["factor"], x["channel"])
        == ("blend20", 43, "strict", "long", "1.2", "GPP")
    )
    row["response_mae"] = None
    row["model_status"] = "failed"
    comparisons = (("blend20", "high20"),)
    pairs = r.pair_sites(stations, comparisons)
    gate, stable, combined = r.gates(r.b23.pair_summary(pairs), comparisons)
    failed = next(
        x for x in gate if (x["seed"], x["backend"], x["group"], x["factor"]) == (43, "strict", "long", "1.2")
    )
    assert failed["GPP_common"] == 7 and not failed["passed"]
    result = next(x for x in stable if x["group"] == "long" and x["factor"] == "1.2")
    assert result["signed_seeds_passed"] == 2 and result["strict_seeds_passed"] == 1 and not result["stable"]
    assert not next(x for x in combined if x["factor"] == "1.2")["stable"]


def test_physical_response_disagreement_is_rejected():
    stations = station_fixture(groups_fixture())
    row = next(x for x in stations if x["kind"] == "blend20" and x["factor"] == "1.2")
    row["physical_change"] = 8.0
    with pytest.raises(ValueError, match="same physical response"):
        r.pair_sites(stations, (("blend20", "high20"),))


def test_legacy_table_parser_preserves_factors_undefineds_and_flags():
    row = r.parse(
        dict(
            kind="joint",
            factor="1.0",
            seed="43",
            zero_control="True",
            physical_verified="False",
            physical_change="",
            threshold="0.2",
            informative_years="0",
            model_reason="native failure",
        )
    )
    assert row == dict(
        kind="joint",
        factor="1.0",
        seed=43,
        zero_control=True,
        physical_verified=False,
        physical_change=None,
        threshold=0.2,
        informative_years=0,
        model_reason="native failure",
    )
    with pytest.raises(ValueError, match="boolean table"):
        r.parse(dict(zero_control="unexpected"))


def test_legacy_table_grid_checks_all_120_attempts_per_model_seed():
    groups = groups_fixture()
    names = ("joint", "enrich")
    expected = r.expected_grid(groups, names)
    keys = dict(attempts=r.ATTEMPT_KEYS, stations=(*r.SITE_KEYS, "site"), annual=(*r.SITE_KEYS, "site", "year"))
    rows = {name: [dict(zip(keys[name], row, strict=True)) for row in expected[name]] for name in r.OLD_TABLES}
    result = r.validate_tables(rows, groups, names)
    assert len(result["attempts"]) == 480 and len(result["stations"]) == 2880 and len(result["annual"]) == 17280
    rows["attempts"].pop()
    with pytest.raises(ValueError, match="planned CO2 table grid"):
        r.validate_tables(rows, groups, names)


def test_legacy_model_uses_sealed_readback_rows_without_forecasting(monkeypatch, tmp_path):
    groups = groups_fixture()
    site = r.trial.LONG_DIAGNOSTIC
    years = dict.fromkeys(groups["short"], 6) | dict.fromkeys(groups["long"], 24)
    meta = dict(completed=232, contract=dict(years=years))
    ck = dict(step=232, report="fit")
    proof = dict(path="legacy", fit_path=str(tmp_path), fit=ck)
    ctx = dict(groups=groups, data=SimpleNamespace(extended=groups["long"]))
    attempt = dict(status="ok", daily="daily", final="end")
    item = dict(
        group="short",
        teacher=dict(status="admitted"),
        zero_control=True,
        reference={"1.0": dict(status="admitted", daily="truth")},
        attempts={"1.0": {"strict": attempt}},
    )
    old_record = dict(evidence={"joint": {"43": proof}})
    rows = {
        "annual": [dict(kind="joint", seed=43, site=site)],
        "stations": [dict(kind="joint", seed=43, site=site)],
        "attempts": [
            dict(
                kind="joint",
                seed=43,
                site=site,
                factor="1.0",
                backend="strict",
                group="short",
                teacher_status="admitted",
                zero_control=True,
                physical_status="admitted",
                model_status="ok",
                base_model_status="ok",
                daily="daily",
                final="end",
                target="truth",
            )
        ],
    }
    monkeypatch.setattr(r.b23, "load_model", lambda *args: (dict(sites={site: item}), proof))
    monkeypatch.setattr(r.trial, "accepted_model", lambda *args: (Path(tmp_path), meta, ck, {"accepted": True}))
    monkeypatch.setattr(
        r.b23, "read_site", lambda *args: pytest.fail("legacy trajectories must not be re-read or recalculated")
    )
    selected, evidence, _ = r.legacy_model(tmp_path, "joint", 43, {}, ctx, (old_record, rows, {}))
    assert selected["annual"][0]["training_years"] == 6 and selected["annual"][0]["diagnostic_years"] == 6
    assert not selected["stations"][0]["changed_co2_training"] and evidence["trial_proof"] == {"accepted": True}
