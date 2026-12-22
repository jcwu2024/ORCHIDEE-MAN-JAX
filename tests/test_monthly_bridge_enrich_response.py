"""Synthetic B23 CO2-only input, annual metrics, raw readback and group gate tests."""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_enrich_response as forecast
from research.monthly_coarse_graining import bridge_enrich_response_report as report
from research.monthly_coarse_graining import daily_run
from research.monthly_coarse_graining.compact_run import OBS


def test_registered_groups_and_paths():
    all_sites = [f"s{i}" for i in range(58)]
    long, fit = all_sites[:8], all_sites[20:]
    teacher = {
        s: dict(
            site=s,
            role="fit" if s in fit else "diagnostic",
            group="fit" if s in fit else "long" if s in long else "short",
        )
        for s in all_sites
    }
    groups = forecast.group_rosters(all_sites, long, fit, teacher)
    assert groups["long"] == long and len(groups["short"]) == 12
    assert set(groups["short"]) == set(all_sites[8:20])
    assert forecast.protocol_digest() == forecast.PLAN_SHA
    assert forecast.forecast_path(forecast.ROOT, "joint", 43) == forecast.ROOT / forecast.BASE / "response/joint/43"
    assert report.report_path(forecast.ROOT) == forecast.ROOT / forecast.BASE / "response/report"
    with pytest.raises(ValueError):
        forecast.group_rosters(all_sites, long, [*fit[:-1], long[0]], teacher)


def test_only_co2_changes_from_identical_initial_condition():
    from research.monthly_coarse_graining import bridge_enrich_reference as teacher

    Air = namedtuple("Air", ("ccanopy", "temperature"))
    Days = namedtuple("Days", ("air", "met", "new_year", "end_clock"))
    Case = namedtuple("Case", ("site", "params", "state", "days"))
    cc = np.repeat(np.arange(318.0, 324.0), 365)
    cc = np.broadcast_to(cc[:, None], (2190, 48)).copy()
    clock = 35040 + 48 * np.arange(1, 2191)
    case = Case(
        SimpleNamespace(arjv=1.5),
        np.array([3.0, 4.0, 5.0, 6.0]),
        object(),
        Days(Air(cc, np.full_like(cc, 273.0)), np.zeros(2190), np.arange(2190) % 365 == 0, clock),
    )

    cases, configs = forecast.changed_cases(case, teacher.changed_days)
    assert tuple(cases) == forecast.FACTORS
    for key in forecast.FACTORS:
        assert cases[key].state is case.state and cases[key].site is case.site
        np.testing.assert_array_equal(cases[key].days.air.ccanopy, cc * float(key))
        np.testing.assert_array_equal(cases[key].days.air.temperature, case.days.air.temperature)
        np.testing.assert_array_equal(cases[key].params, case.params)
        np.testing.assert_array_equal(configs[key]["co2_annual_ppm"], np.arange(318.0, 324.0) * float(key))
    assert len({v["co2_sha"] for v in configs.values()}) == 3

    def wrong(days, factor):
        return teacher.changed_days(days, factor)._replace(air=Air(days.air.ccanopy * factor, days.air.temperature + 1))

    with pytest.raises(AssertionError):
        forecast.changed_cases(case, wrong)


def test_annual_flux_stock_absolute_errors_and_signed_response():
    base = np.ones((2190, 6))
    base[:, 2:4] = np.arange(1, 2191)[:, None]
    elevated = base.copy()
    elevated[:, 0] += 0.2
    elevated[:, 1] -= 0.0001
    elevated[:, 2] += 10.0
    raised = elevated + 2.0
    actual = {"1.0": base, "1.2": elevated}
    predicted = {"1.0": base + 2.0, "1.2": raised}
    metrics, arrays = forecast.scores(actual, predicted)
    np.testing.assert_array_equal(arrays["physical.annual.1.0"][:, 0], np.full(6, 365.0))
    np.testing.assert_array_equal(arrays["physical.annual.1.0"][:, 2], 365 * np.arange(1, 7))
    np.testing.assert_allclose(arrays["physical.response.1.2"][:, 0], 73)
    np.testing.assert_array_equal(arrays["physical.response.1.2"][:, 2], 10)
    gpp = metrics["1.2"]["GPP"]
    assert gpp["absolute_mae"] == pytest.approx(730)
    assert gpp["response_mae"] == pytest.approx(0.0)
    assert gpp["zero_mae"] == pytest.approx(73)
    assert gpp["correct_years"] == 6 and gpp["reversal_years"] == 0
    assert metrics["1.2"]["NPP"]["small_change_years"] == 6
    assert metrics["1.1"]["GPP"]["absolute_mae"] is None
    assert metrics["1.0"]["GPP"]["response_mae"] is None
    partial, _ = forecast.scores(actual, {"1.2": raised})
    assert partial["1.2"]["GPP"]["absolute_mae"] == pytest.approx(730)
    assert partial["1.2"]["GPP"]["response_mae"] is None
    assert partial["1.2"]["GPP"]["zero_mae"] == pytest.approx(73)
    opposite, _ = forecast.scores(actual, {"1.0": base, "1.2": 2 * base - elevated})
    assert opposite["1.2"]["GPP"]["reversal_years"] == 6


def station_grid(zero_failure=False):
    rows = []
    for group, count in forecast.GROUPS.items():
        for kind in forecast.KINDS:
            for seed in forecast.SEEDS:
                for backend in forecast.BACKENDS:
                    for factor in forecast.FACTORS:
                        for channel in OBS:
                            for i in range(count):
                                missing = (
                                    group == "short"
                                    and kind == "enrich"
                                    and seed == 71
                                    and backend == "signed"
                                    and factor == "1.1"
                                    and channel == "NPP"
                                    and i == 0
                                )
                                half = (
                                    group == "long"
                                    and kind == "enrich"
                                    and seed == 43
                                    and backend == "strict"
                                    and factor == "1.1"
                                    and channel == "GPP"
                                )
                                error = 6.0 if kind == "joint" else 4.0
                                if half:
                                    error = 0.5 if i < count // 2 else 7.0
                                verified = not (zero_failure and group == "short" and i == 1)
                                rows.append(
                                    dict(
                                        group=group,
                                        kind=kind,
                                        seed=seed,
                                        backend=backend,
                                        factor=factor,
                                        channel=channel,
                                        site=f"{group}-{i}",
                                        unit=forecast.UNITS[channel],
                                        physical_status="admitted",
                                        zero_control=verified,
                                        model_status="failed" if missing else "ok",
                                        base_model_status="ok",
                                        physical_verified=verified or factor == "1.0",
                                        physical_change=None if factor == "1.0" else 10.0,
                                        zero_mae=None if factor == "1.0" else 10.0,
                                        absolute_mae=None if missing else error,
                                        response_mae=None if missing or factor == "1.0" else error,
                                    )
                                )
    return rows


def select(rows, **key):
    return next(r for r in rows if all(r[k] == v for k, v in key.items()))


def test_same_site_pair_strict_majority_and_seed_entries():
    pairs = report.pair_summary(report.pair_sites(station_grid()))
    gate, stable = report.gates(pairs)
    assert len(stable) == 2 * 3 * 2
    selected = dict(comparison="enrich_vs_joint", factor="1.1", metric="response_mae")
    long = select(pairs, group="long", seed=43, backend="strict", channel="GPP", **selected)
    assert long["planned"] == long["common"] == 8 and long["improved"] == 4
    assert long["difference_mean"] < 0 and not long["passed"]
    short = select(pairs, group="short", seed=71, backend="signed", channel="NPP", **selected)
    assert short["planned"] == 12 and short["common"] == 11 and short["before_all_n"] == 12
    assert not short["passed"]
    assert not select(stable, group="long", comparison="enrich_vs_joint", factor="1.1")["stable"]
    assert not select(stable, group="short", comparison="enrich_vs_joint", factor="1.1")["stable"]
    for group in forecast.GROUPS:
        assert select(stable, group=group, comparison="enrich_vs_joint", factor="1.2")["stable"]
    assert select(stable, group="long", comparison="enrich_vs_zero", factor="1.1")["stable"]
    assert not select(gate, group="long", comparison="enrich_vs_joint", seed=43, backend="strict", factor="1.1")[
        "passed"
    ]
    pairs = report.pair_summary(report.pair_sites(station_grid(zero_failure=True)))
    score = select(
        pairs,
        group="short",
        comparison="enrich_vs_joint",
        seed=43,
        backend="strict",
        factor="1.2",
        channel="GPP",
        metric="response_mae",
    )
    assert score["common"] == 12 and score["verified"] == 11 and not score["passed"]


def synthetic_archives(folder):
    n = 2190
    clock = 35040 + 48 * np.arange(1, n + 1)
    carbon = np.zeros(12)
    state = SimpleNamespace(clock=35040, plant=SimpleNamespace(carbon=carbon))
    end = SimpleNamespace(clock=clock[-1], plant=state.plant)
    case = SimpleNamespace(state=state, days=SimpleNamespace(end_clock=clock))
    obs = np.zeros((n, 6))
    fields = {
        "clock": clock,
        "obs": obs,
        "carbon.valid": np.ones(n, dtype=bool),
        "carbon.live_carbon": np.zeros(n),
        "carbon.death": np.zeros(n),
        "carbon.turnover": np.zeros(n),
        "active": np.zeros(n, dtype=int),
        "min_q": np.zeros(n),
        "min_soil": np.full(n, 273.15),
    }
    for j, channel in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        fields["carbon." + channel] = obs[:, j]
    final = {"column.clock": np.asarray(clock[-1]), "column.plant.carbon": carbon}
    good = dict(status="ok", **daily_run.audit(fields, state, end), negative=[], attempt_cpu_s=1.0, attempt_wall_s=1.0)
    bad = dict(status="failed", reason="synthetic model failure", attempt_cpu_s=1.0, attempt_wall_s=1.0)
    actual = {key: obs.copy() for key in ("1.0", "1.2")}
    item = dict(
        attempts={},
        group="long",
        teacher={"status": "physical_failed"},
        zero_control=True,
        reference={key: {"status": "admitted" if key in actual else "physical_failed"} for key in forecast.FACTORS},
    )
    for backend in forecast.BACKENDS:
        (folder / backend).mkdir()
        success = ("1.0", "1.2") if backend == "signed" else ("1.2",)
        metrics, arrays = forecast.scores(actual, {key: obs for key in success})
        item[backend] = dict(
            metrics=metrics, archive=forecast.package.save_npz(folder / f"{backend}-response.npz", arrays)
        )
    for key in forecast.FACTORS:
        outcomes, attempts = {}, {}
        item["attempts"][key] = attempts
        for backend in forecast.BACKENDS:
            succeeds = key == "1.2" or key == "1.0" and backend == "signed"
            row = dict(good if succeeds else bad)
            attempts[backend] = row
            if succeeds:
                forecast.weak.persist(folder / backend, key, fields, final, row)
                outcomes[backend] = fields, final, row
            else:
                outcomes[backend] = None, None, row
        attempts["comparison"] = forecast.weak.overlap(**outcomes)
    return dict.fromkeys(forecast.FACTORS, case), actual, item


def test_raw_daily_terminal_and_missing_label_readback(tmp_path):
    cases, actual, item = synthetic_archives(tmp_path)
    results = report.read_site(tmp_path, cases, actual, item)
    rows, site_rows, attempts = report.metric_rows("joint", 43, "synthetic", item, "strict", *results["strict"])
    assert len(rows) == 3 * 6 * 6 and len(site_rows) == 3 * 6 and len(attempts) == 3
    high = select(site_rows, factor="1.2", channel="GPP")
    assert high["absolute_mae"] == 0 and high["response_mae"] is None and high["zero_mae"] == 0
    missing = select(site_rows, factor="1.1", channel="GPP")
    assert missing["physical_status"] == "physical_failed" and missing["zero_mae"] is None
    rows, site_rows, attempts = report.metric_rows("joint", 43, "synthetic", item, "signed", *results["signed"])
    high = select(site_rows, factor="1.2", channel="GPP")
    assert high["response_mae"] == 0 and high["response_verified"]
    item["strict"]["metrics"]["1.2"]["GPP"]["absolute_mae"] = 2.0
    with pytest.raises(ValueError, match="annual score readback"):
        report.read_site(tmp_path, cases, actual, item)
    item["strict"]["metrics"]["1.2"]["GPP"]["absolute_mae"] = 0.0
    unexpected = tmp_path / "strict" / "1.0.npz"
    unexpected.write_bytes(b"unreported archive")
    with pytest.raises(ValueError, match="archive inventory"):
        report.read_site(tmp_path, cases, actual, item)
    unexpected.unlink()
    actual["1.2"][0, 0] = 1.0
    with pytest.raises(AssertionError):
        report.read_site(tmp_path, cases, actual, item)


def test_matched_training_proof_rejects_diagnostic_concentration_exposure():
    network = {"seed": 43, "memory": 48}
    ck = {"step": 232, "network": network, "report": "joint"}
    common = dict(
        runtime="cpu",
        physics="physics",
        completed=232,
        control=False,
        objective="joint",
        initial="adam",
        roster="roster",
        starting="start",
        network=network,
        arms="ordinary",
        task="expanded",
        mode="extended",
        variant="m48",
        parameters=34512,
        epochs=4,
        rate=0.0001,
        batch=5,
    )
    before = dict(
        protocol="old",
        schedule="original",
        years={"fit": 6, "diagnostic": 6},
        total_years=9840,
        coefficients=[1, 1],
        updates=232,
        normalization_years=6,
        seed=43,
    )
    joint = dict(common, contract=before)
    proof = dict(selection="selection", teacher="teacher", verification="verification")
    contract = dict(
        before,
        **proof,
        rotation="enrich",
        protocol=forecast.PLAN_SHA,
        joint="joint",
        joint_protocol="old",
        rotated_sites=["fit"],
        original_schedule="original",
    )
    meta = dict(common, rotation="enrich", contract=contract)
    context = dict(fit_sites=["fit"], proof=proof, sites={"fit": {"status": "admitted"}})
    forecast.matched_training(meta, joint, ck, ck, context, "cpu", "physics", 43)
    wrong = dict(meta, contract=dict(contract, rotated_sites=["diagnostic"]))
    with pytest.raises(ValueError, match="training budget"):
        forecast.matched_training(wrong, joint, ck, ck, context, "cpu", "physics", 43)
