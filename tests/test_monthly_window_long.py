from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining import window_long as long


def test_period_normalization_uses_monthly_flux_and_annual_stock_endpoint():
    a = np.zeros((365, 6), dtype=float)
    b = a.copy()
    b[:, 0] = 0.5
    b[:-1, 2] = 100.0
    b[-1, 2] = -2.0
    score = long.score_period(a, b, 1987, 1987)
    assert score["scale"] == dict(zip(long.OBS, long.shared_score.FLOOR, strict=True))
    assert score["components"]["GPP"] == 2.0
    assert score["components"]["AGB"] == 2.0
    assert score["T"] == pytest.approx(4 / 6)
    assert score["stock_end_error"] == {"AGB": -2.0, "BGB": 0.0}
    assert score["error"]["GPP"] == 365 * 0.5


def test_predetermined_scoring_windows_and_local_scales():
    a = np.zeros((long.DAYS, 6), dtype=float)
    a[:, 0] = 2.0
    b = a.copy()
    b[: 6 * 365, 0] += 2.0
    b[6 * 365 : 24 * 365, 0] += 4.0
    b[24 * 365 :, 0] += 6.0
    score = long.periods(a, b)
    assert score["first6"]["components"]["GPP"] == 1.0
    assert score["middle18"]["components"]["GPP"] == 2.0
    assert score["future24"]["components"]["GPP"] == 3.0
    assert score["future24"]["T"] == pytest.approx(0.5)
    assert score["future24"]["days"] == 8760
    assert len(score["annual"]) == 48
    assert score["annual"][24]["first_year"] == 1987 and score["annual"][-1]["last_year"] == 2010


class Plant(NamedTuple):
    carbon: object


class State(NamedTuple):
    plant: Plant
    clock: object


def synthetic():
    clock = long.CLOCK + 48 * np.arange(1, long.DAYS + 1)
    plant = Plant(np.ones(21, dtype=float))
    initial = State(plant, np.int64(long.CLOCK))
    final = State(plant, np.int64(long.END_CLOCK))
    params = np.arange(1.0, 5.0)
    case = SimpleNamespace(
        state=initial,
        params=params,
        days=SimpleNamespace(end_clock=clock, new_year=np.arange(long.DAYS) % 365 == 0),
        origin=dict(
            bundle=dict(
                physics=long.long_panel.PHYSICS,
                start=dict(initial_clock=long.CLOCK, parameter_readback=params.tolist()),
            )
        ),
    )
    obs = np.zeros((long.DAYS, 6), dtype=float)
    obs[:, 2:4] = 6.0
    fields = {
        "clock": clock.copy(),
        "obs": obs,
        "carbon.valid": np.ones(long.DAYS, dtype=bool),
        "carbon.live_carbon": np.full(long.DAYS, 12.0),
        "carbon.death": np.zeros(long.DAYS),
        "carbon.turnover": np.zeros(long.DAYS),
        "active": np.zeros(long.DAYS, dtype=np.int32),
        "min_q": np.zeros(long.DAYS),
        "min_soil": np.full(long.DAYS, 290.0),
    }
    for j, name in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        fields["carbon." + name] = obs[:, j].copy()
    return case, fields, final


def test_separate_backend_failure_keeps_signed_forecast_and_daily_archive(tmp_path):
    case, target, final = synthetic()
    calls = []

    def bad(native, params):
        calls.append(("strict", native, params))
        raise ValueError("unsupported physical branch")

    def good(native, params):
        calls.append(("signed", native, params))
        return final, target, long.daily_run.audit(target, native.state, final)

    dest = tmp_path / "case"
    report = long.evaluate(case, target, {"strict": bad, "signed": good}, dest)
    assert [r[0] for r in calls] == ["strict", "signed"]
    assert all(native is case and params is case.params for _, native, params in calls)
    assert report["status"] == "model_failed" and report["backends"]["strict"]["status"] == "failed"
    assert report["backends"]["signed"]["periods"]["future24"]["T"] == 0.0
    assert report["comparison"]["status"] == "strict_failed_signed_ok"
    assert not (dest / "strict/base.npz").exists()
    assert (dest / "strict/attempt.json").exists() and (dest / "signed/base-end.npz").exists()
    with np.load(dest / "reference.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["obs"], target["obs"])


def test_common_success_audit_requires_exact_clock_and_carbon():
    case, target, final = synthetic()

    def good(native, params):
        return final, target, long.daily_run.audit(target, native.state, final)

    a = long.forecast(good, case)
    b = long.forecast(good, case)
    assert long.weak_directions.overlap(a, b)["passed"]

    def invalid_clock(native, params):
        fields = dict(target, clock=target["clock"] + 48)
        # An inconsistent forged audit cannot override the clock verification.
        return final, fields, long.daily_run.audit(target, native.state, final)

    result = long.forecast(invalid_clock, case)
    assert result[0] is None and result[2]["status"] == "failed"


def test_main_station_means_do_not_include_extra_or_failed_reference():
    def result(value):
        windows = {key: dict(T=value, components={name: value for name in long.OBS}) for key in long.WINDOWS}
        return dict(status="ok", periods=windows)

    sites = {}
    for site in long.SITES:
        if site == long.OLD_FAILURE:
            sites[site] = dict(status="physical_failed", physical={"reason": "warm branch"})
        elif site == long.EXTRA:
            sites[site] = dict(
                status="ok",
                reference="ref",
                backends={"strict": result(100.0), "signed": result(100.0)},
                comparison=dict(status="overlap", passed=True, max_abs=0.0),
            )
        else:
            sites[site] = dict(
                status="ok",
                reference="ref",
                backends={"strict": result(1.0), "signed": result(1.0)},
                comparison=dict(status="overlap", passed=True, max_abs=0.0),
            )
    sites[long.MAIN[0]]["backends"]["strict"] = {"status": "failed"}
    sites[long.MAIN[0]]["status"] = "model_failed"
    sites[long.MAIN[0]]["comparison"] = {"status": "strict_failed_signed_ok"}
    report = long.summarize(sites)
    assert report["planned"] == 10 and report["physically_admitted"] == 9
    assert report["main"]["strict"]["n"] == 7 and report["main"]["signed"]["n"] == 8
    assert report["main"]["signed"]["periods"]["future24"]["T"] == 1.0
    assert report["additional"]["signed"]["periods"]["future24"]["T"] == 100.0
    assert len(report["common_success"]) == 7 and long.EXTRA not in report["common_success"]


def test_reference_selection_accepts_extra_base_without_admitting_five_long_arms(tmp_path, monkeypatch):
    others = [f"other-{i}" for i in range(22)]
    rows = [dict(site=s, status="admitted") for s in (*long.SITES, *others[:19])]
    rows.extend(dict(site=s, status="excluded") for s in others[19:])
    original = dict(group="train", selection=long.shared_data.SELECTION, prefix=None, rows=rows)
    monkeypatch.setattr(long.shared_data, "roster", lambda folder, group: original)
    monkeypatch.setattr(
        long.long_shared,
        "fixed_physics",
        lambda folder, site: (
            None if site == long.OLD_FAILURE else 48,
            dict(primary_status="pass" if site != long.OLD_FAILURE else "warm-domain"),
        ),
    )
    monkeypatch.setattr(long, "sha", lambda path: "old-hash")
    candidates = [dict(site=s, rank=i) for i, s in enumerate(long.NEW, 1)]
    plan = dict(order=list(long.NEW), selection=original["selection"], anchors=list(long.MAIN[:3]))
    monkeypatch.setattr(long.scale2_teacher, "plan_contract", lambda args, create: (plan, "selection-sha", candidates))
    entries = []
    for code in long.NEW:
        arms = {name: "admitted" for name in long.weak_directions.FIT_ARMS}
        if code == long.EXTRA:
            arms["vc90"] = "physical_failed"
        entries.append(
            dict(
                site=code,
                physical_verified=True,
                status="physical_failed" if code == long.EXTRA else "admitted",
                arm_status=arms,
            )
        )
    full = dict(denominator=6, physical_verified=6, rows=entries)
    monkeypatch.setattr(long.scale2_teacher, "load_sealed", lambda folder, name: (full, "long-sha"))
    monkeypatch.setattr(long.scale2_teacher, "summary", lambda folder, candidates, selection: full)
    old, new, meta = long.frozen_references(tmp_path, original)
    assert old[long.OLD_FAILURE]["primary_status"] == "warm-domain"
    assert new[long.EXTRA][1]["physical_verified"] and new[long.EXTRA][1]["status"] == "physical_failed"
    assert meta["main"] == list(long.MAIN)
    entries[-1]["physical_verified"] = False
    with pytest.raises(ValueError, match="fixed base"):
        long.frozen_references(tmp_path, original)


def test_overlap_failure_retains_both_scores(tmp_path):
    case, target, final = synthetic()

    def strict(native, params):
        return final, target, long.daily_run.audit(target, native.state, final)

    def signed(native, params):
        fields = dict(target, min_q=np.full(long.DAYS, 0.01))
        return final, fields, long.daily_run.audit(fields, native.state, final)

    result = long.evaluate(case, target, {"strict": strict, "signed": signed}, tmp_path / "overlap")
    assert result["status"] == "overlap_failed"
    assert result["comparison"]["status"] == "overlap" and not result["comparison"]["passed"]
    assert result["comparison"]["max_abs"] == 0.01
    assert all(result["backends"][b]["periods"]["future24"]["T"] == 0 for b in long.BACKENDS)
