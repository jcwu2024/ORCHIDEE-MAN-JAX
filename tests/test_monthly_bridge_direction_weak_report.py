"""Synthetic B18 planned group denominators, gates, and independent raw readback."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_direction_weak as study
from research.monthly_coarse_graining import bridge_direction_weak_report as report
from research.monthly_coarse_graining import daily_run
from research.monthly_coarse_graining import independent_response as independent


def select(rows, **key):
    return next(row for row in rows if all(row[k] == value for k, value in key.items()))


def fake_directions():
    rows = []
    for group, planned in study.GROUPS.items():
        for kind in study.KINDS:
            for seed in study.SEEDS:
                for backend in study.BACKENDS:
                    for window in independent.WINDOWS:
                        for axis, (_, _, h) in study.PAIRS.items():
                            for index in range(planned):
                                # A single missing physical training site fails the strict 38-slot gate.
                                failed = (group == "legacy" and index == 7) or (group == "training" and index == 37)
                                # One model endpoint is missing on one diagnostic station for one axis.
                                model_failed = (
                                    group == "diagnostic"
                                    and kind == "rotate"
                                    and seed == 71
                                    and backend == "signed"
                                    and axis == "resp"
                                    and index == 0
                                )
                                # For allocation exactly four of eight diagnostic sites decline in one window;
                                # even if the mean improves, this cannot pass the majority gate.
                                bad_majority = (
                                    group == "diagnostic"
                                    and kind == "rotate"
                                    and axis == "alloc"
                                    and seed == 43
                                    and backend == "strict"
                                    and window == "last_three"
                                )
                                error = 6.0 if kind == "joint" else 4.0
                                if bad_majority:
                                    error = 0.5 if index < 4 else 7.0
                                rows.append(
                                    dict(
                                        group=group,
                                        kind=kind,
                                        seed=seed,
                                        backend=backend,
                                        window=window,
                                        direction=axis,
                                        site=f"{group}-{index}",
                                        physical_admitted=not failed,
                                        status="physical_failed"
                                        if failed
                                        else "model_failed"
                                        if model_failed
                                        else "ok",
                                        reason="synthetic failure" if failed or model_failed else None,
                                        physical_norm=None if failed else 10 / h,
                                        zero_error=None if failed else 10.0,
                                        **{study.MAIN: None if failed or model_failed else error},
                                    )
                                )
    return rows


def test_group_denominators_no_seed_window_or_entry_substitution():
    pairs = report.pair_summary(report.pair_sites(fake_directions()))
    stable = report.stable_summary(pairs)
    common = dict(comparison="rotate_vs_joint", seed=43, backend="strict", window="last_three", direction="alloc")
    for group, planned, required, physical, threshold in (
        ("diagnostic", 8, 8, 8, 5),
        ("training", 38, 38, 37, 20),
        ("legacy", 8, 7, 7, 4),
    ):
        row = select(pairs, group=group, **common)
        assert row["planned"] == planned
        assert row["required"] == required
        assert row["physically_admitted"] == physical
        assert row["minimum_improved"] == threshold
        assert row["common"] == physical
        assert row["passed"] == (group == "legacy")
    diag = select(pairs, group="diagnostic", **common)
    assert diag["difference_mean"] < 0 and diag["improved"] == 4
    resp = select(
        pairs,
        group="diagnostic",
        comparison="rotate_vs_joint",
        seed=71,
        backend="signed",
        window="first_three",
        direction="resp",
    )
    assert resp["common"] == 7
    assert resp["before_error_all_n"] == 8
    assert resp["after_error_all_n"] == 7
    assert not resp["passed"]
    assert select(stable, group="diagnostic", comparison="rotate_vs_joint", direction="vc_fixed")["stable"]
    assert not select(stable, group="diagnostic", comparison="rotate_vs_joint", direction="resp")["stable"]
    assert not select(stable, group="diagnostic", comparison="rotate_vs_joint", direction="alloc")["stable"]
    assert not select(stable, group="training", comparison="rotate_vs_joint", direction="vc_fixed")["stable"]
    assert select(stable, group="legacy", comparison="rotate_vs_joint", direction="slow_joint")["stable"]
    assert select(stable, group="diagnostic", comparison="rotate_vs_zero", direction="alloc")["stable"]
    assert len(stable) == 3 * 3 * 5
    with pytest.raises(ValueError, match="separate seeds"):
        report.stable_summary(pairs[:-1])


def test_planned_legacy_upstream_failure_kept_in_slots():
    rows = [dict(site=f"site{i}", physical_admitted=i < 7) for i in range(8)]
    assert report.slots("legacy", rows) == dict(planned=8, required=7, physically_admitted=7, physical_failed=1)
    with pytest.raises(ValueError):
        report.slots("legacy", rows[:-1])
    rows[-1]["physical_admitted"] = True
    with pytest.raises(ValueError):
        report.slots("legacy", rows)


def synthetic_case(folder):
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
    good = dict(status="ok", **daily_run.audit(fields, state, end), negative=[])
    bad = dict(status="failed", reason="synthetic failure")
    actual = {arm: obs.copy() for arm in study.ARMS}
    item = dict(arms={}, status="physically_admitted", group="legacy")
    successful = ("alloc_minus", "alloc_plus")
    for backend in study.BACKENDS:
        (folder / backend).mkdir()
        item[backend] = study.score(actual, {arm: obs for arm in successful}, folder / f"{backend}-response.npz")
    for arm in study.ARMS:
        outcomes, attempts = {}, {}
        item["arms"][arm] = attempts
        for backend in study.BACKENDS:
            result = dict(good if arm in successful else bad)
            attempts[backend] = result
            if arm in successful:
                study.weak.persist(folder / backend, arm, fields, final, result)
                outcomes[backend] = fields, final, result
            else:
                outcomes[backend] = None, None, result
        attempts["comparison"] = study.weak.overlap(**outcomes)
    return case, actual, item


def test_readback_recomputes_archives_and_partial_forecast_metric(tmp_path):
    case, actual, item = synthetic_case(tmp_path)
    report.read_site(tmp_path, case, actual, item)
    baseline, _ = study.metrics(actual, actual)
    physical = {"test": dict(physical_norm=baseline["physical_norm"], channels=baseline["channels"])}
    model = dict(
        kind="joint",
        seed=43,
        sites={"test": item, "failed": dict(group="legacy", status="physical_failed", reason="source")},
    )
    directions, channels, attempts = report.metric_rows(model, physical)
    alloc = select(directions, site="test", backend="strict", window="first_three", direction="alloc")
    assert alloc["base_status"] == "failed"
    assert alloc["status"] == "ok" and alloc[study.MAIN] == 0
    assert alloc["relative_l2"] is None and alloc["cosine"] is None
    resp = select(directions, site="test", backend="signed", window="last_three", direction="resp")
    assert resp["status"] == "model_failed" and resp["zero_error"] == 0
    assert resp[study.MAIN] is None
    inherited = select(directions, site="failed", backend="signed", window="last_three", direction="resp")
    assert inherited["status"] == "physical_failed" and inherited["zero_error"] is None
    assert len(channels) == len(directions) * 6
    assert len(attempts) == 2 * 11 * 2
    item["strict"]["central"]["first_three"]["alloc"][study.MAIN] = 0.5
    with pytest.raises(ValueError, match="raw metric"):
        report.read_site(tmp_path, case, actual, item)
    item["strict"]["central"]["first_three"]["alloc"][study.MAIN] = 0.0
    unexpected = tmp_path / "strict" / "failed-arm.npz"
    unexpected.write_bytes(b"unreported archive")
    with pytest.raises(ValueError, match="archive inventory"):
        report.read_site(tmp_path, case, actual, item)
    unexpected.unlink()
    actual["base"][0, 0] = 1.0
    with pytest.raises(AssertionError):
        report.read_site(tmp_path, case, actual, item)
