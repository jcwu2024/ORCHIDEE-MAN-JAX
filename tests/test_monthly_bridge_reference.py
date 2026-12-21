from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_reference as bridge
from research.monthly_coarse_graining import bridge_reference_roster as roster
from research.monthly_coarse_graining.expand_teacher import publish

ROW = dict(site="285.0-083.0", rank=1, partition="a" * 64)
SELECTION = "b" * 64


def test_selection_uses_56_weather_rows_and_original_maximin(monkeypatch, tmp_path):
    sites = [f"s{i:02d}" for i in range(56)]
    anchors = tuple(sites[:8])
    all_sites = sites + list(roster.EXCLUDED)
    raw = {s: {"site": s} for s in all_sites}
    monkeypatch.setattr(roster, "short_index", lambda root: ({}, raw, anchors))
    rng = np.random.default_rng(135)
    features = {s: rng.normal(size=5).tolist() for s in all_sites}
    opened = []

    def weather_row(root, short, row):
        site = row["site"]
        opened.append(site)
        return dict(site=site, values=features[site])

    monkeypatch.setattr(roster, "weather_row", weather_row)
    plan = roster.design(tmp_path)
    assert set(opened) == set(sites)
    assert len(opened) == 56 and set(plan["anchors"]) == set(anchors)
    population = np.array([features[s] for s in sites])
    np.testing.assert_allclose(plan["population_mean"], population.mean(axis=0))
    np.testing.assert_allclose(plan["population_sd"], population.std(axis=0))
    z = dict(zip(sites, (population - population.mean(axis=0)) / population.std(axis=0), strict=True))
    selected = list(anchors)
    for s in plan["order"]:
        pool = sorted(set(sites) - set(selected))
        distances = {p: min(np.linalg.norm(z[p] - z[a]) for a in selected) for p in pool}
        assert s == max(pool, key=distances.__getitem__)
        selected.append(s)
    assert len(selected) == 12


def test_existing_gates_bind_selected_restart_and_base_only(tmp_path):
    original, cpu = bridge.teacher.roster, bridge.teacher.CPU
    source = tmp_path / "six-year"
    args = SimpleNamespace(root=tmp_path)
    attempt = bridge.attempt_path(tmp_path, ROW, 1)
    with pytest.raises(RuntimeError), bridge.existing_gates(source, ROW, 8):
        assert bridge.teacher.CPU == 8 and bridge.teacher.roster.expand_selection.ORIGINAL_SHA == ROW["partition"]
        assert bridge.STAGES == ("weather", "case", "control")
        module, flags, _ = bridge.teacher.stage_spec(args, ROW, attempt, "weather")
        assert module == "compact_driver"
        assert str(source / "bundles" / ROW["site"]) in flags
        assert flags[flags.index("--days") + 1 :] == ["365"] * 48
        module, flags, _ = bridge.teacher.stage_spec(args, ROW, attempt, "control")
        assert module == "compact_run" and flags[flags.index("--days") + 1] == "17520"
        assert flags[flags.index("--scale") + 1 :] == ["1", "1", "1", "1"]
        raise RuntimeError("restore original bindings")
    assert bridge.teacher.roster is original and bridge.teacher.CPU == cpu


def test_technical_retry_then_physical_failure_preserves_site(tmp_path, monkeypatch):
    called = []

    def execute(args, row, selection, number, provenance):
        called.append((row["site"], number))
        path = bridge.attempt_path(args.output, row, number)
        path.mkdir(parents=True)
        provenance = dict(**provenance, cpu=6)
        publish(path, "start", dict(site=row["site"], rank=row["rank"], attempt=number, **provenance))
        (path / "worker.log").write_text(f"failure {number}", encoding="utf8")
        return bridge.report_attempt(
            path,
            row,
            selection,
            number,
            [dict(stage="control", cpu_s=1, returncode=1)],
            "technical_failed" if number == 1 else "physical_failed",
            "intentional test failure",
            {},
            provenance,
        )

    monkeypatch.setattr(bridge, "execute", execute)
    args = SimpleNamespace(output=tmp_path)
    provenance = dict(selection=SELECTION)
    report = bridge.run_site(args, ROW, SELECTION, provenance)
    assert called == [(ROW["site"], 1), (ROW["site"], 2)]
    assert report["status"] == "physical_failed"
    assert not report["physical_verified"] and "input" not in report
    assert bridge.run_site(args, ROW, SELECTION, provenance) == report
    assert called == [(ROW["site"], 1), (ROW["site"], 2)]
    summary = bridge.summary(tmp_path, [ROW], SELECTION)
    assert summary["denominator"] == 1 and summary["counts"]["physical_failed"] == 1
    assert summary["costs"]["cpu_s"] == 2
    assert not summary["cost_complete"]
    (bridge.attempt_path(tmp_path, ROW, 1) / "worker.log").write_text("tampered", encoding="utf8")
    with pytest.raises(ValueError):
        bridge.validate_site(tmp_path, ROW, SELECTION)
