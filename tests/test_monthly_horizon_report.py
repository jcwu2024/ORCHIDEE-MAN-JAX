"""Synthetic manifests exercise identity, pairing and incomplete results."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import horizon_report as report


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def case(tmp):
    score_dir = tmp / "score"
    score_dir.mkdir()
    score = dict(
        fits={},
        scores={},
        failures={},
        physics="physics",
        inputs=[{"site": 109}, {"site": 359}],
        scripts={"fit": "source hash"},
    )
    for arm in report.ARMS:
        folder = tmp / arm
        folder.mkdir()
        fit = dict(
            arm=arm,
            physics=score["physics"],
            inputs=score["inputs"],
            seeds=list(report.SEEDS),
            fit_days=[84, 7],
            block_days=7,
            columns=["loss", "grad_norm", "flux", "cumulative", "state", "balance_mm", "infeasible", "wall_s", "cpu_s"],
            rate=0.01,
            daily=2,
            daily_rate=0.002,
            remat=True,
            updates=2,
            budget_cpu_s=1.5,
            masks=[1] * 13,
            scripts=score["scripts"],
            starts={},
            trials={},
        )
        for seed in report.SEEDS:
            prefix = f"{arm}_{seed}"
            start = folder / f"{prefix}_start.npz"
            start.write_bytes(prefix.encode())
            offset = report.SEEDS.index(seed)
            fit["starts"][prefix] = dict(
                checkpoint=report.digest(start),
                order=report.GROUPS[offset:] + report.GROUPS[:offset],
                schedule=f"seed {seed}",
            )
            for group in report.GROUPS:
                name = f"{prefix}_{group}"
                data = np.zeros((2, 9))
                data[:, 7:] = [[1, 1], [2, 2]]
                trace = folder / f"{name}_trace.npy"
                np.save(trace, data)
                final, budget = folder / f"{name}.npz", folder / f"{name}_budget.npz"
                final.write_bytes(name.encode())
                budget.write_bytes((name + "budget").encode())
                fit["trials"][name] = dict(
                    seed=seed,
                    group=group,
                    trace=report.digest(trace),
                    failed_at=None,
                    updates=2,
                    cpu_s=2,
                    wall_s=2,
                    median_s=1,
                    first=data[0, :7].tolist(),
                    last=data[-1, :7].tolist(),
                    final=report.digest(final),
                    budget=report.digest(budget),
                    budget_updates=1,
                    budget_cpu_s=1,
                    next_cpu_s=2,
                )
            for key, stage, group in report._keys(arm, seed):
                checkpoint = (
                    fit["starts"][prefix]["checkpoint"]
                    if stage == "start"
                    else fit["trials"][f"{prefix}_{group}"][stage]
                )
                row = dict(arm=arm, seed=seed, group=group, stage=stage, checkpoint=checkpoint)
                for site, periods in report.PERIODS.items():
                    path = score_dir / f"{key}_{site}.npz"
                    path.write_bytes((key + site).encode())
                    values = {}
                    for period, days in periods.items():
                        m = {k: float("ABC".index(group)) if group != "shared" else 0.0 for k in report.METRICS}
                        m.update(days=days, first_root_day=None, max_balance_mm=0, infeasible_steps=0)
                        values[period] = m
                    row[site] = dict(trajectory=report.digest(path), periods=values)
                score["scores"][key] = row
        write_json(folder / "run.json", fit)
        score["fits"][arm] = report.digest(folder / "run.json")
    write_json(score_dir / "run.json", score)
    return score


def test_complete_and_missing_preserve_pairs(tmp_path):
    score = case(tmp_path)
    rows, pairs, summary = report.build(tmp_path)
    assert len(rows) == 42 and len(pairs) == 32
    assert summary["counts"]["feedback"]["scored"] == 21
    row = next(
        r
        for r in pairs
        if r["arm"] == "feedback" and r["stage"] == "final" and r["comparison"] == "B-A" and r["seed"] == "median"
    )
    assert row["109_rewet_mc_rmse"] == 1
    del score["scores"]["feedback_17_A"]
    write_json(tmp_path / "score" / "run.json", score)
    rows, pairs, summary = report.build(tmp_path)
    assert next(r for r in rows if r["key"] == "feedback_17_A")["status"] == "missing"
    assert summary["counts"]["feedback"]["missing"] == 1
    row = next(
        r
        for r in pairs
        if r["arm"] == "feedback" and r["stage"] == "final" and r["comparison"] == "B-A" and r["seed"] == "median"
    )
    assert row["109_rewet_mc_rmse"] is None


def test_detects_tampered_trace_and_incomplete_periods(tmp_path):
    score = case(tmp_path)
    path = tmp_path / "feedback" / "feedback_17_A_trace.npy"
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="trace fingerprint"):
        report.build(tmp_path)
    case2 = tmp_path / "other"
    case2.mkdir()
    score = case(case2)
    del score["scores"]["feedback_17_A"]["109"]["periods"]["rewet"]
    write_json(case2 / "score" / "run.json", score)
    with pytest.raises(ValueError, match="periods"):
        report.build(case2)
