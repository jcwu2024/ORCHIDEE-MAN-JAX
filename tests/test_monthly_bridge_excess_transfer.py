"""B7c controls keep the original discrete and continuous forecast gates."""

from pathlib import Path

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_excess_transfer as transfer
from research.monthly_coarse_graining import bridge_excess_transfer_summary as summary


def success():
    fields = dict(
        obs=np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]), clock=np.array([35088], dtype=np.int64), gs_sum=np.array([0.5])
    )
    terminal = {"column.clock": np.array(35088, dtype=np.int64), "column.roots": np.array([0.0, 1.0])}
    report = dict(status="ok", closure={"live_gC": 0.0, "npp_gC": 0.0}, zero_days=0, negative=[], last_clock=35088)
    return fields, terminal, report


def test_control_exact_and_gs_sum_tolerance_independently():
    a, b = success(), success()
    exact = transfer.compare_attempts(a, b)
    assert exact["passed"] and exact["max_abs"] == 0
    b[0]["gs_sum"][0] += 2e-8
    check = transfer.compare_attempts(a, b)
    assert not check["passed"]
    assert check["core_max_abs"] == 0 and check["gs_sum_max_abs"] > 1e-8


def test_continuous_tolerance_cannot_hide_discrete_or_sign_changes():
    a, b = success(), success()
    b[0]["clock"][0] += 48
    assert not transfer.compare_attempts(a, b)["passed"]
    a, b = success(), success()
    a[0]["obs"][0, 0], b[0]["obs"][0, 0] = -1e-12, 1e-12
    assert not transfer.compare_attempts(a, b)["passed"]


def test_same_physical_failure_preserved():
    error = dict(status="failed", reason="original signed GPP guard")
    assert transfer.compare_attempts((None, None, error), (None, None, error.copy()))["passed"]
    assert not transfer.compare_attempts((None, None, error), success())["passed"]
    assert not transfer.compare_attempts((None, None, error), (None, None, dict(status="failed", reason="different")))[
        "passed"
    ]


def test_b7b_archive_requires_exact_daily_identity_and_terminal():
    daily, final, report = success()
    archive = {**{k: daily[k].copy() for k in ("obs", "clock")}, **{k: x.copy() for k, x in final.items()}}
    arm = dict(zero_days=0, negative_days=0, last_clock=35088, closure=report["closure"].copy())
    assert transfer.compare_archive((daily, final, report), archive, arm)["passed"]
    archive["column.roots"][0] = 2e-8
    assert not transfer.compare_archive((daily, final, report), archive, arm)["passed"]
    with pytest.raises(ValueError, match="diagnostics"):
        transfer.compare_archive((daily, final, report), archive, arm | {"negative_days": 1})


def test_control_summary_keeps_all_three_comparisons():
    minimal = dict(
        comparison=dict(
            disabled={b: dict(passed=True, max_abs=0.0, gs_sum_max_abs=0.0) for b in ("strict", "signed")},
            coupled_archive=dict(passed=True, max_abs=0.0),
            enabled_overlap=dict(status="overlap", passed=True, max_abs=1e-12),
        )
    )
    rows = summary.control_rows(43, minimal)
    assert len(rows) == 4
    assert {(r["comparison"], r["backend"]) for r in rows} == {
        ("disabled", "strict"),
        ("disabled", "signed"),
        ("B7b_archive", "signed"),
        ("enabled_overlap", "both"),
    }


def test_cli_only_registered_kinds_and_requires_approved_gate():
    args = [
        "--root",
        "root",
        "--cache",
        "cache",
        "--output",
        "out",
        "--seed",
        "43",
        "--cpu",
        "10",
        "--gate-sha",
        "approved",
    ]
    assert transfer.options(args + ["--kind", "long"]).root == Path("root")
    with pytest.raises(SystemExit):
        transfer.options(args + ["--kind", "test"])
    with pytest.raises(SystemExit):
        transfer.options(args[:-2] + ["--kind", "validation"])
