"""Receipt validation tests using fabricated timing records and temporary files."""

import copy
import json

import numpy as np
import pytest

from research.monthly_coarse_graining import (
    compact_package,
    compact_run,
    daily_inverse,
    large_check,
    large_speed,
    teacher_bulk,
)
from research.monthly_coarse_graining import large_cost_report as report
from research.monthly_coarse_graining.delivery_capture import sha


def timing(seconds=1.0):
    return dict(wall_s=seconds, cpu_s=seconds * 0.9)


def build():
    return dict(lower=timing(), compile=timing(2.0), temp_bytes=1024)


def test_optimizer_checks_four_full_updates_and_excludes_warmup():
    history = [
        dict(
            step=i + 1,
            loss=1.0,
            terms=[1.0] * 10,
            stats=[0, 0],
            grad_norm=0.5,
            update_norm=0.25,
            loss_grad=timing(s / 2),
            peak_mib=500 + i,
            **timing(s),
        )
        for i, s in enumerate((100.0, 2.0, 5.0, 3.0))
    ]
    row = dict(
        peak_mib=504,
        optimizer=dict(
            put=timing(),
            build=build(),
            rate=large_check.RATE["conditional"],
            available_bytes=10 * 2**30,
            history=history,
            median_wall_s=3.0,
            median_cpu_s=2.7,
        ),
    )
    summary = report._optimizer(row, "conditional", True)
    assert summary["updates"] == 4 and summary["peak_mib"] == 503
    assert summary["median_wall_s"] == 3.0
    bad = copy.deepcopy(row)
    bad["optimizer"]["median_wall_s"] = 4.0
    with pytest.raises(AssertionError, match="hot update median"):
        report._optimizer(bad, "conditional", True)
    bad["optimizer"]["history"].pop()
    with pytest.raises(ValueError, match="incomplete updates"):
        report._optimizer(bad, "conditional", True)


def test_probe_reference_hash_real_norm_and_finite_difference(tmp_path):
    gradient = tmp_path / "conditional-grad.npz"
    digest = compact_package.save_npz(gradient, {"0": np.array([3.0, 4.0], dtype=np.float64)})
    ref = dict(gradient=digest, loss=1.0, norm=5.0, build=build(), timing=timing())
    (tmp_path / "conditional-reverse.json").write_text(json.dumps(ref), encoding="utf8")
    fd = [dict(h=h, slope=s, relative_error=abs(s - 5) / 5) for h, s in ((1e-4, 5.1), (1e-6, 5.0), (1e-8, 4.99))]
    check = dict(
        loss=1.0,
        parts=[1.0] * 10,
        stats=[0, 0],
        grad_norm=5.0,
        update_norm=0.1,
        jvp=5.0,
        fd=fd,
        reverse_build=ref["build"],
        reverse=ref["timing"],
        forward_build=build(),
        forward=timing(),
    )
    row = dict(parameters=2, checks={"conditional": check}, references={"conditional": ref})
    result = report._probe(tmp_path, row, False)["conditional"]
    assert result["readback_norm"] == 5.0 and result["gradient_count"] == 2
    assert result["fd_min_relative_error"] == 0.0 and result["reference_complete"]
    check["jvp"] = 9.0
    with pytest.raises(AssertionError):
        report._probe(tmp_path, row, False)
    check["jvp"] = 5.0
    gradient.write_bytes(b"changed file")
    with pytest.raises(ValueError):
        report._probe(tmp_path, row, False)


def memory():
    return dict(rss_bytes=1000, peak_rss_bytes=2000, peak_private_bytes=3000)


def good_forward(negative_days=7):
    days = report.DAYS["speed"]
    clock = days * 48
    return dict(
        attempted_last_clock=clock,
        last_clock=clock,
        negative_days=negative_days,
        closure=dict(live_gC=1e-11, npp_gC=1e-12, reported_live_gC=2e-11),
        first_invalid_carbon_clock=None,
        first_invalid_carbon_gpp=None,
        carbon_valid_prefix_days=days,
        carbon_valid_prefix_negative_days=negative_days,
        carbon_valid_prefix_last_clock=clock,
        terminal=dict(AGB=10.0, BGB=5.0),
    )


def bad_forward():
    failure = "unsupported plant transition at 144 gpp=-0.001"
    diagnostic = dict(
        attempted_last_clock=report.DAYS["speed"] * 48,
        last_clock=None,
        negative_days=None,
        closure=None,
        first_invalid_carbon_clock=144,
        first_invalid_carbon_gpp=-0.001,
        carbon_valid_prefix_days=2,
        carbon_valid_prefix_negative_days=0,
        carbon_valid_prefix_last_clock=96,
    )
    return dict(
        status="failed",
        build=build(),
        warmup=dict(status="failed", error=failure, diagnostics=diagnostic, memory=memory(), **timing()),
        calls=[],
        median_s=None,
        error=failure,
        phase="warmup",
    )


def kernel(diagnostic, repeats):
    warmup = dict(status="ok", diagnostics=diagnostic, repeated_equal=None, memory=memory(), **timing(100.0))
    calls = [
        dict(status="ok", diagnostics=copy.deepcopy(diagnostic), repeated_equal=True, memory=memory(), **timing(s))
        for s in (2.0, 3.0, 4.0)[:repeats]
    ]
    return dict(
        status="ok",
        build=build(),
        warmup=warmup,
        calls=calls,
        median_s=float(np.median([c["wall_s"] for c in calls])),
        median_cpu_s=float(np.median([c["cpu_s"] for c in calls])),
        min_s=min(c["wall_s"] for c in calls),
        max_s=max(c["wall_s"] for c in calls),
    )


def speed_case():
    params = [65.0, 0.03, 0.25, 40.0]
    direction = list(large_speed.DIRECTION)
    gradient = [1.0, 2.0, 3.0, 4.0]
    dot = -1.75
    duality = dict(
        passed=True,
        forward_value=0.25,
        reverse_value=0.25,
        tangent_value=0.25,
        value_errors=[0.0, 0.0],
        value_limit=1.25e-8,
        reverse_dot=dot,
        tangent=dot,
        error=0.0,
        limit=2.75e-8,
        multiplier_gradient=gradient,
        physical_gradient=[g / p for g, p in zip(gradient, params, strict=True)],
    )
    signed = dict(
        status="ok",
        forward=kernel(good_forward(), 3),
        reverse=kernel(dict(value=0.25, derivative=gradient), 3),
        jvp=kernel(dict(value=0.25, derivative=[dot]), 1),
        duality=duality,
        projected_value=0.25,
    )
    speed = dict(
        status="ok",
        days=18250,
        years=50,
        repeats=3,
        cpu_affinity=[18],
        projection_length=1300,
        projection_channels=list(daily_inverse.CHANNELS),
        projection_scales=list(large_speed.SCALES),
        direction=direction,
        parameter_axes=list(compact_run.PARAMS),
        parameters=params,
        device_put=timing(),
        initial_memory=memory(),
        final_memory=memory(),
        execution="full cold trajectory in annual checkpointed blocks",
        signed=signed,
        strict=dict(status="failed", forward=bad_forward()),
    )
    return dict(cpu=18, speed=speed, peak_mib=500.0), dict(nominal_parameters=params)


def test_speed_record_keeps_strict_failure_and_checks_signed_duality():
    row, pins = speed_case()
    summary = report._speed(row, pins, True)
    assert summary["signed_status"] == "ok" and summary["strict_status"] == "failed"
    assert summary["signed_forward_s"] == 3.0 and summary["reverse_s"] == 3.0 and summary["jvp_s"] == 2.0
    assert summary["negative_days"] == 7 and summary["closure"]["live_gC"] == 1e-11
    assert "unsupported plant transition" in summary["strict_error"]
    bad = copy.deepcopy(row)
    bad["speed"]["signed"]["duality"]["reverse_dot"] = -1.74
    with pytest.raises(AssertionError, match="duality reverse_dot"):
        report._speed(bad, pins, True)
    bad = copy.deepcopy(row)
    bad["speed"]["signed"]["forward"]["median_s"] = 100.0
    with pytest.raises(AssertionError, match="hot median"):
        report._speed(bad, pins, True)


def test_signed_failure_is_retained_even_if_strict_passes():
    row, pins = speed_case()
    signed = row["speed"]["signed"]
    signed.update(
        status="failed",
        forward=bad_forward(),
        reverse=dict(status="skipped", reason="signed forecast unavailable"),
        jvp=dict(status="skipped", reason="signed forecast unavailable"),
    )
    del signed["duality"]
    del signed["projected_value"]
    row["speed"]["status"] = "failed"
    row["speed"]["strict"] = dict(status="ok", forward=kernel(good_forward(0), 3))
    summary = report._speed(row, pins, False)
    assert summary["signed_status"] == "failed" and summary["strict_status"] == "ok"
    assert summary["reverse_s"] is None and summary["negative_days"] is None
    with pytest.raises(ValueError, match="sealed failed signed"):
        report._speed(row, pins, True)


def test_partial_collection_never_reads_active_receipt_and_preserves_terminal_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "_pins", lambda root: {})
    site = teacher_bulk.station(tmp_path, report.SITE)
    active = site / "cost-m48-probe-01"
    active.mkdir(parents=True)
    (active / "run.json").write_text("invalid partial data", encoding="utf8")
    failed = site / "cost-m96-speed-01"
    failed.mkdir()
    raw = json.dumps(
        dict(
            site=report.SITE,
            stage="cost-m96-speed",
            wall_s=1.0,
            cpu_s=0.9,
            error="traceback",
            reason="",
            error_type="KeyboardInterrupt",
        )
    ).encode()
    (failed / "failure.json").write_bytes(raw)
    result = report.collect(tmp_path, require_complete=False)
    assert result["completed"] == 1 and result["successful"] == 0 and not result["complete"]
    assert result["failed"] == ["cost-m96-speed"]
    assert result["incomplete"] == ["cost-m48-probe"] and len(result["missing"]) == 14
    failure = result["architectures"]["m96"]["stages"]["speed"]
    assert failure["receipt"] == sha(raw) and not failure["sealed"] and not failure["process_verified"]
    text = report.tsv(result)
    assert len(text.splitlines()) == 5 and "m48\t34512\tincomplete" in text
    assert "m96\t75504\tmissing\tmissing\tmissing\tfailed" in text
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="unfinished cost stages"):
        report.collect(tmp_path, require_complete=True)
