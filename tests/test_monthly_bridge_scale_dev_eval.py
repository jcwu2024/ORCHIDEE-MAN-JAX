"""Synthetic development long-roster, prefix and readback failure controls."""

from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_dev_eval as dev


def roster():
    return dict(
        rows=[
            dict(
                site=site,
                rank=i,
                status="admitted" if i < 8 else "physical_failed",
                physical_verified=i < 8,
                reason=None if i < 8 else "original physical failure",
                receipt_sha256=str(i) * 64,
            )
            for i, site in enumerate(dev.SITES, 1)
        ]
    )


def test_registered_teacher_slots_preserve_original_physical_failure():
    assert dev.protocol_digest() == dev.PLAN_SHA
    summary = roster()
    rows = dev.teacher_specs(summary)
    assert tuple(rows) == dev.SITES
    assert rows[dev.OLD_FAILURE]["status"] == "physical_failed"
    summary["rows"][1].update(status="technical_failed", physical_verified=False, reason="failed preparing")
    assert dev.teacher_specs(summary)[dev.SITES[1]]["status"] == "technical_failed"
    summary["rows"][1]["physical_verified"] = True
    with pytest.raises(ValueError, match="physical admission"):
        dev.teacher_specs(summary)
    summary = roster()
    summary["rows"][:2] = summary["rows"][1::-1]
    with pytest.raises(ValueError, match="fixed seven"):
        dev.teacher_specs(summary)


@pytest.mark.parametrize(
    ("site", "status", "expected"),
    [
        (dev.OLD_FAILURE, "physical_failed", "physical_failed"),
        (dev.SITES[0], "physical_failed", "physical_unavailable"),
        (dev.SITES[1], "technical_failed", "input_verification_failed"),
    ],
)
def test_absent_teacher_never_triggers_a_model_forecast(monkeypatch, site, status, expected):
    spec = dict(site=site, status=status, physical_verified=False, reason="recorded reason")
    proof = dict(spec)
    monkeypatch.setattr(dev, "load_site", lambda *args: (None, None, proof))

    def unexpected(*args):
        pytest.fail("forecast should not be entered without a physical reference")

    monkeypatch.setattr(dev.LONG, "evaluate", unexpected)
    result = dev.evaluate_site(None, site, None, spec, None, None)
    assert result["status"] == expected and result["physical"] == proof
    assert result["reason"] == "recorded reason" and result["role"] == "development"


def fields():
    clock = dev.LONG.CLOCK + 48 * np.arange(1, dev.LONG.DAYS + 1)
    current = dict(
        clock=clock,
        obs=np.ones((dev.LONG.DAYS, 6)),
        diagnostic=np.zeros(dev.LONG.DAYS),
        **{"carbon.valid": np.ones(dev.LONG.DAYS, dtype=bool)},
    )
    previous = {k: v[: dev.PREFIX].copy() for k, v in current.items()}
    return previous, current


def test_common_prefix_checks_absolute_tolerance_and_discrete_values():
    previous, current = fields()
    previous["old_only"] = np.ones(dev.PREFIX)
    current["long_only"] = np.zeros(dev.LONG.DAYS)
    current["diagnostic"][2] = 5e-9
    row = dev.prefix_fields(previous, current)
    assert row["status"] == "verified" and row["max_abs"] == 5e-9 and row["fields"] == 4
    assert row["only_short"] == ["old_only"] and row["only_long"] == ["long_only"]
    current["diagnostic"][2] = 4.26e-8
    with pytest.raises(ValueError, match="diagnostic"):
        dev.prefix_fields(previous, current)
    current["diagnostic"][2] = 0
    current["carbon.valid"][4] = False
    with pytest.raises(ValueError, match="carbon.valid"):
        dev.prefix_fields(previous, current)
    current["carbon.valid"][4] = True
    previous["obs"][1, 0] = 0
    current["obs"][1, 0] = 1e-10
    with pytest.raises(AssertionError):
        dev.prefix_fields(previous, current)


class Days(NamedTuple):
    end_clock: object
    new_year: object


class Case(NamedTuple):
    state: object
    params: object
    days: object


def test_prefix_review_uses_actual_original_base_and_preserves_scientific_failure(monkeypatch):
    previous, current = fields()
    case = Case(
        SimpleNamespace(clock=dev.LONG.CLOCK),
        np.ones(4),
        Days(current["clock"], np.arange(dev.LONG.DAYS) % 365 == 0),
    )
    old = dict(status="ok", parameters=np.ones(4), daily="daily", final="final")
    old_entry = dict(status="physically_admitted", strict=dict(arms=dict(base=old)))

    def prediction(folder, arm, row, short, backend):
        assert folder == Path("old") / "strict" and arm == "base" and backend == "strict"
        np.testing.assert_array_equal(short.days.end_clock, current["clock"][: dev.PREFIX])
        assert row is old
        return (previous, {}, row) if row["status"] == "ok" else (None, None, row)

    monkeypatch.setattr(dev.window_review, "prediction", prediction)
    assert dev.prefix_review(case, "strict", current, old_entry, Path("old"))["status"] == "verified"
    old.update(status="failed", reason="JaxRuntimeError: unsupported plant transition")
    row = dev.prefix_review(case, "strict", current, old_entry, Path("old"))
    assert row["status"] == "short_model_failed" and row["short_reason"] == old["reason"]
    old["reason"] = "MemoryError: insufficient memory"
    with pytest.raises(ValueError, match="technical failure"):
        dev.prefix_review(case, "strict", current, old_entry, Path("old"))


def test_readback_preserves_successful_sibling_when_other_entry_is_technical(monkeypatch):
    _, current = fields()
    proof = dict(site=dev.SITES[0])
    strict = dict(status="failed", reason="JaxRuntimeError: unsupported daily transition")
    signed = dict(status="ok", periods={"annual": []})
    entry = dict(status="model_failed", physical=proof, backends=dict(strict=strict, signed=signed))
    spec = roster()["rows"][0]
    monkeypatch.setattr(dev, "load_site", lambda *args: (object(), current, proof))
    monkeypatch.setattr(
        dev.readback.original,
        "readback_site",
        lambda *args: dict(strict=(None, None, strict), signed=(current, {}, signed)),
    )
    monkeypatch.setattr(
        dev, "prefix_review", lambda *args: dict(status="verified" if args[2] is not None else "long_model_failed")
    )
    result = dev.reviewed_site(None, spec["site"], None, entry, spec, None, None, None, True)
    assert len(result["physical_annual"]) == 48
    assert result["backends"]["strict"]["status"] == "failed"
    assert result["backends"]["signed"]["status"] == "ok"
    strict["reason"] = "MemoryError: insufficient memory"
    result = dev.reviewed_site(None, spec["site"], None, entry, spec, None, None, None, True)
    assert result["backends"]["strict"]["status"] == "evaluation_failed"
    assert result["backends"]["strict"]["raw_status"] == "failed"
    assert result["backends"]["signed"]["status"] == "ok"

    def bad_prefix(*args):
        raise ValueError("prefix changed")

    monkeypatch.setattr(dev, "prefix_review", bad_prefix)
    result = dev.reviewed_site(None, spec["site"], None, entry, spec, None, None, None, True)
    assert result["status"] == "readback_failed"
    assert result["backends"]["signed"]["raw_status"] == "ok"
    assert result["backends"]["signed"]["status"] == "readback_failed"
    assert "periods" not in result["backends"]["signed"]


def test_technical_forecast_failure_still_retains_its_verified_physical_annual_series(monkeypatch):
    _, current = fields()
    spec = roster()["rows"][0]
    proof = dict(site=spec["site"])
    monkeypatch.setattr(dev, "load_site", lambda *args: (object(), current, proof))
    entry = dict(status="evaluation_failed", reason="MemoryError", physical=proof)
    result = dev.reviewed_site(None, spec["site"], None, entry, spec, None, None, None, True)
    assert result["status"] == "evaluation_failed" and result["readback"] == "not_scored"
    assert len(result["physical_annual"]) == 48
