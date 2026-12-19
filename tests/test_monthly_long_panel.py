"""Checks for fixed long-panel admission and prefix parity reporting."""

import numpy as np
import pytest

from research.monthly_coarse_graining import long_panel as panel


def test_absolute_gate_and_denominator():
    reference = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    candidate = np.array([0.0, 1.0 + 5e-9, 2.0 + 2e-8], dtype=np.float64)
    out = panel.field_report(reference, candidate, atol=panel.ATOL)
    assert out["samples"] == 3
    assert out["mismatch"] == 1
    assert out["exact"] == 1
    assert out["first_mismatch"] == [2]
    discrete = panel.field_report(np.array([True, False]), np.array([True, True]), atol=panel.ATOL)
    assert discrete["mismatch"] == 1
    combined = panel.summarize_fields({"float": out, "gate": discrete})
    assert combined["samples"] == 5 and combined["mismatch"] == 2 and not combined["pass_all"]


def test_no_implicit_shape_or_dtype_conversion():
    with pytest.raises(ValueError, match="shape or dtype"):
        panel.field_report(np.ones(3), np.ones((1, 3)), atol=0)
    with pytest.raises(ValueError, match="shape or dtype"):
        panel.field_report(np.ones(3), np.ones(3, dtype=np.float32), atol=0)


def test_fixed_fallback_only_reuses_complete_primary_inputs(tmp_path):
    site = panel.SITES[0]
    wp, cp, rp, n = panel.output_paths(tmp_path, site, panel.PRIMARY_YEARS)
    assert n == 48
    assert wp == tmp_path / "weather" / site and cp == tmp_path / "cases" / site and rp == tmp_path / "control" / site
    w, c, r, n = panel.output_paths(tmp_path, site, panel.FALLBACK_YEARS)
    assert n == 20 and w == wp / "fallback20" and c == cp / "fallback20" and r == rp / "fallback20"
    wp.mkdir(parents=True)
    (wp / "run.json").write_text("{}")
    w, c, r, n = panel.output_paths(tmp_path, site, panel.FALLBACK_YEARS)
    assert n == 48 and w == wp and c == cp / "fallback20" and r == rp / "fallback20"
    cp.mkdir(parents=True)
    (cp / "case.json").write_text("{}")
    w, c, r, n = panel.output_paths(tmp_path, site, panel.FALLBACK_YEARS)
    assert n == 48 and w == wp and c == cp and r == rp / "fallback20"
    assert panel.fallback_allowed(panel.failure_kind("JaxRuntimeError: compact heat requires warm soil"))
    assert not panel.fallback_allowed(panel.failure_kind("MemoryError: cannot allocate"))
    assert not panel.fallback_allowed(panel.failure_kind("ValueError: non-consecutive source clock"))
    assert len(panel.SITES) == 4
