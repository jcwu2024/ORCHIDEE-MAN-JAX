"""Check that D4 never loads an out-of-scope or failed physical case."""

import pytest

from research.monthly_coarse_graining import growth_dev as dev
from research.monthly_coarse_graining.fit_horizon import write


def test_fixed_original_roster(tmp_path):
    assert len(dev.ORDER) == len(set(dev.ORDER)) == 8
    assert dev.ORDER[2] == "229.0-117.0"
    assert dev.status(tmp_path, dev.ORDER[0])["status"] == "pending"
    with pytest.raises(ValueError, match="outside the fixed development roster"):
        dev.load(tmp_path, "021.0-111.0")


def test_failed_cold_case_preserves_historical_failure(tmp_path):
    site = dev.ORDER[2]
    folder = tmp_path / site / "attempt-01"
    folder.mkdir(parents=True)
    previous = {"original_status": "failed", "original_reason": "warm branch in 1963 run"}
    write(
        folder / "failure.json",
        dict(
            site=site,
            phase="physical",
            reason="daily transition",
            error_type="ValueError",
            history=previous,
            calls=[{"clock": 17520}],
        ),
    )
    result = dev.status(tmp_path, site)
    assert result["status"] == "failed" and result["history"] == previous
    assert result["last_integrated_clock"] == 17520 and result["reason"] == "daily transition"
    with pytest.raises(ValueError, match="failed stage"):
        dev.load(tmp_path, site)
