import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from jax_orchidee.driver.source_clock import SourceClockBinding, SourceClockRuntime
from research.monthly_coarse_graining.roll_audit import (
    FIELDS,
    compare_daily,
    compare_packets,
    daily_rows,
    numeric_metrics,
)


def row(day, clock, value=0.0):
    return dict(day=day, clock=clock, **dict.fromkeys(FIELDS, value))


def test_verified_daily_rejects_corrupt_bytes_and_wrong_clock(tmp_path):
    file = tmp_path / "days.jsonl"
    data = json.dumps(row(1, 48)).encode()
    file.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    assert daily_rows(file, sha, 1, 0, exact_schema=True) == [row(1, 48)]
    file.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="SHA256"):
        daily_rows(file, sha, 1, 0)
    with pytest.raises(ValueError, match="daily clock"):
        daily_rows(file, hashlib.sha256(file.read_bytes()).hexdigest(), 1, 48)


def test_daily_comparison_separates_roundoff_and_clock_error():
    reference = [row(1, 48, 0.1), row(2, 96, 0.2)]
    actual = [row(1, 48, 0.1), row(2, 96, 0.2 + 1e-13), row(3, 144)]
    report = compare_daily(actual, reference)
    assert report["days"] == 2 and report["all_close"]
    assert report["metrics"]["GPP"]["exact_elements"] == 1
    assert report["metrics"]["GPP"]["worst_day"] == 2
    actual[1]["clock"] = 97
    with pytest.raises(ValueError, match="comparison clock"):
        compare_daily(actual, reference)


def test_numeric_packet_metrics_preserve_nan_mask_and_exactness():
    a = np.array([np.nan, 0.1, 0.2])
    b = np.array([np.nan, 0.1, 0.2 + 1e-12])
    assert numeric_metrics(a, a)["identical_bytes"]
    close = numeric_metrics(a, b)
    assert close["close"] and not close["exact"] and close["exact_elements"] == 2
    with pytest.raises(ValueError, match="NaN mask"):
        numeric_metrics(a, np.nan_to_num(b))


def test_packet_comparison_nested_leaves_and_native_run_identity():
    def packet(run_id, a):
        binding = SourceClockBinding(run_id, "noleap", 715765.0, 1800.0, 715765, 0.0, 0)
        return SimpleNamespace(
            tstep=47,
            source_clock_runtime=SourceClockRuntime(binding, 48, 0, 1),
            fields_by_component={"component": {"nested": {"a": a, "b": np.ones(2)}}},
            provenance_by_component={"component": ("source",)},
        )

    result = compare_packets(packet("first", np.array(1.0)), packet("second", np.array(1.0 + 1e-12)))
    assert result["named_fields"] == 1 and result["compared_fields"] == 2
    assert result["exact_fields"] == 1 and result["all_numeric_fields_close"]
    assert result["cursor_equal"] and result["binding_equal_without_id"]
    assert not result["clock_equal"] and not result["full_close"]
