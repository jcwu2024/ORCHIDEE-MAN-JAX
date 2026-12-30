"""Device trace accounting without JAX or profiling hardware."""

import gzip
import json

import pytest

from research.monthly_coarse_graining import d15_costs as costs
from research.monthly_coarse_graining import d15_profile as profile


def test_gpu_streams_may_overlap_host_and_hlo_tracks(tmp_path):
    events = [dict(ph="M", name="process_name", pid=1, args=dict(name="/device:GPU:0"))]
    for i, label in enumerate(["Stream #1", "Stream #2", "XLA Ops"]):
        events.append(dict(ph="M", name="thread_name", pid=1, tid=i, args=dict(name=label)))
    for i, (k, t, d) in enumerate([("kern", 2, 10), ("Memcpy H2D", 8, 10), ("jit", 1, 30)]):
        events.append(dict(ph="X", name=k, pid=1, tid=i, ts=t, dur=d))
    events.extend(
        [
            dict(ph="X", name="cuStreamSynchronize", pid=2, tid=3, ts=5, dur=16),
            dict(ph="X", name="cudaStreamWaitEvent", pid=2, tid=3, ts=21, dur=1),
        ]
    )
    path = tmp_path / "warm.trace.json.gz"
    path.write_bytes(gzip.compress(json.dumps(dict(traceEvents=events)).encode()))
    details = profile.read(path)
    assert details["device_active_us"] == details["device_span_us"] == 16
    assert details["groups"]["kernel"]["count"] == 1
    assert details["groups"]["host_sync"]["busy_us"] == 16
    assert details["groups"]["host_api"]["busy_us"] == 1


def test_no_cupti_is_unobserved_not_zero():
    report = profile.analyze([dict(ph="X", pid=1, tid=0, ts=5, dur=20, name="jit")])
    assert not report["device_streams_observed"]
    assert report["device_active_us"] is None
    assert profile.occupied([(0, 9), (1, 3), (10, 14), (13, 14)]) == 13


def test_model_epoch_projection_keeps_read_once_and_excludes_changed_batch():
    cpu = dict(key="A1", input_s=180, outside_batch_s=35, fit_runtime_s=2000, eval_s=120, rejects=0)
    probe = dict(
        probe="fake", phase="A", width=8, models=1, years=5, pack_s=0.5, transfer_s=0.5, hot_s=1, lower_s=3, compile_s=7
    )
    row = costs.project(cpu, probe)
    assert row["updates"] == 460 and row["total_est_s"] == 180 + 35 + 120 + 20 + 2 * 460
    assert costs.project(dict(cpu, rejects=2), probe)["cpu_over_est"] is None
    with pytest.raises(ValueError):
        costs.project(cpu, dict(probe, width=16))
