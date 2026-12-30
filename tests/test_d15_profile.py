"""Device trace accounting without JAX or profiling hardware."""

import gzip
import json

import pytest

from research.monthly_coarse_graining import d15_costs as costs
from research.monthly_coarse_graining import d15_device_archive as archive
from research.monthly_coarse_graining import d15_profile as profile
from research.monthly_coarse_graining import d15_telemetry as telemetry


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
        probe="fake",
        phase="A",
        width=8,
        models=1,
        years=5,
        pack_s=0.5,
        transfer_s=0.5,
        hot_s=1,
        lower_s=3,
        compile_s=7,
        setup_s=4,
        read_s=3,
    )
    row = costs.project(cpu, probe)
    assert row["updates"] == 460 and row["total_est_s"] == 180 + 35 + 120 + 20 + 2 * 460 + 4
    assert row["total_with_fresh_reader_s"] == row["total_est_s"] - 180 + 46 * 3
    assert row["cost_if_held_for_eval_cny"] > row["cost_if_released_before_eval_cny"]
    assert costs.project(dict(cpu, rejects=2), probe)["cpu_over_est"] is None
    with pytest.raises(ValueError):
        costs.project(cpu, dict(probe, width=16))


def test_bad_second_update_blocks_time_projection():
    pair = dict(control="r01-cpu-base-A-8", test="gpu", passed="True", step="1")
    ref = dict(probe="gpu", step="1", passed="True")
    assert costs.confirmed_probes([pair], [ref], []) == {"gpu"}
    assert not costs.confirmed_probes([pair], [], [])
    assert not costs.confirmed_probes([pair], [ref, dict(ref, step="2", passed="False")], [])
    assert not costs.confirmed_probes([pair], [ref], [dict(probe="gpu", failure="rejected")])


def test_telemetry_does_not_charge_slurm_steps_or_impute_short_warm_samples():
    lines = [
        "JobID|JobName|Partition|State|ExitCode|AllocCPUS|ElapsedRaw|TimelimitRaw|AllocTRES|NodeList|Submit|Start|End",
        "7|orchid-d15-v100|gnall|FAILED|1:0|2|60|90|billing=2,cpu=2,gres/gpu=1,node=1|n01|"
        "2026-12-30T15:00:01|2026-12-30T15:00:07|2026-12-30T15:01:07",
        "7.0|bash||FAILED|1:0|2|60",
    ]
    row = telemetry.allocation(lines, "7")
    assert row["queue_s"] == 6 and row["estimated_cny"] == pytest.approx(2.30 / 60)
    with pytest.raises(ValueError):
        telemetry.allocation([lines[0], lines[1].replace("billing=2", "billing=4")], "7")
    records = telemetry.samples(["20261230 15:00:08 0 91 C 87 3 - - 2345 test"])
    t = records[91][0][0]
    data = dict(
        config=dict(pid=91, key="pilot"),
        replays=[{}, dict(start=t - 0.1, stop=t + 0.1)],
        memory=dict(device=dict(peak_bytes_in_use=1)),
    )
    assert telemetry.activity(records, data)["warm_sm_pct"] is None
    data["replays"][1] = dict(start=t - 3, stop=t + 4)
    assert telemetry.activity(records, data)["warm_sm_pct"] == 87


def test_kernel_lookup_rejects_ambiguous_normalized_names(tmp_path):
    hlo = tmp_path / "warm.hlo.gz"
    text = ' %test.5 = s32[] add metadata={source_file="/p/q.py" source_line=10}\n'
    trace = {"groups": {"kernel": {"top": [{"op": "test_5"}]}}}
    hlo.write_bytes(gzip.compress(text.encode()))
    assert next(profile.locations(hlo, trace))["source"] == "q.py"
    hlo.write_bytes(gzip.compress((text + text.replace("test.5", "test_5")).encode()))
    assert next(profile.locations(hlo, trace))["source"] == ""


def test_device_archive_stays_inside_its_own_campaign():
    assert archive.safe("device/slurm/r03/d15-v100.sh")
    assert archive.safe("report/timings.tsv")
    for p in ("device/../review", "device/./entry", "C:/tmp", "data/train.zip", "device//tmp", "/logs/test"):
        assert not archive.safe(p)
