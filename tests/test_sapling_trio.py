"""Offline checks for the three-seed D14 speed comparison. No JAX device."""

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from research.monthly_coarse_graining import sapling_release as release
from research.monthly_coarse_graining import sapling_trio_check as trio


def test_only_one_scheduled_card_and_one_separate_attempt():
    reserve = trio.trio.reserved
    e = dict(
        SAPLING_RESERVED="1",
        SAPLING_ENV="gpu",
        SLURM_JOB_PARTITION="gnall",
        SLURM_JOB_ID="123",
        SLURM_STEP_ID="0",
        SLURM_JOB_NUM_NODES="1",
        SLURM_NTASKS="1",
        SLURM_CPUS_PER_TASK="2",
        SAPLING_GPU_INDEX="6",
        CUDA_VISIBLE_DEVICES="0",
    )
    args = ("ibc13b03n04", "trio-gpu-all-90", "all")
    assert reserve(e, *args)["SAPLING_GPU_INDEX"] == "6"
    assert reserve({}, "ibtest01", "trio-cpu-43-01", "43") is None
    for k, x in (
        ("SLURM_JOB_ID", ""),
        ("SLURM_JOB_PARTITION", "cnall"),
        ("CUDA_VISIBLE_DEVICES", "1,2"),
        ("SLURM_CPUS_PER_TASK", "8"),
        ("SLURM_ARRAY_TASK_ID", "0"),
        ("SAPLING_RESERVED", "0"),
    ):
        with pytest.raises(ValueError):
            reserve(e | {k: x}, *args)
    for host in ("ibtest01", "ibc13b02n04", "cln01"):
        with pytest.raises(ValueError):
            reserve(e, host, *args[1:])
    with pytest.raises(ValueError):
        reserve(e, args[0], "trio-gpu-all-01", "all")


def test_gpu_probe_is_charged_separately_even_if_it_fails(tmp_path):
    path = tmp_path / "receipts"
    path.mkdir()
    intent = dict(partition="gnall", cwd="here", driver="a", script="b", ceiling_cny=0.60)
    record = dict(
        intent,
        job="17794570",
        allocation={"gres/gpu": "1", "cpu": "2", "billing": "2"},
        elapsed_s=360,
        estimate_cny=0.23,
        state="FAILED",
    )
    for k, row in (("gpu-actual", record), ("gpu-intent", intent), ("production-time", {})):
        (path / (k + ".json")).write_text(json.dumps(row))
    r = release.probe_budget(tmp_path, dict(cwd="here", estimated_cny=2.0))
    assert r["combined_estimate_cny"] == 2.23 and r["passed"] is None
    record["estimate_cny"] = 0.22
    (path / "gpu-actual.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="GPU subledger"):
        release.probe_budget(tmp_path, dict(cwd="here", estimated_cny=2.0))


def test_three_parallel_cpu_steps_are_not_a_serial_baseline():
    items = [
        dict(
            host="test",
            core=i,
            start=i / 10,
            cold_s=60.0 + i,
            kernel_s=25.0 + i,
            hot_with_read_s=30.0 + i,
            estimate_fit_h=1.0,
        )
        for i in range(3)
    ]
    result = trio.concurrent(items)
    assert result["cold_s"] == pytest.approx(62.2)
    assert result["kernel_s"] == 27.0 and result["hot_with_read_s"] == 32.0
    items[2]["start"] = 65
    with pytest.raises(ValueError, match="concurrent"):
        trio.concurrent(items)
    items[2]["core"] = items[1]["core"]
    with pytest.raises(ValueError, match="cores"):
        trio.concurrent(items)


def test_gradients_and_non_float_state_cannot_be_hidden_by_equal_weights():
    v = dict(weights_0=np.array([0.9]), adam_0=np.array(91), carry_0=np.array([True]), grad_0=np.array([1.0]))
    left, right = trio.formal_vectors(v, {"leaf0": v["weights_0"], "leaf1": v["adam_0"]})
    assert trio.comparison(17, "formal", "cpu", left, right)["passed"]
    for k, bad in [("carry_0", np.array([False])), ("grad_0", np.array([1.1])), ("adam_0", np.array(92))]:
        assert not trio.comparison(17, "cpu", "gpu", v, v | {k: bad})["passed"]
    with pytest.raises(ValueError, match="layout"):
        trio.formal_vectors(v, {"leaf0": v["weights_0"]})


def test_pmon_uses_utc_plus_eight_and_excludes_other_processes(tmp_path):
    t = datetime(2026, 12, 29, 16, 59, 0, tzinfo=timezone.utc).timestamp()
    row = dict(runtime={"pid": 135}, raw=[dict(start=t + i, stop=t + i + 0.7) for i in range(51)])
    log = tmp_path / "pmon.log"
    log.write_text(
        "20261230 00:59:01 0 135 C 1 1 - - 40 python\n"
        "20261230 00:59:10 0 135 C 95 10 - - 390 python\n"
        "20261230 00:59:10 0 136 C 10 10 - - 998 python\n"
        "20261230 00:59:32 0 135 C 91 10 - - 400 python\n"
    )
    result = trio.occupancy(log, row)
    assert (
        result["samples"] == 2
        and result["hot_sm_mean"] == 93
        and result["peak_mib"] == 400
        and result["other_pids"] == 1
    )
