"""Offline checks for the three-seed D14 speed comparison. No JAX device."""

from datetime import datetime, timezone

import numpy as np
import pytest

from research.monthly_coarse_graining import sapling_trio_check as trio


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
