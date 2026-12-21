"""Guard CPU attribution, accounting and four-worker overlap."""

from copy import deepcopy

import pytest

from research.monthly_coarse_graining import batch_resources as metrics


def timed(i, start=0):
    return dict(
        cpu=i,
        inputs="a",
        job=None,
        host="x",
        begin=-1,
        end=50,
        timing=dict(
            step=dict(
                warm_begin=start,
                warm_end=start + 6,
                warm=[dict(wall_s=v) for v in (1, 2, 3)],
                stats=dict(wall_s=dict(median=2)),
            )
        ),
    )


def test_real_overlap_subtracts_worker_skew():
    r = metrics.concurrency(timed(0), [timed(i, i) for i in range(4)], "step")
    assert r["four_s"] == 9 and r["overlap_s"] == 3
    assert r["steps_per_hour"] == 4800
    assert r["workers_over_single"] == pytest.approx(24 / 9)


@pytest.mark.parametrize("error", ["host", "job", "cpu", "missing", "shift", "timing"])
def test_invalid_concurrency_never_interpreted_as_parallel_speedup(error):
    rows = [timed(i, i) for i in range(4)]
    if error == "missing":
        rows.pop()
    elif error == "shift":
        rows[1] = timed(1, 10)
    elif error == "timing":
        broken = deepcopy(rows[0])
        broken["timing"]["step"]["warm"][1]["wall_s"] = 0.1
        rows[0] = broken
    else:
        rows[1][error] = 0 if error == "cpu" else "other"
    with pytest.raises(ValueError):
        metrics.concurrency(timed(0), rows, "step")


def test_charge_uses_all_four_allocated_cpus_for_whole_job():
    raw = "17629817|cnall|COMPLETED|0:0|4|200|2026-12-21T15:11:04|2026-12-21T15:11:05|2026-12-21T15:14:25|node"
    receipt = metrics.charge(raw)
    assert receipt["queue_s"] == 1
    assert receipt["estimated_yuan"] == pytest.approx(1 / 90)
    for old, new in (("COMPLETED", "FAILED"), ("200", "201"), ("|4|", "|1|"), ("17629817", "9999")):
        with pytest.raises(ValueError):
            metrics.charge(raw.replace(old, new))
