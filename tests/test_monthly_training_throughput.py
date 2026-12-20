import copy

import pytest

from research.monthly_coarse_graining import training_throughput as t


def measurements():
    steps = [dict(step=i, sha="check") for i in range(1, 11)]
    jobs = [dict(cpu=cpu, cpu_s=2, wall_s=2, history=steps) for cpu in t.CPUS]
    return [
        dict(mode=mode, wall_s=8 if mode == "queued" else 3, jobs=copy.deepcopy(jobs[::-1] if i == 3 else jobs))
        for i, mode in enumerate(t.PASSES)
    ]


def test_equal_work_uses_outer_elapsed_time():
    data = measurements()
    result = t.summary(data)
    assert result["speedup"] == pytest.approx(8 / 3)
    assert result["concurrent"]["updates"] == 80
    assert result["worker_cost_ratio"] == 1
    data[1]["jobs"][0]["history"][4]["sha"] = "corrupt"
    with pytest.raises(ValueError, match="gradient"):
        t.summary(data)


def test_exactly_four_distinct_placements():
    data = measurements()
    data[3]["jobs"][0]["cpu"] = 8
    with pytest.raises(ValueError, match="four"):
        t.summary(data)


def test_joint_history_compares_only_active_losses_and_exact_counts():
    keys = [["a", "base"], ["b", "vc90"]]
    truth = [dict(key=k, loss=0.2, parts=[0.0] * 15 + [1.0] * 2, stats=[0.0] * 9 + [1.0]) for k in keys]
    predicted = [dict(key=k, loss=0.2, parts=[0.0] * 15, stats=[0.0] * 9) for k in keys]
    ref = dict(examples=truth, loss=0.2, norm=0.5, update=0.1)
    assert t.check_step(ref, keys, predicted, 0.5, 0.1, True)["max_abs"] == 0
    predicted[1]["stats"][6] = 1e-12
    with pytest.raises(ValueError, match="step"):
        t.check_step(ref, keys, predicted, 0.5, 0.1, True)
