"""No device work. The actual update and cross-process recovery run on a free CPU node."""

import copy
from dataclasses import asdict

import pytest

from research.monthly_coarse_graining import d15_plan as plan
from research.monthly_coarse_graining import d15_run as run
from research.monthly_coarse_graining import d15_train as train
from research.monthly_coarse_graining.delivery_capture import sha


def test_child_uses_checked_glibc_wrapper():
    # sys.executable loses the loader's --library-path on Explore1000.
    py = plan.RT / "outputs/reviews/c108-359-2y/compat-jax0101-v1/python"
    assert run.child("check-02", "pause", "A1") == [str(py), "-B", "-u", "-m", run.MODULE, "check-02", "pause", "A1"]
    assert run.child("train-01", "eval", "A15")[0] == str(py)


def test_calendar():
    assert plan.pool.digest(plan.pool.HERE / "D15_PROTOCOL.md") == plan.CONTRACT
    assert plan.INIT == 101 and list(plan.STAGES) == [f"P{i + 1}" for i in range(5)] + [f"A{i + 1}" for i in range(15)]
    assert plan.prev("A1", False) == "P5" and plan.prev("A1", True) == "P1"
    orders = set()
    for k in plan.STAGES:
        spec, sites = plan.schedule(k)
        assert len(sites) == 46 and sorted(sum(sites, [])) == sorted(plan.pool.pool())
        assert spec.years == 50 and spec.batch == 8
        assert (spec.step_years, spec.detach_days, spec.opportunities) == (
            (1, 73, 2300) if k[0] == "P" else (5, 365, 460)
        )
        orders.add(tuple(sum(sites, [])))
    assert len(orders) == 20
    assert plan.TOTAL == 6900
    assert plan.learning_rate(0) == pytest.approx(1e-4)
    assert plan.learning_rate(6899) == pytest.approx(1e-5)
    assert all(plan.learning_rate(i + 1) < plan.learning_rate(i) for i in range(6899))
    assert list(map(len, plan.schedule("A1", True)[1])) == [8, 3]


def test_failure_never_improves_score():
    rows = [
        dict(
            site=s,
            model="A1",
            reference="compact",
            mode="strict",
            paired=int(i < 63),
            missing="" if i < 63 else "no reference",
            success=1,
            **{k: 200.0 for k in plan.SCALES},
        )
        for i, s in enumerate(plan.data.plan.DEV)
    ]
    before = plan.selection(rows)
    rows[8].update(success=0, paired=0)
    assert plan.selection(rows)["score"] > before["score"]
    with pytest.raises(ValueError):
        plan.selection(rows[1:])


def test_choice_and_stop():
    xs = [dict(key="A" + str(i + 1), score=x) for i, x in enumerate([0.8, 0.75, 0.7, 0.6, 0.63, 0.63, 0.66, 0.70])]
    assert plan.rank(xs) == xs[3]
    assert plan.deteriorating(xs)
    assert not plan.deteriorating(xs[:-1])
    xs[-1]["score"] = 0.61
    assert not plan.deteriorating(xs)


def test_partial_batch_and_failed_carry():
    spec = asdict(plan.STAGES["A1"])
    cfg = dict(order=[["a"]], schedule=spec)
    r = dict(
        batch=1,
        sites=["a"],
        initial=1,
        step=2,
        updates=1,
        previous="x",
        inputs={"a": "h"},
        loss=1.0,
        config=sha(plan.data.encoded(cfg)),
    )
    d = r["detail"] = dict(
        phase="A",
        epoch=1,
        rate=str(plan.Cosine()),
        stations=1,
        years=50,
        begin_count=[1],
        end_count=[2],
        opportunities=10,
        step_count=[1],
    )
    d["segments"] = [
        dict(
            offset=365 * i,
            index=i + 1,
            cold=i == 0,
            weight=0,
            clock=17520 * (i + 1),
            loss=[[1.0]],
            alive=[i < 5],
            balance=[[0.0]],
            reasons=[None if i < 5 else "day guard"],
        )
        for i in range(10)
    ]
    d["intervals"] = [
        dict(
            year=5 * (i + 1),
            updated=[i == 0],
            segments=5,
            count=[2],
            grad_norm=[[1.0]],
            step_norm=[[1e-5]],
            learning_rate=plan.learning_rate(1),
        )
        for i in range(10)
    ]

    def check(row):
        return train.validate(row, cfg, 1, 1, "x", {"shards": {"unit": {"sha256": "h"}}}, {"a": "unit"})

    assert check(r) == 2
    for k, v in [("previous", "bad"), ("initial", 0), ("step", 3)]:
        with pytest.raises(ValueError):
            check(dict(r, **{k: v}))
    for k, v in [("weight", 1.0), ("clock", 0), ("balance", [[1e-7]])]:
        bad = copy.deepcopy(r)
        bad["detail"]["segments"][4][k] = v
        with pytest.raises(ValueError):
            check(bad)
    bad = copy.deepcopy(r)
    bad["detail"]["intervals"][2]["updated"] = [True]
    with pytest.raises(ValueError):
        check(bad)
