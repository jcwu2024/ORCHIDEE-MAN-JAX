"""D13 protocol and orchestration checks. No JAX executable or forecast."""

import numpy as np
import pytest

from research.monthly_coarse_graining import replicate_inputs as inputs
from research.monthly_coarse_graining import replicate_plan as plan
from research.monthly_coarse_graining import replicate_run as run
from research.monthly_coarse_graining import replicate_train as train


def test_history_and_seeds():
    doc = plan.history()
    assert [doc["packages"][arm + "-F3"]["restored"]["adam"] for arm in plan.pool.ARMS] == [272, 273]
    epochs = [plan.schedule(k) for k in plan.PARENT]
    assert [x["seed"] for x in epochs] == [20261228, 20262228, *range(20263228, 20263233)]
    assert all(len(x["order"][-1]) == 3 for x in epochs)
    assert len({plan.sha(plan.data.encoded(x["order"])) for x in epochs}) == len(epochs)
    assert plan.prior.schedule("F3")[2] == epochs[4]["order"]
    assert [len(q) for q in run.queues(["extend", "seeds"])] == [4, 4, 9, 9, 9, 9]
    for tasks in run.queues(["extend", "seeds"]):
        n, arm = tasks[0][:2]
        assert all(t[:2] == (n, arm) for t in tasks)
        assert [t[2] for t in tasks if t[3] == "train"] == list(plan.STEPS[plan.lane(n)])
        assert tasks[-1][3] == "eval"
    with pytest.raises(ValueError):
        plan.schedule("S")


def test_conditional_prefix():
    x = np.arange(20).reshape(1, 2, 10).astype("float64")
    val, rain = inputs.prefix({"sample.weather": x.copy()})
    assert np.array_equal(rain, [[7.0, 17.0]])
    x[:, :, 7] += 1
    assert inputs.prefix({"sample.weather": x.copy()})[0] == val
    x[:, :, 6] += 1
    assert inputs.prefix({"sample.weather": x.copy()})[0] != val


def test_rejected_pretrain_batch_and_gap(tmp_path):
    cfg = dict(plan.schedule("P"), initial=0, supplement=plan.EXTRA)
    index = {"shards": {"archive": {"sha256": "inputs"}}}
    sites = cfg["order"][0]
    lookup = dict.fromkeys(sites, "archive")
    path = tmp_path / "state-001-0.npz"
    path.write_bytes(b"stub")
    events = [
        dict(
            begin=365 * k + 1,
            end=365 * (k + 1),
            segments=5,
            attempted=k <= 4,
            updated=k < 4,
            loss=[0.5] * 8,
            failure="gate" if k >= 4 else "",
        )
        for k in range(50)
    ]
    row = dict(
        batch=1,
        initial=0,
        step=4,
        updates=4,
        sites=sites,
        previous=None,
        file=path.name,
        state=plan.pool.digest(path),
        config=plan.sha(plan.data.encoded(cfg)),
        inputs=dict.fromkeys(sites, "inputs"),
        supplement=plan.EXTRA,
        conditional=dict.fromkeys(sites, "digest"),
        records=events,
    )
    f = train.d12.batch_path(tmp_path, 1)
    f.write_bytes(plan.data.encoded(row))
    assert train.cursor(tmp_path, cfg, index, lookup)[2] == 4
    events[5]["attempted"] = True
    f.write_bytes(plan.data.encoded(row))
    with pytest.raises(ValueError, match="carry"):
        train.cursor(tmp_path, cfg, index, lookup)
    f.rename(train.d12.batch_path(tmp_path, 3))
    with pytest.raises(ValueError, match="gap"):
        train.cursor(tmp_path, cfg, index, lookup)


def test_separate_streams_and_wait():
    assert run.choose({0, 2, 3, 4, 5}, [], 4, lambda x: x % 5) == [0, 2, 3, 4]
    with pytest.raises(ValueError):
        run.choose({0, 2}, [0, 1], 2, lambda x: x)
    completed = []

    class Child:
        def __init__(self, job, cpu):
            self.task, self.cpu = run.identifier(job), cpu
            self.polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else int(self.task in ("s17-m96-P-train", "s17-intraday-J-eval"))

        def wait(self):
            completed.append(self.task)
            return self.poll()

    status, events = run.dispatch(
        run.queues(["seeds", "extend"]), list(range(4)), Child, available=lambda: 100, pause=lambda _: None
    )
    assert len(status) == 44 and len(events) == len(completed) * 2 and len(set(completed)) == 36
    assert status["s17-m96-F3-train"] == "blocked"
    assert status["s17-intraday-F3-eval"] == status["s71-m96-F3-eval"] == status["s43-intraday-F5-eval"] == 0
