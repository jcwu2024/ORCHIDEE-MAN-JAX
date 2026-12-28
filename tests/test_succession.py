"""D12 launch and ledger checks. No physical model or device execution."""

import json

import pytest

from research.monthly_coarse_graining import succession_plan as plan
from research.monthly_coarse_graining import succession_run as run
from research.monthly_coarse_graining import succession_train as train


def test_plan():
    h = plan.history()
    assert [h["run"]["arms"][k]["step"] for k in plan.pool.ARMS] == [90, 91]
    old = plan.pool.groups("F")
    assert plan.schedule("S") == ("J", *old)
    assert plan.schedule("B") == ("F", *old)
    for n, key in enumerate(("F2", "F3"), 1):
        stage, seed, order = plan.schedule(key)
        assert stage == "F" and seed == 20263228 + n
        assert order != old[1] and order == plan.pool.groups(stage, n)[1]
        assert [len(v) for v in order] == [4] * 90 + [3]
    roster = plan.data.schedule()
    index = {"shards": {k: dict(sites=v) for k, v in roster.items()}}
    lookup = plan.shard_map(index)
    assert set(lookup) == set(plan.pool.pool())
    assert not set(lookup).intersection(plan.data.plan.DEV)
    index["shards"]["train-002"]["sites"][0] = roster["train-001"][0]
    with pytest.raises(ValueError, match="duplicate"):
        plan.shard_map(index)


def test_cursor(tmp_path):
    _, seed, order = plan.schedule("F2")
    cfg = dict(initial=90, stage="F", order=order, schedule=[50, 365, 50, 4, 1e-4], seed=seed)
    index = {"shards": {"k": {"sha256": "inputs"}}}
    lookup = dict.fromkeys(plan.pool.pool(), "k")
    args = tmp_path, cfg, index, lookup
    assert train.cursor(*args) == ([], None, 90)
    link = None
    for i in (1, 2):
        sites = order[i - 1]
        state = tmp_path / f"state-{i:03}-0.npz"
        state.write_bytes(bytes([i]))
        event = dict(attempted=True, updated=i == 1, begin=1, end=18250, segments=50, clock=876000, loss=[1] * 4)
        if i == 2:
            event.update(failure="gate")
        row = dict(
            batch=i,
            wall_s=1.2,
            cpu_s=1,
            read_s=0.1,
            peak={"peak_mib": 10},
            initial=89 + i,
            step=91,
            updates=int(i == 1),
            sites=sites,
            previous=link,
            file=state.name,
            state=plan.pool.digest(state),
            config=train.sha(plan.data.encoded(cfg)),
            inputs=dict.fromkeys(sites, "inputs"),
            records=[event],
        )
        file = train.batch_path(tmp_path, i)
        file.write_bytes(plan.data.encoded(row))
        link = plan.pool.digest(file)
    records, pin, count = train.cursor(*args)
    assert len(records) == 2 and pin == link and count == 91
    assert train.fit.summarize(records)["failed_batches"] == [2]
    with pytest.raises(ValueError, match="link"):
        train.cursor(tmp_path, dict(cfg, initial=0), index, lookup)
    with pytest.raises(ValueError, match="link"):
        train.cursor(tmp_path, cfg, {"shards": {"k": {"sha256": "different"}}}, lookup)
    row["records"][0]["failure"] = ""
    file.write_bytes(json.dumps(row).encode())
    with pytest.raises(ValueError, match="rejection"):
        train.cursor(*args)
    file.rename(train.batch_path(tmp_path, 3))
    with pytest.raises(ValueError, match="gap"):
        train.cursor(*args)
    train.batch_path(tmp_path, 3).rename(file)
    file.write_bytes(plan.data.encoded(records[1]))
    state.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        train.cursor(*args)


def test_process_lanes():
    assert run.choose({1, 2, 5, 7}, [], lambda x: x % 4) == [1, 2, 7]
    with pytest.raises(ValueError):
        run.choose({1, 2, 5}, [], lambda x: x % 4)
    with pytest.raises(ValueError):
        run.choose({1, 2}, [2, 3], lambda x: x)
    completed = []

    class Child:
        def __init__(self, job, cpu):
            self.name = run.identifier(job)
            self.cpu = cpu
            self.seen = False

        def poll(self):
            if not self.seen:
                self.seen = True
                return None
            return int(self.name in ("m96-F2-train", "intraday-F2-evaluate"))

        def wait(self):
            completed.append((self.name, self.cpu))
            return self.poll()

    status, events = run.dispatch(False, [0, 1, 2], Child, lambda: 100, lambda _: None)
    assert len(status) == 16 and len(events) == len(completed) * 2
    assert status["m96-F3-train"] == status["m96-F2-evaluate"] == status["m96-F3-evaluate"] == "blocked"
    assert status["m96-S-train"] == status["intraday-F3-evaluate"] == status["intraday-B-evaluate"] == 0
    assert ("intraday-B-train", 2) in completed
    assert len(set(completed)) == len(completed) == 13
    status, _ = run.dispatch(True, [4, 5], Child, lambda: 100, lambda _: None)
    assert status["m96-F1-evaluate"] == "blocked" and status["intraday-F1-evaluate"] == 0
