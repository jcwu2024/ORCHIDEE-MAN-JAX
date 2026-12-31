"""Free test-node checks on a few real training inputs. No test hook enters production."""

import json
from time import perf_counter

import jax
import numpy as np

from ..d16.epoch import state_id
from . import checkpoint, device, engine, isolation, plan, workflow
from .split import require


class PoisonFirst:
    """Inject a nonfinite signal after authentication in a disposable device copy.

    Fault the last day for one or both lanes. This tests prediction failure
    handling, never changes a source record or disables a physical check.
    """

    def __init__(self, runner, bad):
        self.inner = runner
        self.size = runner.size
        self.replay = runner.replay
        self.run = runner.run
        self.bad = bad
        self.transfers = []

    def transfer(self, rows):
        (x, mask), time = self.inner.transfer(rows)
        if not self.transfers:
            met = x.days.met.at[self.bad :, -1, 0, 0].set(np.nan)
            x = x._replace(days=x.days._replace(met=met))
        self.transfers.append(len(rows))
        return (x, mask), time


def compare_state(a, b):
    left, right = jax.device_get((a, b))
    result = {}
    for key in a._fields:
        x, y = (np.asarray(getattr(s, key)) for s in (left, right))
        require(np.isfinite(x).all() and np.array_equal(x, y), "different " + key)
        result[key] = float(np.max(np.abs(x - y)))
    return result


def control(db, info, home, *, replay="nested"):
    require(jax.default_backend() == "cpu" and db.group == "train", "CPU pilot")
    cpu, norm = device.control()
    runner = engine.Engine(norm, 2, replay=replay)
    require(state_id(runner.initial) == cpu["initial"], "wrong seed state")
    first = cpu["epochs"][0]["rows"][0]
    block = [tuple(key) for key in first["attempted"]]
    x, m = workflow.read_batch(db, block)
    require(m["teacher"] == first["teacher"], "changed receipts")
    runner.compile_for(x[0])
    print("compiled", replay, runner.build, flush=True)
    t = perf_counter()
    after = isolation.attempt(runner, runner.initial, x, m, first["lr"])
    require(m["accepted"] and "rejected" not in m, "clean fast path")
    info.update(
        agreement=device.compare(cpu, after, m),
        control=device.CPU,
        control_row=m,
        replay=replay,
        build=runner.build,
        control_wall_s=perf_counter() - t,
        initial=state_id(runner.initial),
    )
    print("control", m["compute_s"], info["agreement"], flush=True)
    require(info["agreement"]["matched"], "control mismatch")
    if replay != "nested":
        # Require sensitivity at day zero. Also compare the full 5-year reverse result.
        require(all(t > 0 for t in m["initial_gradient"]), "zero input sensitivity")
        info.update(count=2, passed=2)
        return
    stats = json.loads((device.ROOT / "normalization.json").read_bytes())
    binding = workflow.identity(
        info["code"], jax.devices()[0].device_kind, stats, list(map(tuple, cpu["binding"]["keys"])), 2, True
    )
    binding["procedure"] = "test_poison_last_lane_once"
    blocks = plan.order(binding["keys"], 2, 0)
    require(blocks[0] == block and len(blocks[1]) == 1, "control sequence")

    # Honest one-window reference. It is padded from this good member only.
    arrays, _ = runner.transfer(x[:1])
    single, one = runner.run(runner.initial, arrays, 1, first["lr"])
    require(one["accepted"], "single reference")
    fault = PoisonFirst(runner, 1)
    prefix = []
    rescued, audit = workflow.execute(db, fault, home, binding, plan.start(), runner.initial, prefix, stop_after=1)
    row = prefix[0]
    require(
        fault.transfers == [2, 1]
        and row["updated"] == row["supported"][:1]
        and row["failed"][0]["key"] == row["supported"][1]
        and row["rejected"]["loss"] is None
        and row["rejected"]["gradient"] is None,
        "NaN lane not isolated",
    )
    require(audit["isolated"] == audit["rescued_batches"] == audit["actual_updates"] == 1, "coverage")
    require(
        row["gradient"] == one["gradient"]
        and row["initial_gradient"] == one["initial_gradient"]
        and row["components"] == one["components"]
        and row["loss"] == one["loss"],
        "clean-only loss or gradient",
    )
    # Equality of first moments plus the pre-clip norm checks the complete gradient vector.
    equality = compare_state(rescued, single)
    recovered, schedule, rows, head = checkpoint.restore(home, binding, runner.initial)
    require(head["cursor"] == 1 and not head["final"] and schedule == plan.start(), "prefix cursor")
    compare_state(recovered, single)
    # Continuous clean-only reference for the one-real-member tail.
    tail, _ = workflow.read_batch(db, blocks[1])
    arrays, _ = runner.transfer(tail)
    right, reference = runner.run(single, arrays, 1, plan.rate(schedule, 2, 1))
    require(reference["accepted"], "tail reference")
    result, done = workflow.execute(db, runner, home, binding, schedule, recovered, rows)
    final, _, saved, head = checkpoint.restore(home, binding, runner.initial)
    require(head["cursor"] == 2 and head["final"] and saved == rows and int(final.step) == 2, "end cursor")
    require(
        len(rows[1]["updated"]) == 1
        and done["counts"]["updated"]["windows"] == 2
        and done["counts"]["attempted"]["windows"] == 3,
        "tail counted incorrectly",
    )
    resume = compare_state(final, right)
    compare_state(final, result)
    print("isolated", equality, resume, done["counts"], flush=True)
    # Entirely invalid, in its own clean directory. Nothing may be committed.
    bad = home / "blocked"
    bad.mkdir()
    initial_id = state_id(rescued)
    try:
        workflow.execute(db, PoisonFirst(runner, 0), bad, binding, plan.start(), runner.initial, [])
    except isolation.Stop as e:
        require("no valid prediction" in str(e), "wrong stop reason")
    else:
        raise ValueError("all-failed batch committed")
    (note,) = bad.glob("blocked-*.json")
    blocked = json.loads(note.read_bytes())
    require(
        blocked["cursor"] == blocked["previous_step"] == 0
        and len(blocked["attempt"]["failed"]) == 2
        and not blocked["attempt"]["updated"]
        and not (bad / "head.json").exists()
        and state_id(runner.initial) == cpu["initial"]
        and state_id(rescued) == initial_id,
        "invalid commit",
    )
    info.update(
        count=5,
        passed=5,
        first_replay=equality,
        continuous_tail=resume,
        attempt=prefix[0],
        complete=done,
        restored=head,
        block=note.name,
        block_reason=blocked["error"],
        final_step=int(final.step),
    )


def transfer_check(db, info, home):
    """One non-promotable prefix, real resume, one cold 50-year training-site forecast."""
    from ..forge_pool import digest
    from . import evaluate, source

    require(db.group == "train" and db.readers == 2 and jax.default_backend() == "cpu", "migration probe")
    cpu, norm = device.control()
    runner = engine.Engine(norm, 2)
    keys = list(map(tuple, cpu["binding"]["keys"]))
    require(state_id(runner.initial) == cpu["initial"], "initialization")
    stats = json.loads((device.ROOT / "normalization.json").read_bytes())
    binding = workflow.identity(info["code"], jax.devices()[0].device_kind, stats, keys, 2, True)
    binding["readers"] = 2
    schedule = plan.start()
    rows = []
    prefix, before = workflow.execute(db, runner, home, binding, schedule, runner.initial, rows, stop_after=1)
    match = device.compare(cpu, prefix, rows[0])
    require(match["matched"] and rows[0]["teacher"] == cpu["epochs"][0]["rows"][0]["teacher"], "first real step")
    start, schedule, rows, h0 = checkpoint.restore(home, binding, runner.initial)
    require(h0["cursor"] == 1 and not h0["final"] and state_id(start) == state_id(prefix), "first restore")
    final, after = workflow.execute(db, runner, home, binding, schedule, start, rows)
    restored, _, saved, h1 = checkpoint.restore(home, binding, runner.initial)
    require(
        h1["cursor"] == 2 and h1["final"] and rows == saved and state_id(final) == state_id(restored), "last restore"
    )
    require(
        after["actual_updates"] == 2 and after["counts"]["updated"]["windows"] == 3 and not after["isolated"],
        "coverage",
    )
    old = device.ROOT / "epoch-01.npz"
    require(digest(old) == cpu["segments"][1]["saved"][-1]["sha"], "legacy pilot endpoint")
    with np.load(old, allow_pickle=False) as z:
        delta = {k: float(np.max(np.abs(z[k] - v))) for k, v in jax.device_get(restored)._asdict().items()}
    require(all(0 <= x <= 1e-8 for x in delta.values()), "post-resume AdamW drift")
    print("migrated", match, delta, flush=True)
    score = source.Source("train", score_training=True, readers=2)
    result = evaluate.assess(
        score, evaluate.Forecast(runner.norm, 1), runner.unpack(restored.weights), training_case="311.0-121.0"
    )
    require(result["passed"] == result["count"] == 1 and result["training_probe"], "training-site evaluation")
    info.update(
        count=4,
        passed=4,
        binding=binding,
        first=match,
        second_max_abs=delta,
        prefix=h0,
        restored=h1,
        before=before,
        after=after,
        build=runner.build,
        forecast=result,
        control=device.CPU,
    )
