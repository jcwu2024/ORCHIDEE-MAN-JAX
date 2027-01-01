"""Single D18-01 exploratory allocation and non-promotable CPU smoke test."""

import fcntl
import os
from time import perf_counter

import jax
import numpy as np

from ..d17 import c_config, engine, evaluate, isolation, plan, route, source, split, train, workflow
from ..d17.split import require
from . import candidate, frozen, stability
from . import fit_plan as fp
from . import fit_state as fs
from . import fit_stream as stream


def preflight():
    binding, norm = frozen.settings()
    vector, _ = frozen.endpoint(6, binding)
    start = frozen.sealed("validation-06.json")["results"]
    require(
        start["strict"] == start["passed"] == 67 and abs(start["score"] - 0.43395) < 1e-5, "incorrect initial selection"
    )
    index = route.read(route.OUT / "routes", "train", source.RELEASE)
    c_config.verify_training(index, source.RELEASE)
    require(
        len(index) == 535
        and len(split.groups()["validation"]) == 67
        and binding["batch"] == fp.BATCH
        and binding["keys"] == list(map(list, plan.population()))
        and fp.LR == candidate.LR
        and stability.WATER_DAYS == 1
        and stability.CARBON_DAYS == 365,
        "geometry or scales",
    )
    require(jax.config.jax_enable_x64 and c_config.WEIGHTS == (0.2,) * 5, "precision or loss")
    for e in range(1, 4):
        blocks = fp.order(e)
        print("order", e, fp.PINS[e - 1], len(blocks), len(blocks[-1]), flush=True)
    print("D18-01", os.environ["D18_REF"], frozen.PIN["epoch-06.npz"], start["score"], flush=True)
    return vector, norm, start


def protocol(smoke, initial):
    return dict(
        kind="D18-01-smoke" if smoke else "D18-01",
        smoke=list(smoke),
        source=source.RELEASE,
        teacher=route.BIND,
        split=split.PIN,
        physical=route.BIND["physical"],
        code=os.environ["D18_REF"],
        parent=frozen.REV,
        source_weights=frozen.PIN["epoch-06.npz"],
        stats=frozen.PIN["normalization.json"],
        scale=c_config.binding(),
        fresh=fs.stamp(initial),
        architecture="D17",
        lr=fp.LR,
        decay=engine.DECAY,
        adam="new",
        epochs=fp.EPOCHS,
        seeds=list(range(fp.SEED, fp.SEED + fp.EPOCHS)),
        orders=list(fp.PINS),
        batch=fp.BATCH,
        width=3 if smoke else fp.BATCH,
        evaluation_batch=1 if smoke else 16,
        readers=2,
        clip=1.0,
        policy=isolation.POLICY,
        water_days=1,
        carbon_days=365,
        update_days=1825,
        jax=jax.__version__,
        x64=True,
        device=jax.devices()[0].device_kind,
    )


def cpu_trial(home, db, runner, binding, state):
    # Two real in-scope sites at the same starting point as the accepted D18 CPU pilot,
    # masked into three lanes. Test the true 23/32 remainder without compiling 32 CPU trajectories.
    keys = fp.order(1)[-10]
    examples, row = workflow.read_batch(db, keys)
    batch, mask, origin, _ = stream.pack(list(enumerate(examples)), None, 32)
    require(row["supported"] == list(map(list, keys)) and int(mask.sum()) == 23 and not mask[23:].any(), "tail")
    for a in jax.tree.leaves(batch):
        np.testing.assert_array_equal(a[23:], np.repeat(a[22:23], 9, axis=0))
    np.testing.assert_array_equal(origin, 0.0)
    del examples, batch
    _, _, _, meta = stream.execute(db, runner, home, binding, 1, state, None, [], stop=1)
    restored, carry, record, pin = fs.restore(home, binding)
    require(meta == pin and pin["cursor"] == 1 and pin["step"] == 1 and pin["carry"] == fs.digest(carry), "lost cursor")
    _, _, _, final = stream.execute(db, runner, home, binding, 1, restored, carry, record["rows"], stop=2)
    after, carry, record, pin = fs.restore(home, binding)
    require(pin == final and pin["step"] == pin["cursor"] == 2 and record["audit"]["used"] == 4, "CPU prefix")
    for row, loss, norm in zip(
        record["rows"],
        [0.05214918827387752, 0.06079214425609008],
        [0.06670513253894782, 0.05809677863076739],
        strict=True,
    ):
        np.testing.assert_allclose(row["loss"], loss, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(row["gradient"], norm, rtol=1e-4, atol=1e-8)
    forecast = evaluate.Forecast(runner.norm, 1)
    check = evaluate.assess(
        source.Source("train", score_training=True, readers=2),
        forecast,
        runner.unpack(after.weights),
        training_case=binding["smoke"][0],
    )
    require(check["training_probe"] and check["passed"] == check["count"] == 1, "forecast trial")
    train.sealed(
        home / "smoke.json",
        dict(
            build=runner.build,
            tail=list(map(list, keys)),
            mask=mask.tolist(),
            first=meta,
            second=final,
            prefix=record["audit"],
            validation=check,
            promotable=False,
        ),
    )
    print("CPU smoke and restore OK", final["step"], final["carry"], check["score"], flush=True)


def judge(home, epoch, meta, weights, validation, forecast, schedule):
    path = home / f"validation-{epoch:02}.json"
    if path.exists():
        prior = train.recover(path)
        require(prior["weights"] == meta["sha256"], "validation endpoint")
        result = prior["results"]
        elapsed = prior["wall_s"]
    else:
        t = perf_counter()
        result = evaluate.assess(validation, forecast, weights)
        elapsed = perf_counter() - t
    require(not result["training_probe"] and set(result["rows"]) == set(validation.stations), "all validation members")
    if any(f["category"] == "teacher_read" for f in result["failures"].values()):
        train.sealed(home / f"integrity-{epoch:02}.json", dict(weights=meta["sha256"], results=result))
        raise ValueError("reference integrity failure")
    decision = plan.decide(schedule, 170, result)
    require(decision["epoch"] == epoch and decision["accepted"] == meta["step"], "epoch decision")
    signed = dict(weights=meta["sha256"], results=result, wall_s=elapsed, next=decision)
    if path.exists():
        require(signed == prior, "decision mismatch")
    else:
        train.sealed(path, signed)
    print(
        "validation", epoch, result["strict"], result["passed"], result["score"], elapsed, result["metrics"], flush=True
    )
    return decision, result


def campaign(home, db, runner, binding, initial, start):
    validation = source.Source("validation", readers=2)
    forecast = evaluate.Forecast(runner.norm, binding["evaluation_batch"])
    schedule = plan.start()
    schedule["best"] = dict(
        epoch=-1, score=start["score"], passed=start["passed"], station_scores=start["station_scores"]
    )
    selected = dict(epoch=0, score=start["score"], pin=binding["source_weights"], strict=67)
    state, carry, record, meta = initial, None, None, None
    if (home / "head.json").exists():
        state, carry, record, meta = fs.restore(home, binding)
    for epoch in range(1, fp.EPOCHS + 1):
        if meta is not None and (meta["epoch"] > epoch or (meta["epoch"] == epoch and meta["final"])):
            # Reconstruct the same decisions if recovery fell between epoch and validation receipts.
            end = train.recover(home / f"epoch-{epoch:02}.json")
            done, _, _ = fs.read_file(home, binding, end)
            params = runner.unpack(jax.device_put(done.weights))
        else:
            rows = record["rows"] if record and record["epoch"] == epoch else []
            initial_cursor = len(rows)
            t = perf_counter()
            stream.execute(db, runner, home, binding, epoch, state, carry, rows)
            state, carry, record, meta = fs.restore(home, binding)
            require(meta["final"] and carry is None and int(state.step) == epoch * 170, "endpoint")
            end = meta
            params = runner.unpack(state.weights)
            train.sealed(
                home / f"fit-{epoch:02}.json",
                dict(
                    weights=meta["sha256"],
                    audit=record["audit"],
                    build=runner.build,
                    wall_s=perf_counter() - t,
                    initial_cursor=initial_cursor,
                ),
            )
        schedule, metrics = judge(home, epoch, end, params, validation, forecast, schedule)
        if metrics["strict"] == 67 and metrics["score"] < selected["score"]:
            selected = dict(epoch=epoch, score=metrics["score"], pin=end["sha256"], strict=67)
        train.sealed(
            home / "selection.json",
            dict(strict_recommendation=selected, original_best=schedule["best"]["epoch"] + 1, last=end),
        )
        if schedule["stop"]:
            break
    return selected


def main(mode, home):
    require(mode in ("fit-check", "fit-smoke", "fit-three"), "mode")
    vector, norm, start = preflight()
    if mode == "fit-check":
        return
    smoke = mode == "fit-smoke"
    require(
        (smoke and not os.environ["SLURM_JOB_ID"] and jax.default_backend() == "cpu")
        or (
            not smoke
            and os.environ["SLURM_JOB_PARTITION"] == "gnall"
            and os.environ["SLURM_JOB_ID"]
            and jax.default_backend() == "gpu"
            and "V100" in jax.devices()[0].device_kind
            and home.name == "run-01"
        ),
        "unauthorized execution",
    )
    initial = stream.fresh(vector)
    binding = protocol(candidate.PILOT[:2] if smoke else (), initial)
    require(
        binding["fresh"] == "ad1bd29aa3d997d232cf84ef43aa5963a733cb0667fed6c7c2894914f9aff354",
        "expected E6 plus zero moments",
    )
    manifest = home / "binding.json"
    with (home / "fit.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            require(train.recover(manifest) == binding, "changed run or schedule")
        else:
            require(not (home / "head.json").exists(), "restart missing binding")
            train.sealed(manifest, binding)
        db = source.Source("train", readers=2)
        require(db.keys == plan.population(), "different membership")
        runner = stream.Runner(norm, binding["width"])
        if smoke:
            cpu_trial(home, db, runner, binding, initial)
        else:
            selected = campaign(home, db, runner, binding, initial, start)
            frozen.read("epoch-06.npz")
            train.sealed(
                home / "complete.json",
                dict(
                    job=os.environ["SLURM_JOB_ID"],
                    selected=selected,
                    last=train.recover(home / "head.json"),
                    fresh=binding["fresh"],
                    test_targets=0,
                ),
            )
            print("training complete", selected, flush=True)
