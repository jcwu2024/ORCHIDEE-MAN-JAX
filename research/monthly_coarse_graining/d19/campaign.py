"""A single continuous D19-01 job. No implicit submission, resampling or replay of the training pool."""

from time import perf_counter

import jax

from ..d17 import route, split, train
from ..d17.split import require, sha
from . import plan, preflight, selection, spec, stream, validation
from . import state as fs


def judged(home, epoch, identity, pin, forecast, db, params):
    path = home / f"validation-{epoch:02}.json"
    if path.exists():
        report = train.recover(path)
    else:
        t = perf_counter()
        scores = validation.assess(db, forecast, params)
        report = dict(weights=pin, binding=identity, epoch=epoch, results=scores, wall_s=perf_counter() - t)
        train.sealed(path, report)
    require((report["epoch"], report["weights"], report["binding"]) == (epoch, pin, identity), "validation endpoint")
    result = report["results"]
    require(
        not result["training_probe"]
        and set(result["rows"]) == set(db.stations)
        and result["count"] == 67
        and len(result["times"]) == 5,
        "full 67 station validation",
    )
    for row in result["rows"].values():
        require(
            len(row["receipts"]) == 10 and row["strict"] == (row["passed"] and row["negative_days"] == 0),
            "forecast coverage or daily GPP status",
        )
    print("validation", epoch, result["strict"], result["score"], report["wall_s"], flush=True)
    return result


def validate_zero(home, identity, archive, measured):
    gap = validation.verify_zero(measured, archive)
    # Ranking always uses the unmodified D18 score, not a favorable roundoff on the migrated implementation.
    baseline = dict(archive, process=measured["process"])
    comparison = selection.baseline(baseline)
    report = dict(binding=identity, epoch=0, gap=gap, weights=spec.BASE["weight_sha256"], comparison=comparison)
    path = home / "paired-00.json"
    if path.exists():
        require(train.recover(path) == report, "zero receipt")
    else:
        train.sealed(path, report)
    return baseline, comparison


def guard(home, db, runner, identity):
    # Only on a separately approved allocation. No proposal, moments or ecological state
    # from the two B32 calls can enter training. Keep the compiled executable.
    path = home / "gate.json"
    if not path.exists():
        require(not (home / "head.json").exists(), "previous run missing gate")
        try:
            trial = preflight.gpu_trial(db, runner)
        except Exception as exc:
            train.sealed(
                home / "device-failure.json", dict(binding=identity, error=repr(exc), build=runner.build, published=0)
            )
            raise
        runner.checked = False
        runner.end = runner.carry = None
        train.sealed(path, dict(binding=identity, trial=trial))
    report = train.recover(path)
    a = report["trial"]
    require(
        report["binding"] == identity
        and a["published"] == 0
        and a["row"]["effective"] == plan.BATCH
        and a["row"]["before"] == fs.stamp(runner.initial)
        and a["row"]["step"] == 1
        and a["warm"]["accepted"]
        and a["paired"]["row"]["effective"] == 2
        and a["paired"]["gaps"] == preflight.check_paired(a["paired"]["row"])["gaps"],
        "GPU gate not satisfied",
    )
    print("device verified", a["build"], a["warm"]["compute_s"], a["peak_bytes"], flush=True)


def run(home, db, runner, binding, archive):
    require(
        binding["kind"] == "D19-01"
        and binding["mode"] == "fit"
        and not binding["smoke"]
        and binding["width"] == plan.BATCH
        and fs.stamp(runner.initial) == binding["fresh"],
        "formal run",
    )
    identity = sha(route.encode(binding))
    validation_db = validation.Validation()
    require(
        set(validation_db.stations) == set(split.groups()["validation"])
        and set(db.stations).isdisjoint(validation_db.stations),
        "group crossover",
    )
    forecast = validation.Forecast(runner.norm, binding["evaluation_batch"])
    guard(home, db, runner, identity)
    meta = None
    state, carry, rec = runner.initial, None, None
    if (home / "head.json").exists():
        state, carry, rec, meta = fs.restore(home, binding)
    measured = judged(
        home, 0, identity, binding["source_weights"], forecast, validation_db, runner.unpack(runner.initial.weights)
    )
    baseline, control = validate_zero(home, identity, archive, measured)
    rounds = [control]
    pins = [binding["source_weights"]]
    before = binding["fresh"]
    for epoch in range(1, plan.EPOCHS + 1):
        recovered = meta is not None and (meta["epoch"] > epoch or (meta["epoch"] == epoch and meta["final"]))
        if recovered:
            endpoint = train.recover(home / f"epoch-{epoch:02}.json")
            done, live, history = fs.read_file(home, binding, endpoint)
            wall = None
            cursor = None
        else:
            rows = rec["rows"] if rec and rec["epoch"] == epoch else []
            cursor = len(rows)
            start = perf_counter()
            stream.execute(db, runner, home, binding, epoch, state, carry, rows)
            state, carry, rec, meta = fs.restore(home, binding)
            endpoint = meta
            done, live, history = state, carry, rec
            wall = perf_counter() - start
        require(
            endpoint["epoch"] == epoch
            and endpoint["final"]
            and int(done.step) == epoch * 170
            and live is None
            and history["rows"][0]["before"] == before
            and history["audit"]["attempted"] == 5350,
            "cross-epoch optimizer, state or coverage",
        )
        before = endpoint["optimizer"]
        pins.append(endpoint["sha256"])
        path = home / f"fit-{epoch:02}.json"
        signed = dict(weights=pins[epoch], binding=identity, audit=history["audit"])
        if path.exists():
            stored = train.recover(path)
            require(recovered and all(v == stored[k] for k, v in signed.items()), "training receipt")
        else:
            train.sealed(
                path,
                dict(
                    **signed,
                    wall_s=wall,
                    initial_cursor=cursor,
                    build=runner.build,
                    peak_bytes=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
                ),
            )
        result = judged(
            home, epoch, identity, pins[epoch], forecast, validation_db, runner.unpack(jax.device_put(done.weights))
        )
        for k, row in result["rows"].items():
            require(row["receipts"] == measured["rows"][k]["receipts"], "validation input drift")
        pair = selection.paired(baseline, result)
        rounds.append(pair)
        decision = selection.choose(rounds)
        record = dict(binding=identity, epoch=epoch, weights=pins[epoch], comparison=pair, decision=decision)
        old = home / f"paired-{epoch:02}.json"
        if old.exists():
            require(train.recover(old) == record, "decision drift")
        else:
            train.sealed(old, record)
        selected = dict(binding=identity, last=epoch, latest=pins[-1], best=pins[decision["best"]], decision=decision)
        if meta["epoch"] == epoch:
            train.sealed(home / "selection.json", selected)
        print("selection", decision, flush=True)
        if decision["stop"]:
            require(meta["epoch"] == epoch and meta["final"], "unexpected training after stop")
            end = home / "complete.json"
            if end.exists():
                require(train.recover(end) == selected, "completion drift")
            else:
                train.sealed(end, selected)
            return
    raise RuntimeError("missing stopping condition")
