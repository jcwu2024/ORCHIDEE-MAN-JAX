"""D17-C first formal epoch. Read receipts and numeric snapshots only, without JAX or raw teachers."""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from . import audit, audit_c, c_config, isolation, plan, route, split
from .audit_c import unseal
from .split import require, sha

JOB = "17845142"
ROOT = "fit-c-01"
INITIAL = "483f50ec6b1ac6a7c93e19b3c3c123c2b1ffdef99fcb46afee744d1fb9c174ea"
NAMES = ("AGB", "BGB")


def read(path):
    return json.loads(path.read_bytes())


def inputs(home, run):
    binding = unseal(run / "binding.json")
    pin = sha(route.encode(binding))
    cfg = c_config.contract()
    reg = read(home / "deploy/r15/registration.json")["release"]
    require(
        reg["overlay"] == binding["code"] == audit_c.REV
        and reg["loss_sha256"] == c_config.PIN
        and binding["loss"] == c_config.binding()
        and binding["kind"] == "D17"
        and binding["initial"] == INITIAL
        and binding["seed"] == 101
        and binding["replay"] == "nested"
        and binding["policy"] == isolation.POLICY
        and binding["x64"]
        and binding["jax"] == "0.4.38"
        and "V100" in binding["platform"]
        and (binding["batch"], binding["evaluation_batch"], binding["readers"]) == (32, 16, 2)
        and (binding["lr"], binding["shuffle"], binding["decay"]) == (plan.LR, plan.SHUFFLE, 1e-4)
        and binding["names"] == cfg["groups"]
        and binding["weights"] == cfg["weights"]
        and binding["physical"] == route.BIND["physical"],
        "formal release or training configuration",
    )
    keys = binding["keys"]
    norm = read(run / "normalization.json")
    require(
        tuple(map(tuple, keys)) == plan.population()
        and norm["requested"] == len(keys)
        and sorted(norm["keys"] + [k[:2] for k in norm["unsupported"]]) == keys
        and norm["source"] == binding["source"] == reg["data_sha256"] == cfg["release"]
        and norm["split"] == binding["split"] == reg["split"] == split.PIN
        and sha((run / "normalization.json").read_bytes())
        == sha(route.encode(norm))
        == binding["stats"]
        == (run / "normalization.sha256").read_text().strip(),
        "training normalization",
    )
    moments = read(run / "moments.json")
    m = moments["record"]
    require(
        sha(route.encode(m)) == moments["digest"]
        and m["cursor"] == len(keys)
        and m["id"] == sha(route.encode(dict(keys=keys, source=cfg["release"], split=split.PIN, code=audit_c.REV)))
        and m["unsupported"] == norm["unsupported"]
        and len(m["parts"]) == len(norm["norm"]) == 3,
        "moments",
    )
    # r15 source.FLOORS, kept here to avoid importing the physical model on a reader.
    floors = ([1.0, 10.0, 0.0001, 0.1, 0.1, 1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01], 0.001, 1.0)
    for (n, mu, ss), (mean, sd), floor in zip(m["parts"], norm["norm"], floors, strict=True):
        require(n == 87600 * len(norm["keys"]) and mu == mean, "input mean or count")
        np.testing.assert_allclose(sd, np.maximum(floor, np.sqrt(np.asarray(ss) / n)), rtol=1e-13, equal_nan=False)
    train = route.read(home / "routes", "train", cfg["release"])
    c_config.verify_training(train, cfg["release"])
    receipts = {(k, w["first"]): w["receipt"] for k, v in train.items() for w in v["row"]["windows"]}
    gate = unseal(run / "device-gate.json")
    checks = [["217.0-111.0", 1991], ["311.0-121.0", 2001]]
    require(
        gate["run"] == pin
        and gate["keys"] == checks
        and gate["applied_updates"] == 0
        and gate["row"]["accepted"]
        and gate["row"]["step"] == 1
        and gate["row"]["gradient"] > 0
        and not isolation.classify(checks, gate["row"])[1]
        and [g["receipt"] for g in gate["receipts"]] == [receipts[tuple(k)] for k in checks],
        "GPU gate",
    )
    stats = dict(
        used=len(norm["keys"]),
        unsupported=norm["unsupported"],
        gate=gate["keys"],
        gate_gradient=gate["row"]["gradient"],
        gate_compute_s=gate["row"]["compute_s"],
    )
    return binding, stats, receipts


def check_biomass(row):
    """Recompute C from recorded annual trajectories. The shared true start cancels in the first difference."""
    error = np.asarray(row["prediction"]) - np.asarray(row["reference"])
    require(error.shape == (row["effective"], 5, 2) and np.isfinite(error).all(), "annual trajectory")
    delta = np.diff(error, axis=1, prepend=0.0)
    for j, data, names in ((3, error, NAMES), (4, delta, ("dAGB", "dBGB"))):
        z = data / [c_config.SCALE[x] for x in names]
        np.testing.assert_allclose(
            (np.hypot(1.0, z) - 1).mean(axis=(1, 2)), np.array(row["components"])[:, j], rtol=1e-10, atol=1e-12
        )


def second_check(rows, second):
    """Sum the AdamW squares across coordinates. The update depends only on the clipped norm."""
    expected = 0.0
    for r in rows:
        if r["accepted"]:
            require(0 < r["gradient"] < np.inf, "nonfinite or empty gradient")
            expected = 0.999 * expected + 0.001 * min(1.0, r["gradient"]) ** 2
    observed = float(np.sum(second))
    np.testing.assert_allclose(observed, expected, rtol=1e-11, atol=1e-16)
    return dict(observed=observed, expected=expected)


def replay_evidence(row):
    """Separate the rejected forward evidence from the gradient that was actually applied."""
    rejected = row["rejected"]
    keep, failures = isolation.classify(row["supported"], rejected)
    require(row["updated"] == [row["supported"][i] for i in keep] and failures == row["failed"], "rescued lanes")
    deltas = {}
    for field in ("components", "prediction", "reference", "ledger", "clock"):
        before = np.asarray(rejected[field], float)[keep]
        after = np.asarray(row[field], float)
        require(before.shape == after.shape and np.isfinite(before).all() and np.isfinite(after).all(), "valid subset")
        deltas[field] = float(np.max(np.abs(after - before)))
    details = []
    for f in failures:
        i = f["lane"]
        details.append(
            dict(
                **f,
                initial_gradient_norm=rejected["initial_gradient"][i],
                check_error=rejected["errors"][i],
                closure=rejected["ledger"][i],
                loss=rejected["components"][i],
                teacher=row["teacher"][i],
            )
        )
    return dict(
        step=row["step"],
        discarded_step=rejected["step"],
        discarded_norm=rejected["gradient"],
        retained=row["effective"],
        retained_norm=row["gradient"],
        max_change=deltas,
        failures=details,
    )


def epoch(run, binding, receipts):
    meta = read(run / "head.json")
    fit = unseal(run / "fit-01.json")
    info = fit["audit"]
    expected = plan.describe(binding["keys"], 32, 0)
    require(
        meta == read(run / "epoch-01.json")
        and meta["final"]
        and meta["file"] == "epoch-01.npz"
        and meta["binding"] == sha(route.encode(binding))
        and meta["epoch"] == 0
        and meta["cursor"] == expected["batches"] == 168
        and meta["sha256"] == fit["weights"],
        "epoch pointer",
    )
    with np.load(run / meta["file"], allow_pickle=False) as z:
        record = json.loads(z["record"].tobytes())
    rows = record["rows"]
    require(
        record["schedule"] == plan.start() and record["plan"] == expected and len(rows) == meta["cursor"], "epoch plan"
    )
    saved = info["saved"]
    require(
        [r["cursor"] for r in saved] == [*range(16, 168, 16), 168]
        and saved[-1]["sha"] == meta["sha256"]
        and len(saved) == meta["serial"] + 1,
        "checkpoint sequence",
    )
    # Two early snapshots bracket a large raw gradient. Check both, the last two
    # rotating slots and the endpoint against exactly the same accepted history.
    moments = {}
    for seq in (0, 2, *range(len(saved) - 3, len(saved))):
        slot = saved[seq]
        cursor = slot["cursor"]
        fn = meta["file"] if seq == meta["serial"] else f"slot-{seq % 2}.npz"
        directory = run.parent / f"prefix{cursor}" if seq in (0, 2) else run
        state = audit.read_checkpoint(directory / fn, slot["sha"], rows[:cursor], binding)
        require(state["step"].dtype == np.int64 and state["step"].shape == (), "optimizer counter")
        moments[str(cursor)] = second_check(rows[:cursor], state["second"])
        if directory != run or seq == meta["serial"]:
            head = read(directory / "head.json")
            require(
                head
                == dict(
                    serial=seq,
                    file=fn,
                    epoch=0,
                    cursor=cursor,
                    final=seq == meta["serial"],
                    state=audit.fingerprint(state),
                    binding=meta["binding"],
                    sha256=slot["sha"],
                ),
                "Adam and parameter identity",
            )
    stats = plan.progress(plan.start(), plan.order(binding["keys"], 32, 0), rows)
    groups = c_config.grouped(rows)
    require(
        all(info[k] == v for k, v in stats.items())
        and groups == info["group_loss"]
        and groups["windows"] == stats["counts"]["updated"]["windows"],
        "coverage or group denominator",
    )
    applied = [r for r in rows if r["accepted"]]
    for r in rows:
        require(
            [t["receipt"] for t in r["teacher"]] == [receipts[tuple(k)] for k in r["supported"]], "teacher identity"
        )
    for r in applied:
        require(
            0 < r["gradient"] < np.inf and 0 < r["step_l2"] < np.inf and np.max(r["ledger"]) < 1e-8, "invalid update"
        )
        check_biomass(r)
    compute = [isolation.elapsed(r, "compute_s") for r in applied]
    notes = [note for r in rows for note in r["water_notes"]]
    return dict(
        **stats,
        group_loss=groups,
        unsupported=[u for r in rows for u in r["unsupported"]],
        failed=[f for r in rows for f in r["failed"]],
        replay=[replay_evidence(r) for r in rows if "rejected" in r],
        teacher_notes=dict(
            windows=len(notes),
            warning_windows=sum(bool(n["water_events"]) for n in notes),
            events=sum(len(n["water_events"]) for n in notes),
            snow_flux_windows=sum(n["incomplete_flux_days"] > 0 for n in notes),
            incomplete_days=sum(n["incomplete_flux_days"] for n in notes),
        ),
        coverage=dict(Counter(str(stats["updates_by_site"].get(s, 0)) for s in split.groups()["train"])),
        closure_max=max(float(np.max(r["ledger"])) for r in applied),
        negative_days=sum(sum(e[3] for e in r["events"]) for r in applied),
        gradient_min_median_max=np.percentile([r["gradient"] for r in applied], [0, 50, 100]).tolist(),
        moment_check=moments,
        step_min_median_max=np.percentile([r["step_l2"] for r in applied], [0, 50, 100]).tolist(),
        clipped=sum(r["gradient"] > 1 for r in applied),
        loss_by_quarter=[c_config.grouped(rows[i : i + 42]) for i in range(0, 168, 42)],
        wall_s=info["wall_s"],
        compute_s=sum(compute),
        median_compute_s=float(np.median(compute)),
        read_s=sum(r["read_s"] for r in rows),
        wait_s=sum(r["wait_s"] for r in rows),
        transfer_s=sum(isolation.elapsed(r, "transfer_s") for r in rows),
        stack_s=sum(isolation.elapsed(r, "stack_s") for r in rows),
        save_s=sum(r["s"] for r in saved),
        checkpoint=meta,
        build=fit["build"],
    )


def series(values):
    """Include the common, zero 1961 initial inventory once. Index 35 is 1995 year-end."""
    x = np.array(values, dtype=float)
    require(x.shape == (50, 2) and np.isfinite(x).all(), "fifty finite annual pairs")
    stock = np.vstack([np.zeros(2), x])
    return (x, x[-1:], stock[5:] - stock[:-5], stock[50:] - stock[35:36])


def station(row):
    forecast = series(row["predicted"])
    reference = series(row["reference"])
    metrics = {}
    for (absolute, bias), pred, ref in zip(
        (("mae", "bias"), ("end_abs", "end_bias"), ("net5_mae", "net5_bias"), ("late_net_abs", "late_net_bias")),
        forecast,
        reference,
        strict=True,
    ):
        err = pred - ref
        for j, name in enumerate(NAMES):
            metrics[absolute + "_" + name] = float(np.abs(err[:, j]).mean())
            metrics[bias + "_" + name] = float(err[:, j].mean())
    return metrics


def same_metrics(values, actual):
    require(values.keys() == actual.keys(), "metrics schema")
    np.testing.assert_allclose([values[k] for k in values], [actual[k] for k in values], rtol=1e-11, atol=1e-11)


def average(rows):
    if not rows:
        return {}
    return {k: float(np.mean([s[k] for s in rows])) for k in rows[0]}


def validation(home, run, training):
    val = unseal(run / "validation-01.json")
    results = val["results"]
    rows = results["rows"]
    index = route.read(home / "routes", "validation", c_config.contract()["release"])
    meta = training["checkpoint"]
    require(
        not results["training_probe"]
        and val["weights"] == meta["sha256"]
        and rows.keys() == index.keys()
        and results["count"] == len(rows) == 67,
        "fixed weights and membership",
    )
    failed, good, strict, negative = {}, {}, {}, {}
    for site, row in rows.items():
        years = row["complete_years"]
        require(
            row["strict"] == (row["passed"] and row["negative_days"] == 0)
            and row["peak"] < 1e-8
            and years == len(row["reference"]) == len(row["predicted"]),
            "validation coverage",
        )
        if not row["passed"]:
            failed[site] = row["failure"]
            require(years < 50 and row["failure"]["category"] in ("forecast", "unsupported"), "incomplete validation")
            continue
        require(row["flags"] == {str(w["first"]): w["flags"] for w in index[site]["row"]["windows"]}, "block flags")
        good[site] = station(row)
        same_metrics(good[site], row["metrics"])
        if row["strict"]:
            strict[site] = good[site]
        else:
            negative[site] = row["negative_days"]
    require(
        results["failures"] == failed and results["passed"] == len(good) and results["strict"] == len(strict),
        "station failures",
    )
    summary = average(list(good.values()))
    same_metrics(summary, results["metrics"])
    same_metrics({s: plan.station_score(v) for s, v in good.items()}, results["station_scores"])
    next_state = plan.decide(plan.start(), training["actual_updates"], results)
    require(
        next_state == val["next"]
        and unseal(run / "selection.json") == dict(best=next_state["best"], last=meta, stopped=next_state["stop"]),
        "selection and next cursor",
    )
    return dict(
        passed=len(good),
        strict=len(strict),
        failures=failed,
        negative_days=negative,
        metrics=summary,
        strict_metrics=average(list(strict.values())),
        score=results["score"],
        closure_max=max(r["peak"] for r in rows.values()),
        wall_s=sum(t["seconds"] for t in results["times"]),
        build=results["build"],
        next=next_state,
    )


def accounting(folder):
    ledger = folder / "ledger"
    auth = read(folder / "authorization.json")
    submitted = read(ledger / f"fit-r15-{JOB}-submitted.json")["record"]
    require(
        auth == submitted["grant"] == read(ledger / "paid-fit-01.json")
        and submitted["job"] == JOB
        and submitted["remaining_submissions"] == 0
        and auth["source"] == audit_c.REV
        and auth["loss_c"] == c_config.PIN
        and (ledger / "fit-submitted-01").read_text().strip() == "Submitted batch job " + JOB,
        "authorization and submission",
    )
    (row,) = csv.DictReader((ledger / "sacct.psv").read_text().splitlines(), delimiter="|")
    tres = dict(kv.split("=") for kv in row["AllocTRES"].split(","))
    seconds = int(row["ElapsedRaw"])
    require(
        row["JobID"] == JOB
        and row["JobName"] == "orchid-d17-fit"
        and row["WorkDir"] == auth["cwd"]
        and row["Partition"] == "gnall"
        and row["Timelimit"] == auth["time"] == "02:59:00"
        and tres["billing"] == tres["cpu"] == row["AllocCPUS"] == "4"
        and tres["node"] == tres["gres/gpu"] == "1",
        "allocation",
    )
    require(row["State"] == "COMPLETED" and row["ExitCode"] == "0:0" and 0 < seconds <= 10740, "completion")
    queue = (datetime.fromisoformat(row["Start"]) - datetime.fromisoformat(row["Submit"])).total_seconds()
    gpu = seconds * 2.2 / 3600
    cpu = seconds * 4 * 0.05 / 3600
    require(gpu + cpu <= auth["cap_cny"] == 7.2, "allocation cost limit")
    return dict(
        job=JOB,
        node=row["NodeList"],
        start=row["Start"],
        end=row["End"],
        queue_s=queue,
        seconds=seconds,
        gpu_hours=seconds / 3600,
        cpu_hours=seconds * 4 / 3600,
        gpu_yuan=gpu,
        cpu_yuan=cpu,
        estimate_yuan=gpu + cpu,
        invoice=None,
        cap_yuan=7.2,
        remaining_submissions=0,
    )


def check(home):
    folder = home / ROOT
    run = folder / "evidence"
    budget = accounting(folder)
    binding, stats, receipts = inputs(home, run)
    training = epoch(run, binding, receipts)
    valid = validation(home, run, training)
    log = (folder / f"ledger/d17-fit-{JOB}.out").read_text(encoding="utf-8").splitlines()
    (runtime,) = [json.loads(x.split(" ", 1)[1]) for x in log if x.startswith("D17_RUNTIME ")]
    registration = read(home / "deploy/r15/registration.json")["release"]
    require(
        runtime["commit"] == audit_c.REV
        and runtime["entry"] == "train"
        and runtime["versions"]["jax"] == runtime["versions"]["jaxlib"] == "0.4.38"
        and runtime["source_sha256"] == registration["archive_sha256"]
        and runtime["support_sha256"] == registration["support_sha256"],
        "runtime",
    )
    require(
        len([s for s in log if s.startswith("epoch ")]) == 168
        and any(s.startswith("pinned ") and "through_epoch=1," in s and "check=False" in s for s in log)
        and any(s.startswith("validated initial device update, discarded") for s in log)
        and any(s.startswith(f"validation 1 {valid['passed']} {valid['strict']} ") for s in log),
        "fit log",
    )
    (line,) = [s for s in log if s.startswith("normalization ")]
    stats.update(seconds=float(line.split()[-1]), sha256=binding["stats"])
    return dict(
        version=audit_c.REV, loss=c_config.PIN, normalization=stats, training=training, validation=valid, budget=budget
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    print(json.dumps(check(parser.parse_args().home), indent=2, allow_nan=False))
