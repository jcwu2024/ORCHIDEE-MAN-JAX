"""Reconcile the frozen r15 continuation and compare 50-year forecasts. NumPy only, no reruns."""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import audit, c_config, isolation, plan, route
from . import audit_epoch as first
from .audit_c import REV, unseal
from .split import require, sha

ROOT = "fit-c-02-05"
JOB = "17846487"
CASE = ["221.0-107.0", 1966]


@dataclass(frozen=True)
class Continuation:
    job: str
    previous_job: str
    resumed_epoch: int
    resumed_step: int
    target: int
    hours: int
    cap: float

    @property
    def suffix(self):
        return f"{self.resumed_epoch + 1:02}-{self.target:02}"


RUNS = (Continuation(JOB, first.JOB, 1, 168, 5, 6, 14.4), Continuation("17856850", JOB, 5, 840, 15, 12, 28.8))


def continuation(n):
    require(2 <= n <= RUNS[-1].target, "unregistered continuation")
    return next(run for run in RUNS if n <= run.target)


def evidence(home, n):
    folder = first.ROOT if n == 1 else "fit-c-" + continuation(n).suffix
    return home / folder / "evidence"


def norms(rows):
    # Only these scalars enter the sum-of-squares recurrence. Release full records between epochs.
    return (dict(accepted=r["accepted"], gradient=r.get("gradient")) for r in rows)


def cross_section(reference, predicted):
    """One prediction per station, no intercept, rescaling or regression fit."""
    x, y = (np.asarray(a, dtype=float) for a in (reference, predicted))
    require(x.ndim == 1 and x.shape == y.shape and x.size and np.isfinite([x, y]).all(), "station sample")
    error = y - x
    sse = float(np.sum(error**2))
    sst = float(np.sum((x - x.mean()) ** 2))
    return dict(
        teacher=float(x.mean()),
        hybrid=float(y.mean()),
        bias=float(error.mean()),
        mae=float(np.abs(error).mean()),
        sse=sse,
        sst=sst,
        r2=1 - sse / sst if sst else None,
        under=int(np.sum(error < 0)),
        over=int(np.sum(error > 0)),
    )


def endpoints(rows, stations):
    keys = sorted(stations)
    if not keys:
        return {}
    require(all(rows[s]["passed"] for s in keys), "failed forecast in comparison")
    data = {}
    for f in ("reference", "predicted"):
        x = np.asarray([rows[s][f] for s in keys])
        require(x.shape == (len(keys), 50, 2) and np.isfinite(x).all(), "incomplete 1961-2010")
        data[f] = (x[:, -1], x[:, -1] - x[:, 1995 - 1961])
    out = {}
    for i, metric in enumerate(("end", "late_net")):
        for j, part in enumerate(first.NAMES):
            out[metric + "_" + part] = cross_section(data["reference"][i][:, j], data["predicted"][i][:, j])
    metrics = first.average([rows[s]["metrics"] for s in keys])
    for key, values in out.items():
        name, part = key.rsplit("_", 1)
        np.testing.assert_allclose(
            [values["mae"], values["bias"]],
            [metrics[f"{name}_abs_{part}"], metrics[f"{name}_bias_{part}"]],
            rtol=1e-11,
            atol=1e-11,
        )
    return dict(count=len(keys), cross=out, metrics=metrics)


def paired_changes(first_panel, panel, stations):
    """Change in absolute error on a fixed panel. Negative is better."""
    keys = sorted(stations)
    out = {}
    if not keys:
        return out
    for metric in ("mae", "end_abs", "net5_mae", "late_net_abs"):
        for part in first.NAMES:
            name = metric + "_" + part
            changes = np.array([panel[k]["metrics"][name] - first_panel[k]["metrics"][name] for k in keys])
            leave_one_out = (changes.sum() - changes) / (len(keys) - 1) if len(keys) > 1 else None
            out[name] = dict(
                count=len(keys),
                improved=int(np.sum(changes < 0)),
                worse=int(np.sum(changes > 0)),
                equal=int(np.sum(changes == 0)),
                mean=float(changes.mean()),
                median=float(np.median(changes)),
                omit_one_range=[float(leave_one_out.min()), float(leave_one_out.max())]
                if leave_one_out is not None
                else None,
            )
    return out


def validation(result, station_index, truth):
    rows = result["rows"]
    require(
        not result["training_probe"] and set(rows) == set(station_index) and result["count"] == len(rows) == 67,
        "fixed denominator",
    )
    scores, failures, strict = {}, {}, set()
    for key, row in rows.items():
        n = row["complete_years"]
        require(
            n == len(row["predicted"]) == len(row["reference"])
            and row["peak"] < 1e-8
            and row["strict"] == (row["passed"] and row["negative_days"] == 0),
            "validation accounting",
        )
        if not row["passed"]:
            require(n < 50 and row["failure"]["category"] in ("forecast", "unsupported"), "failed sample")
            failures[key] = row["failure"]
            continue
        require(
            row["flags"] == {str(w["first"]): w["flags"] for w in station_index[key]["row"]["windows"]},
            "validation window provenance",
        )
        require(row["reference"] == truth.setdefault(key, row["reference"]), "teacher changed")
        metrics = first.station(row)
        first.same_metrics(metrics, row["metrics"])
        scores[key] = plan.station_score(metrics)
        if row["strict"]:
            strict.add(key)
    first.same_metrics(scores, result["station_scores"])
    first.same_metrics(first.average([rows[s]["metrics"] for s in scores]), result["metrics"])
    require(
        failures == result["failures"] and len(strict) == result["strict"] and len(scores) == result["passed"],
        "failed or lost station",
    )
    return set(scores), strict


def inspect_epoch(run, number, binding, schedule, history, receipts):
    """Verify the optimizer cursor, data membership and the numerical endpoint before scoring."""
    meta = first.read(run / f"epoch-{number:02}.json")
    fit = unseal(run / f"fit-{number:02}.json")
    audit_row = fit["audit"]
    path = run / f"epoch-{number:02}.npz"
    require(
        meta["file"] == path.name
        and meta["final"]
        and meta["cursor"] == 168
        and meta["epoch"] == schedule["epoch"] == number - 1
        and not schedule["stop"]
        and meta["binding"] == sha(route.encode(binding))
        and meta["sha256"] == fit["weights"],
        "endpoint mismatch",
    )
    with np.load(path, allow_pickle=False) as z:
        rec = json.loads(z["record"].tobytes())
    rows = rec["rows"]
    require(
        rec["schedule"] == schedule
        and rec["plan"] == plan.describe(binding["keys"], 32, number - 1)
        and len(rows) == 168
        and len(rows[-1]["attempted"]) == 6,
        "schedule or tail",
    )
    state = audit.read_checkpoint(path, meta["sha256"], rows, binding)
    require(audit.fingerprint(state) == meta["state"] and state["step"].dtype == np.int64, "optimizer state")
    blocks = plan.order(binding["keys"], 32, number - 1)
    counts = plan.progress(schedule, blocks, rows)
    loss = c_config.grouped(rows)
    require(
        all(counts[k] == audit_row[k] for k in counts)
        and loss == audit_row["group_loss"]
        and loss["windows"] == counts["counts"]["updated"]["windows"],
        "coverage or losses",
    )
    saved = audit_row["saved"]
    require(
        [s["cursor"] for s in saved] == [*range(16, 168, 16), 168]
        and saved[-1]["sha"] == meta["sha256"]
        and meta["serial"] == len(saved) * number - 1,
        "save positions",
    )
    for r in rows:
        require(
            [item["receipt"] for item in r["teacher"]] == [receipts[tuple(k)] for k in r["supported"]],
            "different teacher",
        )
        if r["accepted"]:
            require(
                0 < r["gradient"] < np.inf and 0 < r["step_l2"] < np.inf and np.max(r["ledger"]) < 1e-8,
                "optimizer or closure",
            )
            first.check_biomass(r)
    history.extend(norms(rows))
    moments = first.second_check(history, state["second"])
    return rows, meta, fit, moments


def diagnose(number, rows, index):
    """Keep every member of clipped batches, plus localized faults and the tracked case."""
    applied = [r for r in rows if r["accepted"]]
    peak = max((r["gradient"] for r in applied), default=None)
    batches, lanes, replays = [], [], []
    for batch, r in enumerate(rows, 1):
        g = r.get("gradient")
        clipped = bool(r["accepted"] and g > 1)
        maximum = bool(r["accepted"] and g == peak)
        original = r.get("rejected", r)
        if "rejected" in r:
            replays.append(dict(batch=batch, **first.replay_evidence(r)))
        # This is sensitivity to starting soil moisture, not a per-window weight gradient.
        largest_soil, (site_soil, year_soil) = max(
            zip(r.get("initial_gradient", []), r["updated"], strict=True), default=(None, (None, None))
        )
        batches.append(
            dict(
                epoch=number,
                batch=batch,
                step=r["step"],
                lr=r["lr"],
                attempted=len(r["attempted"]),
                effective=r["effective"],
                isolated=len(r["failed"]),
                original_gradient=original.get("gradient"),
                gradient=g,
                max_soil_start_norm=largest_soil,
                max_soil_start_site=site_soil,
                max_soil_start_year=year_soil,
                clipped=clipped,
                peak=maximum,
                step_l2=r.get("step_l2"),
                loss=r.get("loss"),
                compute_s=isolation.elapsed(r, "compute_s"),
                **c_config.grouped([r])["means"],
            )
        )
        if not (clipped or maximum or "rejected" in r or CASE in r["attempted"]):
            continue
        for key in r["attempted"]:
            site, year = key
            window = index[site]["row"]["windows"][(year - 1961) // 5]
            require(window["first"] == year, "age bin")
            reason = next((fail["reason"] for fail in r["failed"] if fail["key"] == key), "")
            original_index = r["supported"].index(key) if key in r["supported"] else None
            updated = key in r["updated"]
            soil_norm = original["initial_gradient"][original_index] if original_index is not None else None
            lanes.append(
                dict(
                    epoch=number,
                    batch=batch,
                    step=r["step"],
                    site=site,
                    year=year,
                    age_first=year - 1960,
                    soil=window["njsc"],
                    **window["flags"],
                    applied=updated,
                    clipped_batch=clipped,
                    peak_batch=maximum,
                    batch_norm=g,
                    soil_start_norm_original=soil_norm,
                    soil_start_norm_applied=r["initial_gradient"][r["updated"].index(key)] if updated else None,
                    failure=reason,
                    tracked=key == CASE,
                )
            )
    (tracked,) = [v for v in lanes if v["tracked"]]
    return batches, lanes, replays, tracked


def analyze(home, through):
    require(1 <= through <= RUNS[-1].target, "range")
    old = evidence(home, 1)
    binding, _, receipts = first.inputs(home, old)
    release = c_config.contract()["release"]
    train = route.read(home / "routes", "train", release)
    valid = route.read(home / "routes", "validation", release)
    history, epochs, batches, members, panels = [], [], [], [], []
    common = set(valid)
    strict = set(valid)
    truth = {}
    schedule = plan.start()
    for n in range(1, through + 1):
        run = evidence(home, n)
        rows, meta, fit, moment = inspect_epoch(run, n, binding, schedule, history, receipts)
        summary = fit["audit"]
        val = unseal(run / f"validation-{n:02}.json")
        require(val["weights"] == meta["sha256"], "validation endpoint")
        result = val["results"]
        passed, clean = validation(result, valid, truth)
        common.intersection_update(passed)
        strict.intersection_update(clean)
        decision = plan.decide(schedule, summary["actual_updates"], result)
        require(decision == val["next"], "scheduler mismatch")
        logs, detail, replay, case = diagnose(n, rows, train)
        batches.extend(logs)
        members.extend(detail)
        panels.append(result["rows"])
        largest = max((r for r in logs if r["peak"]), key=lambda r: r["gradient"], default=None)
        epochs.append(
            dict(
                epoch=n,
                checkpoint=meta,
                second_moment=moment,
                start=schedule["accepted"],
                updates=summary["actual_updates"],
                step=decision["accepted"],
                counts=summary["counts"],
                incomplete={
                    k: summary["updates_by_site"].get(k, 0)
                    for k in sorted(train)
                    if summary["updates_by_site"].get(k, 0) != 10
                },
                losses=summary["group_loss"],
                wall_s=summary["wall_s"],
                compute_s=sum(b["compute_s"] for b in logs),
                wait_s=sum(r["wait_s"] for r in rows),
                saved_s=sum(v["s"] for v in summary["saved"]),
                clip_batches=[r["batch"] for r in logs if r["clipped"]],
                maximum=largest,
                gradient_median=float(np.median([r["gradient"] for r in rows if r["accepted"]])),
                fit_peak=max(float(np.max(r["ledger"])) for r in rows if r["accepted"]),
                isolated=summary["isolated"],
                replay=replay,
                case=case,
                signed=len(passed),
                strict=len(clean),
                validation_failures=result["failures"],
                negative_days={s: v["negative_days"] for s, v in result["rows"].items() if v["negative_days"]},
                score=result["score"],
                best=decision["best"]["epoch"] + 1 if decision["best"] else None,
                validation_s=sum(t["seconds"] for t in result["times"]),
                validation_peak=max(v["peak"] for v in result["rows"].values()),
                all_passed=endpoints(result["rows"], passed),
            )
        )
        schedule = decision
    for view, panel in zip(epochs, panels, strict=True):
        view["common"] = endpoints(panel, common)
        view["strict_common"] = endpoints(panel, strict)
        view["vs_first"] = paired_changes(panels[0], panel, common)
    return (
        dict(
            code=REV,
            loss=c_config.PIN,
            common=sorted(common),
            strict_common=sorted(strict),
            epochs=epochs,
            schedule=schedule,
        ),
        batches,
        members,
        panels,
    )


def check_slots(home, summary):
    """Two rolling recovery slots immediately before the final epoch endpoint."""
    last = summary["epochs"][-1]
    number = last["epoch"]
    current = evidence(home, number)
    head = first.read(current / "head.json")
    schedule = summary["schedule"]
    selection = unseal(current / "selection.json")
    require(
        number > 1
        and head == last["checkpoint"]
        and selection == dict(best=schedule["best"], last=head, stopped=schedule["stop"]),
        "current endpoint or selection",
    )
    binding = unseal(home / first.ROOT / "evidence/binding.json")
    previous = []
    for i in range(1, number + 1):
        folder = evidence(home, i)
        with np.load(folder / f"epoch-{i:02}.npz", allow_pickle=False) as z:
            full = json.loads(z["record"].tobytes())
        if i < number:
            previous.extend(norms(full["rows"]))
    saved = unseal(current / f"fit-{number:02}.json")["audit"]["saved"]
    slots = {}
    for distance in (2, 1):
        slot = saved[-1 - distance]
        path = current / f"slot-{(head['serial'] - distance) % 2}.npz"
        rows = full["rows"][: slot["cursor"]]
        state = audit.read_checkpoint(path, slot["sha"], rows, binding)
        with np.load(path, allow_pickle=False) as z:
            record = json.loads(z["record"].tobytes())
        require(record["schedule"] == full["schedule"] and record["plan"] == full["plan"], "slot cursor")
        slots[path.name] = dict(
            step=int(state["step"]),
            cursor=slot["cursor"],
            sha256=slot["sha"],
            second_moment=first.second_check(previous + rows, state["second"]),
        )
    return slots


def unlocalized(keys, result):
    """Recheck the signed failure branch without rerunning AD or discarding any member."""
    require(
        result["gradient"] is None
        and not result["accepted"]
        and not result["numerical"]
        and len(keys) == len(result["initial_gradient"])
        and all(result["member_ok"])
        and not any(result["errors"]),
        "unexpected fault signature",
    )
    try:
        isolation.classify(keys, result)
    except isolation.Stop as exc:
        require(str(exc) == "unlocalized numerical or optimizer failure", "different stop reason")
    else:
        raise ValueError("did not reproduce the safety decision")
    return [k for k, v in zip(keys, result["initial_gradient"], strict=True) if v is None]


def check_interruption(home, summary, batches):
    """17856850 only. Keep the committed prefix and the rejected attempt out of epoch metrics."""
    schedule = summary["schedule"]
    require(schedule["epoch"] == 11 and schedule["accepted"] == 1848 and not schedule["stop"], "last decision")
    current = evidence(home, 12)
    (blocked,) = current.glob("blocked-*.json")
    digest = sha(blocked.read_bytes())
    require(digest == "fb7c2a3ca0d61626cfda98a6369fcf9365d67e8afcc7e5c2e3762b36e2fd7b5c", "failure receipt")
    fault = first.read(blocked)
    head = first.read(current / "head.json")
    last = summary["epochs"][-1]["checkpoint"]
    selection = unseal(current / "selection.json")
    require(
        selection == dict(best=schedule["best"], last=last, stopped=False)
        and head["epoch"] == fault["epoch"] == 11
        and not head["final"]
        and head["cursor"] == fault["cursor"] == 74
        and head["serial"] == last["serial"] + 5
        and head["file"] == "slot-1.npz"
        and head["binding"] == last["binding"] == fault["binding"]
        and not any((current / f).exists() for f in ("epoch-12.npz", "validation-12.json", "fit-12.json")),
        "partial epoch must not be evaluated",
    )
    binding, _, receipts = first.inputs(home, evidence(home, 1))
    blocks = plan.order(binding["keys"], 32, 11)
    plan_id = plan.describe(binding["keys"], 32, 11)
    with np.load(current / head["file"], allow_pickle=False) as z:
        rows = json.loads(z["record"].tobytes())["rows"]
    require(len(rows) == 74 and len(batches) == 1848, "wrong valid prefix")
    history = [dict(accepted=bool(b["effective"]), gradient=b["gradient"]) for b in batches]
    slots = {}
    for name, cursor, pin in (
        ("slot-0.npz", 64, "e40276ce55a95538600adef332de5887e4fe4eab75655f13aa5272dab197d523"),
        ("slot-1.npz", 74, "ddf7c6a8635842a1379a9348592baef9b73576769c782a41f8abadddb6a4c81a"),
    ):
        state = audit.read_checkpoint(current / name, pin, rows[:cursor], binding)
        with np.load(current / name, allow_pickle=False) as z:
            record = json.loads(z["record"].tobytes())
        require(record["schedule"] == schedule and record["plan"] == plan_id, "resume shuffle or scheduler")
        require(state["step"].dtype == np.int64 and int(state["step"]) == 1848 + cursor, "step or precision")
        if name == head["file"]:
            require(head["sha256"] == pin and head["state"] == audit.fingerprint(state), "live slot")
        slots[name] = dict(
            step=int(state["step"]),
            cursor=cursor,
            sha256=pin,
            second_moment=first.second_check(history + rows[:cursor], state["second"]),
        )
    attempted = fault["attempt"]
    rejected = attempted["rejected"]
    keys = [list(k) for k in blocks[74]]
    require(
        fault["category"] == "safety"
        and fault["error"] == "Stop('unlocalized numerical or optimizer failure')"
        and fault["previous_step"] == rejected["step"] == int(state["step"]) == 1922
        and rejected["lr"] == plan.rate(schedule, len(blocks), 74)
        and fault["keys"] == attempted["attempted"] == attempted["readable"] == attempted["supported"] == keys
        and not attempted["updated"]
        and not attempted["failed"]
        and "failed_replay" not in attempted,
        "fault batch or resume cursor",
    )
    for r in [*rows, attempted]:
        require(
            [item["receipt"] for item in r["teacher"]] == [receipts[tuple(k)] for k in r["supported"]],
            "different teacher at interruption",
        )
    for r in rows:
        require(0 < r["gradient"] < np.inf and 0 < r["step_l2"] < np.inf and np.max(r["ledger"]) < 1e-8, "prefix")
        first.check_biomass(r)
    null_norms = unlocalized(keys, rejected)
    first.check_biomass(dict(rejected, effective=len(keys)))
    require(
        np.isfinite(rejected["components"]).all()
        and np.isfinite(rejected["loss"])
        and abs(float(np.mean(rejected["components"])) - rejected["loss"]) < 1e-12
        and np.max(rejected["ledger"]) < 1e-8
        and 0 < rejected["step_l2"] < np.inf,
        "rejected forward",
    )
    train = route.read(home / "routes", "train", c_config.contract()["release"])
    logs, members, _, tracked = diagnose(12, rows, train)
    record = dict(
        file=blocked.name,
        sha256=digest,
        category=fault["category"],
        error=fault["error"],
        epoch=12,
        saved=head,
        attempted_batch=75,
        updates=74,
        attempted_keys=keys,
        committed=0,
        forward_loss=rejected["loss"],
        closure=float(np.max(rejected["ledger"])),
        initial_norm_nonfinite=null_norms,
        step_l2_proposed=rejected["step_l2"],
        progress=plan.progress(schedule, blocks, rows),
        losses=c_config.grouped(rows),
        fit_peak=max(float(np.max(r["ledger"])) for r in rows),
        plan=plan_id,
        clipped=[r["batch"] for r in logs if r["clipped"]],
        case=tracked,
        batches=logs,
        members=members,
    )
    return slots, record


def close_job(home, summary, batches):
    n = summary["epochs"][-1]["epoch"]
    run = continuation(n)
    base = evidence(home, n).parent
    start = run.resumed_epoch
    limit = f"{run.hours - 1:02}:59:00"
    pointer = summary["epochs"][start - 1]
    ledger = base / "ledger"
    grant = first.read(base / "authorization.json")
    submitted = first.read(ledger / f"fit-r15-{run.job}-submitted.json")["record"]
    require(
        grant == submitted["grant"] == first.read(ledger / f"paid-fit-{run.suffix}.json")
        and submitted["job"] == run.job
        and submitted["remaining_submissions"] == 0
        and (ledger / f"fit-submitted-{run.suffix}").read_text().strip() == "Submitted batch job " + run.job
        and grant["previous_job"] == run.previous_job
        and grant["source"] == REV
        and grant["loss_c"] == c_config.PIN
        and grant[f"epoch_{start:02}_sha256"] == pointer["checkpoint"]["sha256"]
        and grant["resume_step"] == pointer["step"] == run.resumed_step
        and grant["command"]
        == f"sbatch --time={limit} research/monthly_coarse_graining/d17/fit-d17.sh through {run.target}",
        "continuation grant",
    )
    (job,) = csv.DictReader((ledger / "sacct.psv").read_text().splitlines(), delimiter="|")
    steps = list(csv.DictReader((ledger / "steps.psv").read_text().splitlines(), delimiter="|"))
    tres = dict(kv.split("=") for kv in job["AllocTRES"].split(","))
    sec = int(job["ElapsedRaw"])
    stopped = job["State"] == "FAILED"
    if stopped:
        require(run.job == "17856850" and n == 11 and job["ExitCode"] == "1:0", "unexpected failed run")
        require(
            {row["JobID"]: (row["State"], row["ExitCode"]) for row in steps}
            == {run.job + ext: ("FAILED", "1:0") for ext in ("", ".batch", ".0")}
            | {run.job + ".extern": ("COMPLETED", "0:0")},
            "step exits",
        )
        err = (ledger / f"d17-fit-{run.job}.err").read_text(encoding="utf-8")
        require("isolation.Stop: unlocalized numerical or optimizer failure" in err, "exception mismatch")
        slots, interrupted = check_interruption(home, summary, batches)
        batches = batches + interrupted["batches"]
    else:
        require(all(s["State"] == "COMPLETED" and s["ExitCode"] == "0:0" for s in [job, *steps]), "job exit")
        slots = check_slots(home, summary)
    require(
        job["JobID"] == run.job
        and job["JobName"] == "orchid-d17-fit"
        and job["WorkDir"] == grant["cwd"]
        and job["Partition"] == grant["partition"] == "gnall"
        and job["Timelimit"] == grant["time"] == limit
        and 0 < sec <= 3600 * run.hours - 60
        and tres["billing"] == tres["cpu"] == job["AllocCPUS"] == "4"
        and tres["node"] == tres["gres/gpu"] == "1"
        and any(s["JobID"] == run.job + ".0" for s in steps),
        "allocation or exit",
    )
    queue = (datetime.fromisoformat(job["Start"]) - datetime.fromisoformat(job["Submit"])).total_seconds()
    gpu = sec * 2.2 / 3600
    cpu = sec * 4 * 0.05 / 3600
    require(gpu + cpu <= grant["cap_cny"] == run.cap, "budget")
    log = (ledger / f"d17-fit-{run.job}.out").read_text(encoding="utf-8").splitlines()
    (runtime,) = [json.loads(s.split(" ", 1)[1]) for s in log if s.startswith("D17_RUNTIME ")]
    reg = first.read(home / "deploy/r15/registration.json")["release"]
    require(
        runtime["commit"] == REV
        and runtime["entry"] == "train"
        and runtime["versions"]["jax"] == runtime["versions"]["jaxlib"] == "0.4.38"
        and runtime["source_sha256"] == reg["archive_sha256"]
        and runtime["support_sha256"] == reg["support_sha256"]
        and any(s.startswith("pinned ") and f"through_epoch={run.target}," in s and "check=False" in s for s in log)
        and any(s.startswith("D17-C " + c_config.PIN + " ") for s in log)
        and not any(s.startswith(("training scales ", "validated initial device update")) for s in log),
        "wrong release or cold start",
    )
    (scale,) = [s for s in log if s.startswith("normalization ")]
    require(scale.startswith("normalization 5350 0 "), "not the previous normalization")
    lines = [s for s in log if s.startswith("epoch ")]
    for line, b in zip(lines, batches[start * 168 :], strict=True):
        prefix = f"epoch {b['epoch']} batch {b['batch']} of 168 step {b['step']} loss {b['loss']} groups "
        suffix = f" norm {b['gradient']} compute {b['compute_s']} effective {b['effective']} failures "
        require(
            line.startswith(prefix) and suffix in line and line.endswith("failures []") == (b["isolated"] == 0),
            "training log vs. snapshot",
        )
    vals = [s for s in log if s.startswith("validation ")]
    # The first validation log line replays the signed decision of the resumed endpoint.
    for line, v in zip(vals, summary["epochs"][start - 1 :], strict=True):
        require(line.startswith(f"validation {v['epoch']} {v['signed']} {v['strict']} {v['score']} "), "validation log")
    require(
        lines[0].startswith(f"epoch {start + 1} batch 1 of 168 step {run.resumed_step + 1} ")
        and (stopped or summary["schedule"]["stop"] or len(summary["epochs"]) == run.target),
        "incomplete or repeated run",
    )
    return dict(
        job=run.job,
        node=job["NodeList"],
        submit=job["Submit"],
        queue_s=queue,
        start=job["Start"],
        end=job["End"],
        seconds=sec,
        gpu_hours=sec / 3600,
        cpu_hours=sec * 4 / 3600,
        gpu_yuan=gpu,
        cpu_yuan=cpu,
        estimate_yuan=gpu + cpu,
        cap_yuan=run.cap,
        invoice=None,
        remaining_submissions=0,
        read_norm_s=float(scale.split()[-1]),
        steps=len(lines),
        slots=slots,
        **(dict(interruption=interrupted, state=job["State"], exit_code=job["ExitCode"]) if stopped else {}),
    )


def export(out, summary, batches, members, panels):
    """Write a fresh local analysis only. Never write into any raw evidence directory."""
    out.mkdir(parents=True, exist_ok=False)

    def table(name, rows):
        with (out / (name + ".tsv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    table("batches", batches)
    table("members", members)
    partial = summary.get("budget", {}).get("interruption")
    if partial:
        table("partial_batches", partial["batches"])
        table("partial_members", partial["members"])
    common = set(summary["common"])
    val, annual, training, cross = [], [], [], []
    for e, rows in zip(summary["epochs"], panels, strict=True):
        n = e["epoch"]
        training.append(
            dict(
                epoch=n,
                available=e["counts"]["supported"]["windows"],
                updated=e["losses"]["windows"],
                stations=e["counts"]["updated"]["stations"],
                steps=e["updates"],
                cumulative=e["step"],
                isolated=e["isolated"],
                clip=len(e["clip_batches"]),
                peak_batch=e["maximum"]["batch"],
                peak_norm=e["maximum"]["gradient"],
                total=e["losses"]["total"],
                **e["losses"]["means"],
                strict=e["strict"],
                passed=e["signed"],
                score=e["score"],
                best=e["best"],
                train_s=e["wall_s"],
                evaluation_s=e["validation_s"],
            )
        )
        for key, x in e["common"].get("cross", {}).items():
            metric, part = key.rsplit("_", 1)
            cross.append(dict(epoch=n, stations=len(common), metric=metric, part=part, **x))
        for s, row in sorted(rows.items()):
            if not row["passed"]:
                continue
            val.append(dict(epoch=n, site=s, common=s in common, strict=row["strict"], **row["metrics"]))
            for i, (ref, pred) in enumerate(zip(row["reference"], row["predicted"], strict=True)):
                annual.append(
                    dict(
                        epoch=n,
                        site=s,
                        common=s in common,
                        year=1961 + i,
                        reference_AGB=ref[0],
                        prediction_AGB=pred[0],
                        reference_BGB=ref[1],
                        prediction_BGB=pred[1],
                    )
                )
    table("training", training)
    if cross:
        table("cross_station", cross)
    if val:
        table("by_site", val)
        table("annual", annual)
    (out / "verified.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("--through", type=int, choices=range(1, RUNS[-1].target + 1), default=5)
    parser.add_argument(
        "--closed", action="store_true", help="Also verify the terminal Slurm record and rolling slots."
    )
    parser.add_argument("--export", type=Path, help="Optional new directory outside the raw records")
    args = parser.parse_args()
    report, batches, members, panels = analyze(args.home, args.through)
    if args.closed:
        report["budget"] = close_job(args.home, report, batches)
    if args.export:
        export(args.export, report, batches, members, panels)
    for e in report["epochs"]:
        print(e["epoch"], e["step"], e["losses"]["windows"], e["strict"], e["score"], e["clip_batches"], e["best"])
    if args.closed:
        print(json.dumps({k: v for k, v in report["budget"].items() if k != "interruption"}, indent=2))


if __name__ == "__main__":
    main()
