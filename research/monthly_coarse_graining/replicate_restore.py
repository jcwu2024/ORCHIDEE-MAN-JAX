"""Recover the actual terminal weights and moments from independent storage, without a JAX runtime."""

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from . import canopy_closeout
from . import canopy_data as data
from . import forge_pool as pool
from . import replicate_plan as plan
from . import replicate_receive as rx
from . import replicate_run as run
from . import replicate_train as train
from .delivery_capture import sha, verify
from .succession_restore import flat_state, restore


def inventory(nas, group, pin=None):
    path = nas / group / (group + ".json")
    if pin:
        data.checked(path, pin)
    doc = json.loads(path.read_bytes())
    verify(doc["campaign"] == plan.TAG and doc["execution"] == rx.EXECUTION and doc["group"] == group, "archive")
    expected = {group + ".tar", group + ".members.json"}
    if group == "preflight":
        expected.add("d13.bundle")
        verify(doc["files"]["d13.bundle"]["sha256"] == rx.BUNDLE, "bundle")
    verify(set(doc["files"]) == expected, "inventory")
    for name, item in doc["files"].items():
        verify(data.checked(path.parent / name, item["sha256"]).stat().st_size == item["bytes"], "NAS length")
    record = json.loads((path.parent / (group + ".members.json")).read_bytes())
    verify(
        record["group"] == group
        and record["execution"] == rx.EXECUTION
        and record["campaign"] == plan.TAG
        and record["sha256"] == doc["files"][group + ".tar"]["sha256"],
        "group identity",
    )
    return record, dict(
        sha256=pool.digest(path),
        entries=len(expected) + 1,
        bytes=sum(v["bytes"] for v in doc["files"].values()) + path.stat().st_size,
    )


def preflight(read, record):
    raw = read("ready.json")
    verify(sha(raw) == record["proof"], "trial hash")
    ready = json.loads(raw)
    ident = ready["identity"]
    verify(
        ident["commit"] == rx.EXECUTION
        and ident["protocol"] == plan.PLAN
        and ident["script"] == rx.SCRIPT
        and ident["prescribed"] == plan.EXTRA
        and ident["manifest"] == plan.HISTORY
        and ident["code"] == pool.source(*ident["code"]),
        "preflight code",
    )
    starts, control, seeds = {}, {}, {}
    for arm in pool.ARMS:
        for seed, key in ((17, "P"), (43, "F4")):
            name = plan.name(seed, arm, key)
            sub = name + "/fit"
            r, pin = canopy_closeout.signed_report(read, sub + "/pause", ready["passed"][sub + "/pause"])
            cfg = r["config"]
            starts[name] = [cfg["start_weights"], cfg["start_adam"]]
            verify(
                r["pilot"]
                and cfg["init"] == seed
                and r["runtime"]["launch"] == ident
                and r["cursor"]["next_batch"] == 2
                and r["cursor"]["adam"] == r["adam"],
                "sender",
            )
            if key == "P":
                verify(ready["common"] == r["trunks"], "shared initialization")
                seeds[arm] = r["also_checked"]
            raw = read(sub + "/batch-001.json")
            row = json.loads(raw)
            state = flat_state(read(sub + "/" + row["file"]), r["adam"], plan.PARAMS[arm])
            verify(row["state"] == state["state"] and r["last"] == sha(raw), "trial weights")
            v, _ = canopy_closeout.signed_report(read, sub + "/resumed", ready["passed"][sub + "/resumed"])
            verify(
                v["parent"] == pin
                and v["cursor"] == r["cursor"]
                and v["trials"]["2"]["sites"] == r["cursor"]["next_sites"]
                and v["trials"][str(len(cfg["order"]))]["sites"] == cfg["order"][-1],
                "resume",
            )
            for number, trial in v["trials"].items():
                prefix = sub + "/trial-" + number + "/"
                raw = read(prefix + f"batch-{int(number):03}.json")
                q = json.loads(raw)
                verify(
                    sha(raw) == trial["token"]
                    and q["records"] == [trial["event"]]
                    and q["step"] == r["adam"] + 1
                    and flat_state(read(prefix + q["file"]), q["step"], plan.PARAMS[arm])["state"] == q["state"],
                    "trial update",
                )
        sub = plan.name(43, arm, "F3") + "/eval/release"
        ev, _ = canopy_closeout.signed_report(read, sub, ready["passed"][sub])
        verify(
            ev["success"] == dict(strict=1, signed=1)
            and ev["binding"]["endpoint"] == plan.history()["packages"][arm + "-F3"]["fit"],
            "forecast control",
        )
        control[arm] = ev["checks"]
    return dict(proof=record["proof"], starts=starts, control=control, common=ready["common"], seeds=seeds)


def parent(base, cfg, group, pre):
    _, seed, arm, key = rx.EPOCHS[group]
    if key == "P":
        verify(
            cfg["parent"] == pre["common"][str(seed)]
            and cfg["start_weights"] == pre["seeds"][arm][str(seed)]
            and cfg["initial"] == 0
            and cfg["supplement"] == plan.EXTRA,
            "paired initialization",
        )
    elif key == "F4":
        previous = plan.history()["packages"][arm + "-F3"]
        verify(cfg["parent"] == previous["fit"] and cfg["initial"] == previous["restored"]["adam"], "D12 bound")
    else:
        prev = base / plan.name(seed, arm, plan.PARENT[key]) / "verified.json"
        info = json.loads(prev.read_bytes())
        verify(info["fit"] == cfg["parent"] and info["weights"] == cfg["start_weights"], "weight link")
        if key in ("J", "F1"):
            verify(cfg["initial"] == 0, "new optimizer")
        else:
            verify(info["restored"]["adam"] == cfg["initial"] and info["moments"] == cfg["start_adam"], "Adam link")
    if group in pre["starts"]:
        verify(pre["starts"][group] == [cfg["start_weights"], cfg["start_adam"]], "different rehearsed start")


def training_summary(rows, numpy_version):
    """Match the compute node's 2.2.6 float64 reduction, including its last short buffer.

    The 18,150 P losses span more than one 8,192-element reduce buffer.
    A single np.mean in 2.4.6 need not add them in the same order. Keep exact
    comparison to the original signature, never change the optimization trace.
    """
    summary = train.fit.summarize(rows)
    if numpy_version == "2.2.6" and summary["mean_loss"] is not None:
        x = np.array(
            [
                event["loss"][j]
                for row in rows
                for j in range(len(row["sites"]))
                for event in row["records"]
                if event["updated"]
            ],
            dtype=np.float64,
        )
        if x.size > 8192:
            total = 0.0
            for i in range(0, x.size, 8192):
                total += float(np.add.reduce(x[i : i + 8192]))
            summary["mean_loss"] = total / x.size
    return summary


def epoch(read, base, group, record, index, selected):
    lane, seed, arm, key = rx.EPOCHS[group]
    pre = json.loads((base / "preflight/verified.json").read_bytes())
    fit, pin = canopy_closeout.signed_report(read, "fit/release")
    cfg = fit["config"]
    rt = fit["runtime"]
    launch = rt["launch"]
    verify(
        launch["commit"] == cfg["git"] == rx.EXECUTION
        and launch["script"] == rx.SCRIPT
        and launch["protocol"] == cfg["plan"] == plan.PLAN
        and cfg["previous"] == plan.HISTORY
        and launch["code"] == cfg["source"] == pool.source(*cfg["source"])
        and cfg["shards"] == plan.prior.d11.SHARDS
        and cfg["dataset"] == index["dataset"]
        and cfg["split"] == data.plan.SPLIT_SHA
        and rt["rehearsal"] == record["proof"] == pre["proof"]
        and rt["job"] in record["jobs"]
        and cfg["platform"]["x64"]
        and cfg["platform"]["backend"] == "cpu"
        and cfg["run"] == lane + "-01"
        and cfg["arm"] == arm
        and cfg["init"] == seed
        and cfg["experiment"] == key
        and all(cfg[k] == v for k, v in plan.schedule(key).items())
        and cfg["parent_stage"] == plan.PARENT[key]
        and not fit["pilot"]
        and rt["nn"] == plan.PARAMS[arm],
        "protocol",
    )
    parent(base, cfg, group, pre)
    verify(bool(fit["control"]) == (group in pre["starts"]), "control omitted")
    lookup = plan.prior.shard_map(index)
    prefix = rx.OUT + lane + "-01/" + group + "/"
    rows, link, count = [], None, cfg["initial"]
    last = len(cfg["order"])
    selected.add(f"fit/batch-{last:03}.json")
    for i in range(1, last + 1):
        raw = read(f"fit/batch-{i:03}.json")
        row = json.loads(raw)
        count = train.audit(row, cfg, i, count, link, index, lookup)
        verify(
            row["job"] in record["jobs"]
            and row["file"].startswith(f"state-{i:03}-")
            and record["members"][prefix + "fit/" + row["file"]]["sha256"] == row["state"],
            "checkpoint",
        )
        if not row["updates"] and rows:
            verify(row["state"] == rows[-1]["state"], "rejected batch changed state")
        link = sha(raw)
        rows.append(row)
    summary = training_summary(rows, cfg["platform"]["numpy"])
    verify(
        summary == fit["summary"]
        and summary["seen"] == 363
        and summary["opportunities"] == (2300 if key == "P" else 91)
        and count == fit["adam"]
        and fit["last"] == link,
        "terminal counts",
    )
    lastfile = "fit/" + rows[-1]["file"]
    selected.add(lastfile)
    state = flat_state(read(lastfile), count, rt["nn"])
    verify(state["state"] == rows[-1]["state"], "restored archive state")
    result = dict(
        fit=pin,
        init=seed,
        arm=arm,
        stage=key,
        restored=state,
        initial=cfg["initial"],
        parent=cfg["parent"],
        seed=cfg["seed"],
        order=sha(data.encoded(cfg["order"])),
        years=cfg["schedule"][0],
        start_weights=cfg["start_weights"],
        start_adam=cfg["start_adam"],
        weights=fit["weights"],
        moments=fit["moments"],
        control=fit["control"],
        fit_wall_s=fit["wall_s"],
        fit_cpu_s=fit["cpu_s"],
        **{k: v for k, v in summary.items() if k != "coverage"},
    )
    if key == "P":
        values = {k: v for row in rows for k, v in row["conditional"].items()}
        checks = {k: v for row in rows for k, v in row["controls"].items()}
        verify(set(values) == set(pool.pool()) and len(checks) == 17, "conditional verification")
        return dict(result, controls=checks, conditional=sha(data.encoded(values)))
    ev, token = canopy_closeout.signed_report(read, "eval/release")
    b = ev["binding"]
    verify(
        b["endpoint"] == pin
        and b["init"] == seed
        and b["arm"] == arm
        and b["stage"] == key
        and all(b[k] == cfg[k] for k in ("git", "source", "dataset", "split", "shards", "plan"))
        and ev["runtime"]["job"] in record["jobs"]
        and ev["runtime"]["launch"] == launch
        and ev["old"] == plan.history()["inputs"]["D9-007"]
        and set(ev["sites"]) == set(data.plan.DEV),
        "development endpoint",
    )
    counts = dict(strict=0, signed=0)
    for s, digest in ev["sites"].items():
        sub = "eval/" + s
        site, _ = canopy_closeout.signed_report(read, sub, digest)
        verify(
            site["site"] == s
            and site["binding"] == b
            and set(site["modes"]) == (set() if s == data.MISSING else set(counts)),
            "forecast scope",
        )
        for mode, item in site["modes"].items():
            if "digest" in item:
                path = prefix + sub + "/" + mode + ".npz"
                verify(record["members"][path]["sha256"] == item["digest"], "forecast array")
                counts[mode] += 1
    verify(counts == ev["success"], "success totals")
    for table, digest in ev["tables"].items():
        path = "eval/release/" + table + ".tsv"
        selected.add(path)
        raw = read(path)
        verify(sha(raw) == digest, "score file")
        if table == "stations":
            table_rows = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
            verify(len(table_rows) == 272 and {x["model"] for x in table_rows} == {group}, "station ledger")
    return dict(
        result,
        eval=token,
        counts=counts,
        tables=ev["tables"],
        eval_wall_s=ev["wall_s"],
        eval_cpu_s=ev["cpu_s"],
        eval_median_s=ev["median_s"],
    )


def outcomes(read, rec, selected):
    histories = {}
    for lane in plan.LANES:
        prefix = rx.OUT + lane + "-01/"
        names = sorted(k for k in rec["members"] if k.startswith(prefix + "outcome-"))
        actual = {}
        for name in names:
            selected.add(name)
            doc = json.loads(read(name))
            verify(doc["identity"]["commit"] == rx.EXECUTION and doc["job"] in rec["jobs"], "job")
            actual.update(doc["status"])
        required = {run.identifier(x) for x in sum(run.queues([lane]), [])}
        verify(required <= set(actual) and all(actual[k] == 0 for k in required), "failed worker")
        histories[lane] = dict(tasks=len(required), logs=len(names))
    return dict(histories=histories)


def recover(nas, group, dest, pin=None):
    rec, inv = inventory(nas, group, pin)
    verify(dest.resolve() == dest and not dest.exists(), "new independent restoration only")
    dest.mkdir(parents=True)
    prefix = ""
    if group == "preflight":
        prefix = rx.OUT + rec["trial"] + "/"
    elif group in rx.EPOCHS:
        prefix = rx.paths(group, rec["trial"], rec["jobs"])[0] + "/"
    selected = set()
    with tarfile.open(nas / group / (group + ".tar"), "r:") as archive:
        read = restore(archive, rec, prefix, dest, selected)
        if group in rx.EPOCHS:
            selected.update({"fit/release/run.json", "fit/release/complete.json"})
            if not group.endswith("-P"):
                selected.update({"eval/release/run.json", "eval/release/complete.json"})
            index = plan.prior.inputs.catalogue(nas.parent / data.TAG / "transport/data", plan.prior.d11.SHARDS)
            result = epoch(read, dest.parent, group, rec, index, selected)
        elif group == "preflight":
            selected.add("ready.json")
            selected.update(
                k[len(prefix) :]
                for k in rec["members"]
                if k.startswith(prefix) and ("/fit/state-001-" in k or k.endswith("/fit/batch-001.json"))
            )
            result = preflight(read, rec)
        else:
            result = outcomes(read, rec, selected)
    verify(all((dest / k).is_file() for k in selected), "missing restored member")
    result.update(inventory=inv, group=group, jobs=rec["jobs"], archive=rec["sha256"], members=len(rec["members"]))
    rx.write_once(dest / "verified.json", result)
    print(group, inv["sha256"], len(selected), result.get("counts"), result.get("restored", {}).get("adam"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nas", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("groups", nargs="+", choices=rx.GROUPS)
    a = parser.parse_args()
    for name in a.groups:
        recover(a.nas, name, a.target / name)
