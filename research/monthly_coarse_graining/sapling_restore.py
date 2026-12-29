"""D14 independent NAS recovery. Check every step, endpoint and dev receipt without running a model."""

import argparse
import csv
import io
import json
import math
import tarfile
import time
from pathlib import Path

import numpy as np

from . import canopy_data as data
from . import forge_pool as pool
from . import replicate_plan as prior
from . import sapling_receive as rx
from . import sapling_training as train
from .canopy_closeout import signed_report
from .delivery_capture import sha, verify
from .succession_restore import flat_state, restore


def calendar(row):
    """Cross-check the recorded ten growth terms from the fifty stock pairs, with their actual annual weights."""
    d = row["detail"]
    (event,) = row["records"]
    (rec,) = d["intervals"]
    verify(
        d["epoch"] in (2, 3)
        and d["phase"] == "F"
        and d["rate"] == 1.0e-4
        and d["years"] == 50
        and d["stations"] == len(row["sites"])
        and d["opportunities"] == 1
        and d["prefetch"]
        and d["begin_count"] == [row["initial"]]
        and d["end_count"] == [row["step"]]
        and d["step_count"] == [row["updates"]]
        and rec["updated"] == [event["updated"]],
        "batch protocol",
    )
    if not event["updated"]:
        verify(bool(event["failure"]) and row["initial"] == row["step"], "failed batch")
        return
    v = d["segments"]
    verify(
        len(v) == 50
        and all(
            x["clock"] == i * 17520
            and x["year"] == i
            and x["offset"] == (i - 1) * 365
            and x["cold"] == (i == 1)
            and x["weight"] == float(i % 5 == 0)
            and x["reasons"] == [None]
            and x["alive"] == [True]
            for i, x in enumerate(v, 1)
        ),
        "calendar or mask",
    )
    verify(math.isfinite(event["step_norm"]) and math.isfinite(event["grad_norm"]), "update")
    np.testing.assert_allclose(np.mean([s["loss"][0] for s in v], 0), event["loss"], rtol=1e-12, atol=1e-12)
    w = d["anchors"]
    verify([x["year"] for x in w] == list(range(5, 51, 5)), "window")

    def change(key):
        values = np.asarray([x[key] for x in v[4::5]], dtype=np.float64).reshape(10, -1)
        verify(values.shape == (10, 2 * d["stations"]) and np.isfinite(values).all(), "non-finite stock")
        return np.diff(values, axis=0, prepend=0.0)

    actual, ref = change("stock"), change("reference")
    z = np.abs(actual - ref) / np.maximum(0.25, 0.1 * np.abs(ref))
    for k, expected in (
        ("predicted_change", actual),
        ("reference_change", ref),
        ("loss", np.where(z <= 1, 0.5 * z * z, z - 0.5)),
    ):
        np.testing.assert_allclose(np.asarray([x[k] for x in w]).reshape(10, -1), expected, rtol=1e-11, atol=1e-11)


def parent(home, ready, seed, arm, num):
    if num == 2:
        p = ready["parents"][f"s{seed}-{arm}"]
        return p["pin"], p["weights"], p["moments"], p["count"]
    prev = json.loads((home / train.name(seed, arm, 2) / "verified.json").read_bytes())
    return prev["fit"], prev["weights"], prev["moments"], prev["restored"]["adam"]


def endpoint(read, base, group, rec, index, ready, selected, prefix, pilot):
    seed, arm, e = rx.EPOCHS[group]
    f, fit = signed_report(read, "fit/release")
    cfg = f["config"]
    rt = f["runtime"]
    keys = ("parent", "start_weights", "start_moments", "initial")
    verify(tuple(cfg[k] for k in keys) == parent(base, ready, seed, arm, e), "weight or Adam break")
    order = train.schedule(e, pilot, seed)
    verify(
        cfg["init"] == seed
        and cfg["arm"] == arm
        and cfg["experiment"] == f"G{e}"
        and cfg["pilot"] == f["pilot"] == pilot
        and cfg["run"] == (rx.TRIAL if pilot else "cpu-01")
        and all(cfg[k] == v for k, v in order.items())
        and cfg["dataset"] == index["dataset"]
        and cfg["platform"]
        == dict(jax="0.10.1", jaxlib="0.10.1", optax="0.2.8", numpy="2.2.6", version="3.11.15", backend="cpu", x64=True)
        and all(cfg[k] == ready["identity"][k] for k in ("git", "plan", "dataset", "physics", "split", "shards"))
        and cfg["source"] == ready["identity"]["method"],
        "registered schedule or runtime",
    )
    jobs = [None] if pilot else rec["jobs"]
    count, link, rows = cfg["initial"], None, []
    lookup = prior.prior.shard_map(index)
    last = len(order["order"])
    selected.add(f"fit/batch-{last:03}.json")
    for i in range(1, last + 1):
        raw = read(f"fit/batch-{i:03}.json")
        r = json.loads(raw)
        count = train.receipt.audit(r, cfg, i, count, link, index, lookup)
        verify(
            r["job"] in jobs
            and r["detail"]["epoch"] == e
            and r["file"].startswith(f"state-{i:03}-")
            and rec["members"][prefix + "fit/" + r["file"]]["sha256"] == r["state"],
            "batch identity",
        )
        calendar(r)
        if not r["updates"] and rows:
            verify(r["state"] == rows[-1]["state"], "rejected batch changed state")
        if pilot:
            verify(
                [q["year"] for q in r["proof"]] == [5, 50]
                and all(q["unchanged_state"] and q["added_gradient"]["norm"] > 0 for q in r["proof"])
                and r["proof"][-1]["parameter_effect"]["norm"] > 0,
                "inactive loss",
            )
        else:
            verify(r["proof"] is None, "unexpected intervention")
        rows.append(r)
        link = sha(raw)
    failures = {str(r["batch"]): r["records"][0]["failure"] for r in rows if not r["updates"]}
    trained = [s for r in rows if r["updates"] for s in r["sites"]]
    verify(
        f["last"] == link
        and count == f["adam"] == cfg["initial"] + f["updates"]
        and f["updates"] == last - len(failures)
        and f["coverage"] == sum(order["order"], [])
        and trained == f["trained"]
        and f["failures"] == failures,
        "fit totals",
    )
    state_path = "fit/" + rows[-1]["file"]
    selected.add(state_path)
    state = flat_state(read(state_path), count, prior.PARAMS[arm])
    verify(state["state"] == rows[-1]["state"], "last optimizer")
    ev, pin = signed_report(read, "eval/release")
    b = ev["binding"]
    for info in (rt, ev["runtime"]):
        verify(
            info["launch"] == ready["identity"]
            and info["job"] in jobs
            and info["source"] == cfg["source"]
            and (pilot or info["checked"] == rx.PROOF),
            "processor identity",
        )
    sites = {data.FIRST_DEV} if pilot else set(data.plan.DEV)
    verify(
        b["endpoint"] == fit
        and b["weights"] == f["weights"]
        and b["moments"] == f["moments"]
        and b["stage"] == group
        and ev["old"] == prior.history()["inputs"]["D9-007"]
        and set(ev["sites"]) == sites
        and all(
            b[k] == cfg[k] for k in ("pilot", "source", "dataset", "git", "plan", "shards", "arm", "init", "split")
        ),
        "dev binding",
    )
    counts = dict(strict=0, signed=0)
    for s, h in ev["sites"].items():
        sub = "eval/" + s
        site, _ = signed_report(read, sub, h)
        verify(
            site["binding"] == b
            and site["site"] == s
            and set(site["modes"]) == (set() if s == data.MISSING else set(counts)),
            "site",
        )
        for mode, r in site["modes"].items():
            if "digest" in r:
                verify(rec["members"][prefix + sub + "/" + mode + ".npz"]["sha256"] == r["digest"], "forecast")
                counts[mode] += 1
    verify(counts == ev["success"] and "stations" in ev["tables"], "dev counts")
    for table, h in ev["tables"].items():
        path = "eval/release/" + table + ".tsv"
        selected.add(path)
        raw = read(path)
        verify(sha(raw) == h, "table")
        if table == "stations":
            scores = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
            verify(
                len(scores) == len(sites) * 4
                and {x["site"] for x in scores} == sites
                and {x["model"] for x in scores} == {group},
                "scope",
            )
    return dict(
        fit=fit,
        eval=pin,
        init=seed,
        arm=arm,
        stage=f"G{e}",
        seed=cfg["seed"],
        order=sha(data.encoded(cfg["order"])),
        restored=state,
        start_weights=cfg["start_weights"],
        start_moments=cfg["start_moments"],
        parent=cfg["parent"],
        initial=cfg["initial"],
        weights=f["weights"],
        moments=f["moments"],
        updates=f["updates"],
        failures=failures,
        seen=len(f["coverage"]),
        stations=len(trained),
        online_loss=math.fsum(x for r in rows if r["updates"] for x in r["records"][0]["loss"]) / len(trained),
        fit_wall_s=f["wall_s"],
        fit_cpu_s=f["cpu_s"],
        eval_wall_s=ev["wall_s"],
        eval_cpu_s=ev["cpu_s"],
        read_s=math.fsum(r["read_s"] for r in rows),
        batch_s=math.fsum(r["wall_s"] for r in rows),
        peak_mib=max(r["detail"]["memory"]["peak_mib"] for r in rows),
        counts=counts,
        tables=ev["tables"],
    )


def validate(ready):
    ident = ready["identity"]
    verify(
        ident["git"] == rx.EXECUTION
        and ident["plan"] == train.CONTRACT
        and ident["physics"] == pool.PHYSICS
        and ident["script"] == rx.SCRIPT
        and ident["method"] == pool.source(*ident["method"])
        and ident["history"] == prior.HISTORY
        and ident["shards"] == prior.prior.d11.SHARDS
        and ident["split"] == data.plan.SPLIT_SHA,
        "code or data binding",
    )
    verify(set(ready["parents"]) == {f"s{s}-{a}" for s, a in train.PAIRS}, "F1 parents")
    for s, a in train.PAIRS:
        pin = prior.prior.history()["run"]["arms"][a]["fit"] if s == 43 else train.PARENTS[s, a]
        verify(ready["parents"][f"s{s}-{a}"]["pin"] == pin, "F1 digest")


def status(read, rec, prefix, pilot, selected):
    jobs = [None] if pilot else rec["jobs"]
    start = json.loads(read(prefix + "start.json"))
    verify(start["job"] == jobs[0] and start["identity"]["git"] == rx.EXECUTION, "start")
    exits = {}
    for name in sorted(k for k in rec["members"] if k.startswith(prefix + "outcome-")):
        selected.add(name)
        row = json.loads(read(name))
        verify(row["job"] in jobs and row["identity"] == start["identity"], "outcome")
        exits.update(row["status"])
    targets = ("s17-intraday-G2", "s43-m96-G2") if pilot else rx.EPOCHS
    verify(exits == {n + "-" + k: 0 for n in targets for k in ("train", "eval")}, "incomplete child")
    return len(exits)


def recover(nas, group, target, pin=None):
    rec, inventory = rx.inventory(nas, group, pin)
    target = target.absolute()
    dest = target / group
    verify(dest.resolve() == dest and not dest.exists(), "new destination required")
    temp = target / f"pending-{time.time_ns()}"
    temp.mkdir(parents=True)
    with tarfile.open(nas / group / (group + ".tar"), "r:") as pack:

        def at(prefix, selected):
            return restore(pack, rec, prefix, temp, selected)

        if group == "results":
            selected = {rx.RUN + "start.json"}
            result = dict(exits=status(at("", selected), rec, rx.RUN, False, selected))
        else:
            pilot = group == "preflight"
            index = prior.prior.inputs.catalogue(nas.parent / data.TAG / "transport/data", prior.prior.d11.SHARDS)
            first = rx.OUT + rx.TRIAL + "/"
            if pilot:
                raw = at(first, {"ready.json"})("ready.json")
                selected = {first + "start.json"}
                result = dict(exits=status(at("", selected), rec, first, True, selected), checks={})
            else:
                raw = (target / "preflight/ready.json").read_bytes()
            verify(sha(raw) == rx.PROOF, "rehearsal proof")
            ready = json.loads(raw)
            validate(ready)
            for key in ready["checked"] if pilot else [group]:
                path = (first if pilot else rx.RUN) + key + "/"
                selected = {f"{s}/release/{p}.json" for s in ("fit", "eval") for p in ("run", "complete")}
                local = temp / key if pilot else temp
                read = restore(pack, rec, path, local, selected)
                item = endpoint(read, target, key, rec, index, ready, selected, path, pilot)
                verify(all((local / k).is_file() for k in selected), "missing readback")
                if pilot:
                    verify(ready["checked"][key] == dict(fit=item["fit"], score=item["eval"]), "pilot pair")
                    result["checks"][key] = item
                else:
                    result = item
    result.update(
        group=group, inventory=inventory, archive=rec["sha256"], members=len(rec["members"]), jobs=rec["jobs"]
    )
    rx.write_once(temp / "verified.json", result)
    temp.rename(dest)
    print(group, inventory["sha256"], result.get("counts"), result.get("restored", {}).get("adam"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nas", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("groups", nargs="+", choices=rx.GROUPS)
    a = p.parse_args()
    for group in a.groups:
        recover(a.nas, group, a.target)
