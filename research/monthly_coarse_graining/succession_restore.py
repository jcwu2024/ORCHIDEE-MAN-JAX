"""D12 cold recovery: check signed histories and existing arrays, without invoking a JAX device or scoring."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from . import canopy_closeout
from . import canopy_data as data
from . import forge_pool as pool
from . import succession_plan as plan
from . import succession_receive as rx
from . import succession_train as train
from .delivery_capture import sha, verify


def flat_state(raw, step, params):
    """NPZ order from shared_fit and optax.chain(clip, adam): parameters, count, first and second moments."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as tree:
        n, extra = divmod(len(tree.files) - 1, 3)
        verify(not extra and n > 0 and tree.files == [f"leaf{i}" for i in range(3 * n + 1)], "tree")
        a = [tree[k] for k in tree.files]
    verify(a[n].shape == () and a[n].dtype.kind == "i" and int(a[n]) == step, "Adam")
    verify(sum(v.size for v in a[:n]) == params, "architecture")
    for x, y, z in zip(a[:n], a[n + 1 : 2 * n + 1], a[2 * n + 1 :], strict=True):
        verify(
            x.shape == y.shape == z.shape
            and x.dtype == y.dtype == z.dtype == np.float64
            and all(np.isfinite(v).all() for v in (x, y, z)),
            "weights and moments",
        )

    def digest(values):
        h = hashlib.sha256()
        for v in values:
            h.update(v.tobytes())
        return h.hexdigest()

    return dict(state=sha(raw), adam=step, params=params, leaves=len(a), weights=digest(a[:n]), moments=digest(a[n:]))


def inventory(nas, group, pin=None):
    base = nas / group
    path = base / (group + ".json")
    if pin is not None:
        data.checked(path, pin)
    doc = json.loads(path.read_bytes())
    verify(doc["campaign"] == plan.TAG and doc["execution"] == rx.EXECUTION and doc["group"] == group, "campaign")
    expected = {group + ".tar", group + ".members.json"}
    if group == "preflight":
        expected.add("d12.bundle")
    verify(set(doc["files"]) == expected, "inventory")
    for name, rec in doc["files"].items():
        verify(data.checked(base / name, rec["sha256"]).stat().st_size == rec["bytes"], "truncated")
    manifest = json.loads((base / (group + ".members.json")).read_bytes())
    verify(
        manifest["sha256"] == doc["files"][group + ".tar"]["sha256"]
        and manifest["execution"] == rx.EXECUTION
        and manifest["group"] == group
        and manifest["campaign"] == plan.TAG,
        "members",
    )
    return manifest, dict(
        sha256=pool.digest(path), entries=len(expected), bytes=sum(x["bytes"] for x in doc["files"].values())
    )


def restore(archive, record, prefix, root, selection):
    """Read back a small independent subset. No extraction of arbitrary members."""

    def read(name):
        path = prefix + name
        info = archive.getmember(path)
        verify(info.isreg() and info.size < 32 * 2**20, "member type")
        raw = archive.extractfile(info).read()
        verify(sha(raw) == record["members"][path]["sha256"], "member bytes " + name)
        if name in selection:
            target = root / name
            verify(
                not target.exists()
                and not target.is_symlink()
                and target.resolve() == target
                and target.is_relative_to(root)
                and ".." not in target.parts,
                "recovery location",
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(raw)
            verify(target.read_bytes() == raw, "independent recovery")
        return raw

    return read


def inspect_epoch(read, group, record, index, pre, parent_fit, parent_steps):
    arm, key = group.split("-")
    stage, seed, order = plan.schedule(key)
    fit, token = canopy_closeout.signed_report(read, "fit/release")
    cfg = fit["config"]
    launch = fit["runtime"]["launch"]
    verify(
        launch["commit"] == cfg["git"] == rx.EXECUTION
        and launch["script"] == rx.SCRIPT
        and launch["protocol"] == cfg["plan"] == plan.PLAN
        and cfg["previous"] == plan.PREVIOUS
        and launch["code"] == cfg["source"] == pool.source(*cfg["source"])
        and cfg["shards"] == plan.d11.SHARDS
        and cfg["dataset"] == index["dataset"]
        and cfg["split"] == data.plan.SPLIT_SHA
        and fit["runtime"]["rehearsal"] == record["proof"] == pre["proof"]
        and fit["runtime"]["job"] in record["jobs"]
        and cfg["platform"]["x64"]
        and cfg["platform"]["backend"] == "cpu"
        and cfg["run"] == "run-01"
        and cfg["stage"] == stage
        and cfg["epoch"] == plan.EPOCH[key]
        and cfg["arm"] == arm
        and cfg["experiment"] == key
        and cfg["order"] == order
        and cfg["seed"] == seed
        and cfg["schedule"] == list(pool.STAGES[stage])
        and cfg["parent"] == parent_fit
        and cfg["parent_stage"] == plan.PARENT[key]
        and cfg["initial"] == parent_steps
        and not fit["pilot"],
        "training lineage",
    )
    if key != "F3":
        verify(
            fit["control"] and [cfg["start_weights"], cfg["start_adam"]] == pre["starts"][group], "first-batch control"
        )
    lookup = plan.shard_map(index)
    base = rx.RUN + group + "/fit/"
    link = None
    count = parent_steps
    rows = []
    for i in range(1, 92):
        raw = read(f"fit/batch-{i:03}.json")
        row = json.loads(raw)
        count = train.audit(row, cfg, i, count, link, index, lookup)
        verify(
            row["job"] in record["jobs"]
            and row["file"].startswith(f"state-{i:03}-")
            and record["members"][base + row["file"]]["sha256"] == row["state"],
            "broken state",
        )
        if not row["updates"] and rows:
            verify(rows[-1]["state"] == row["state"], "rejected batch changed optimizer")
        link = sha(raw)
        rows.append(row)
    summary = train.fit.summarize(rows)
    verify(
        summary == fit["summary"]
        and summary["seen"] == 363
        and summary["opportunities"] == 91
        and count == fit["adam"]
        and fit["last"] == link,
        "terminal count",
    )
    restored = flat_state(read("fit/" + rows[-1]["file"]), count, fit["runtime"]["nn"])
    verify(restored["state"] == rows[-1]["state"], "restored checkpoint")
    ev, ep = canopy_closeout.signed_report(read, "eval/release")
    b = ev["binding"]
    verify(
        b["endpoint"] == token
        and b["stage"] == key
        and b["arm"] == arm
        and b["git"] == cfg["git"]
        and b["source"] == cfg["source"]
        and b["dataset"] == cfg["dataset"]
        and b["split"] == cfg["split"]
        and ev["runtime"]["job"] in record["jobs"]
        and ev["runtime"]["launch"] == launch
        and ev["old"] == plan.history()["history"]
        and set(ev["sites"]) == set(data.plan.DEV),
        "endpoint",
    )
    counts = dict(strict=0, signed=0)
    for s, digest in ev["sites"].items():
        sub = "eval/" + s
        station, _ = canopy_closeout.signed_report(read, sub, digest)
        verify(
            station["site"] == s
            and station["binding"] == b
            and set(station["modes"]) == (set() if s == data.MISSING else set(counts)),
            "forecast scope",
        )
        for mode, m in station["modes"].items():
            if "digest" in m:
                path = rx.RUN + group + "/" + sub + "/" + mode + ".npz"
                verify(record["members"][path]["sha256"] == m["digest"], "forecast array")
                counts[mode] += 1
    verify(counts == ev["success"], "development counts")
    return dict(
        fit=token,
        eval=ep,
        counts=counts,
        restored=restored,
        initial=cfg["initial"],
        parent=cfg["parent"],
        seed=seed,
        years=cfg["schedule"][0],
        start_weights=cfg["start_weights"],
        start_adam=cfg["start_adam"],
        control=fit["control"],
        eval_wall_s=ev["wall_s"],
        eval_cpu_s=ev["cpu_s"],
        fit_wall_s=fit["wall_s"],
        fit_cpu_s=fit["cpu_s"],
        eval_median_s=ev["median_s"],
        **{k: v for k, v in summary.items() if k != "coverage"},
    )


def preflight(read, record):
    raw = read("ready.json")
    verify(sha(raw) == record["proof"], "rehearsal")
    ready = json.loads(raw)
    ident = ready["identity"]
    verify(
        ident["commit"] == rx.EXECUTION
        and ident["protocol"] == plan.PLAN
        and ident["script"] == rx.SCRIPT
        and ident["parents"] == plan.PARENT_TAR
        and ident["code"] == pool.source(*ident["code"]),
        "rehearsal source",
    )
    starts, controls = {}, {}
    for arm in pool.ARMS:
        for key in ("S", "B", "F2"):
            label = arm + "-" + key
            path = label + "/fit"
            sub = path + "/pause"
            r, pin = canopy_closeout.signed_report(read, sub, ready["passed"][sub])
            verify(
                r["pilot"]
                and r["cursor"]["next_batch"] == 2
                and r["config"]["arm"] == arm
                and r["cursor"]["adam"] == r["adam"]
                and r["runtime"]["launch"] == ident,
                "preflight",
            )
            starts[label] = [r["config"]["start_weights"], r["config"]["start_adam"]]
            row = json.loads(read(path + "/batch-001.json"))
            state = flat_state(read(path + "/" + row["file"]), r["adam"], r["runtime"]["nn"])
            verify(row["state"] == state["state"] and r["last"] == sha(data.encoded(row)), "trial recovery")
            if key == "F2":
                sub = path + "/resumed"
                v, _ = canopy_closeout.signed_report(read, sub, ready["passed"][sub])
                verify(
                    v["parent"] == pin
                    and v["cursor"] == r["cursor"]
                    and v["trials"]["2"]["sites"] == r["cursor"]["next_sites"]
                    and v["trials"]["91"]["sites"] == r["config"]["order"][-1],
                    "true checkpoint handoff",
                )
                for number, y in v["trials"].items():
                    trial = path + "/trial-" + number + "/"
                    line = read(trial + f"batch-{int(number):03}.json")
                    u = json.loads(line)
                    verify(
                        sha(line) == y["token"]
                        and u["records"] == [y["event"]]
                        and sha(read(trial + u["file"])) == u["state"],
                        "resume readback",
                    )
        loc = arm + "-F1/eval/release"
        ev, _ = canopy_closeout.signed_report(read, loc, ready["passed"][loc])
        verify(
            ev["success"] == dict(strict=1, signed=1)
            and ev["binding"]["endpoint"] == plan.history()["run"]["arms"][arm]["fit"],
            "replay",
        )
        controls[arm] = ev["checks"]
    return dict(proof=record["proof"], starts=starts, controls=controls)


def recover(nas, group, target, pin=None):
    record, inv = inventory(nas, group, pin)
    verify(target.resolve() == target and not target.exists(), "fresh independent destination")
    target.mkdir(parents=True)
    path = nas / group / (group + ".tar")
    prefix = rx.RUN + group + "/"
    if group == "preflight":
        prefix = rx.OUTPUT + record["trial"] + "/"
    if group == "results":
        prefix = rx.RUN + "scores-" + record["jobs"][-1] + "/"
    selected = set()
    for name in record["members"]:
        if name.startswith(prefix):
            k = name[len(prefix) :]
            if (
                group == "results"
                or k.endswith(("/release/run.json", "/release/complete.json"))
                or (group == "preflight" and k == "ready.json")
            ):
                selected.add(k)
    with tarfile.open(path, "r:") as archive:
        read = restore(archive, record, prefix, target, selected)
        if group in rx.ENDPOINTS:
            arm, key = group.split("-")
            index = plan.inputs.catalogue(nas.parent / data.TAG / "transport/data", plan.d11.SHARDS)
            if key == "F3":
                prior = json.loads((target.parent / (arm + "-F2") / "verified.json").read_bytes())
                parent = prior["fit"]
                count = prior["restored"]["adam"]
            elif key == "F2":
                first = plan.history()["run"]["arms"][arm]
                parent, count = first["fit"], first["step"]
            else:
                parent, count = data.manifest()["fit"][arm + "-" + plan.PARENT[key]], 0
            first = json.loads(read("fit/batch-091.json"))
            selected.update({"fit/batch-091.json", "fit/" + first["file"]})
            pre = json.loads((target.parent / "preflight/verified.json").read_bytes())
            result = inspect_epoch(read, group, record, index, pre, parent, count)
        elif group == "preflight":
            selected.update(
                k[len(prefix) :]
                for k in record["members"]
                if k.startswith(prefix) and ("/fit/state-001-" in k or k.endswith("/fit/batch-001.json"))
            )
            result = preflight(read, record)
        else:
            score, token = canopy_closeout.signed_report(lambda name: read(name.removeprefix("./")), ".")
            verify(
                score["plan"] == plan.PLAN
                and score["runtime"]["git"] == rx.EXECUTION
                and score["runtime"]["job"] == record["jobs"][-1]
                and score["runtime"]["rehearsal"] == record["proof"],
                "scoring job",
            )
            result = dict(score=token, tables=score["tables"])
            for key, pin0 in score["tables"].items():
                verify(sha(read(key + ".tsv")) == pin0, "table digest")
    verify(all((target / k).is_file() for k in selected), "recovery")
    result.update(
        inventory=inv, group=group, jobs=record["jobs"], archive=record["sha256"], members=len(record["members"])
    )
    rx.write_once(target / "verified.json", result)
    print(group, inv["sha256"], len(selected), result.get("counts"), result.get("restored", {}).get("adam"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nas", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("groups", nargs="+", choices=rx.GROUPS)
    args = p.parse_args()
    for item in args.groups:
        recover(args.nas, item, args.target / item)
