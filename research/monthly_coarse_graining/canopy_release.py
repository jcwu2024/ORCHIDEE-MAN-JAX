"""Copy already scored D11 tables and describe the actual F coverage. Never run a model locally."""

import argparse
import csv
import json
import tarfile
from pathlib import Path

from . import canopy_archive as archive
from . import canopy_closeout as audit
from . import canopy_data as data
from . import canopy_receive as rx
from . import canopy_run as launch
from . import canopy_train as train
from . import forge_pool as pool
from .delivery_capture import sha, verify
from .forge_release import portable_copy

JOB = "17763511"
SCORES = "2aec7c13260974cd0e974558f2925db579b8bd8a80b7b24f895461c6bb87167a"
BOX = "scores-m96-intraday"
TABLES = ("metrics", "changes", "cases", "failures")


def extract(base, dest, pin):
    """Extract only the predeclared reports, never the bulk training data or site arrays."""
    receipt = json.loads((base / "epoch.members.json").read_bytes())
    verify(receipt["job"] == JOB and receipt["group"] == "epoch" and receipt["sha256"] == pin, "unknown epoch archive")
    payload = data.checked(base / "epoch.tar", pin)
    prefix = f"outputs/research/{data.TAG}/epoch-01/"
    folders = [BOX] + [f"{arm}/{stage}" for arm in pool.ARMS for stage in ("fit", "eval")]
    files = [name + "/" + f for name in folders for f in ("run.json", "complete.json")]
    files.extend(f"{BOX}/{k}.tsv" for k in (*TABLES, "stations"))
    dest.mkdir(parents=True, exist_ok=False)
    with tarfile.open(payload, "r:") as z:
        for name in files:
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            item = z.getmember(prefix + name)
            verify(item.isreg() and item.size < 8 * 2**20, "unexpected table size")
            raw = z.extractfile(item).read()
            verify(sha(raw) == receipt["members"][item.name]["sha256"], "wrong table")
            with path.open("xb") as f:
                f.write(raw)
    result = json.loads((dest / BOX / "complete.json").read_bytes())["report"]
    verify(result == SCORES and data.sealed(dest / BOX, result)["runtime"]["job"] == JOB, "job mismatch")
    print(result)


def coverage(dest, fits):
    rows = []
    order = pool.groups("F")[1]
    for i, group in enumerate(order, 1):
        for s in group:
            record = dict(site=s, batch=i, size=len(group))
            for arm in pool.ARMS:
                r = fits[arm]["summary"]["coverage"][s]
                verify(r["batch"] == i and r["slots"] == r["tried"] == 1, "unmatched opportunity")
                record[arm + "_update"] = r["updated"]
                record[arm + "_days_in_update"] = r["days"]
            rows.append(record)
    verify(len(rows) == len({r["site"] for r in rows}) == 363, "duplicate or omitted site")
    with dest.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def own_table(dest, panels):
    """Copy each endpoint's existing means over all its paired sites, before intersections."""
    rows = []
    for key, panel in panels.items():
        scope, ref, mode = key.split("/")
        if scope != "history":
            continue
        for name, model in panel["models"].items():
            count = {k: model[k] for k in ("success", "paired", "signed_sites", "median_s")}
            rows.append(
                dict(
                    reference=ref,
                    mode=mode,
                    model=name,
                    total=panel["total"],
                    refs=panel["reference"],
                    **count,
                    **model["own"],
                )
            )
    verify(len(rows) == 20, "expected five endpoints and four strata")
    with dest.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def publish(folder, nas, out):
    meta = json.loads((folder / "receipts/nas-epoch.checked.json").read_bytes())
    record = json.loads((folder / "receipts/slurm-final.json").read_bytes())
    verify(meta["job"] == record["job"] == JOB and record["state"] == "COMPLETED", "only the successful job")
    base = folder / "review"
    boxes = {}
    for group in ("transport", "preflight", "epoch"):
        path = nas / group / (group + ".json")
        inv = json.loads(path.read_bytes())
        verify(inv["campaign"] == data.TAG and inv["group"] == group, "inventory provenance")
        boxes[group] = dict(sha256=pool.digest(path), bytes=inv["bytes"], entries=inv["entries"])
        if group == "epoch":
            verify(inv["files"]["epoch.tar"]["sha256"] == meta["archive"], "NAS member mismatch")
    verify(boxes["transport"]["sha256"] == audit.TRANSPORT, "transport mismatch")
    verify(
        boxes["preflight"]["sha256"] == "feef49869ad5a72765cd20788dac03a011cba140040804f305a79b65b241e01e", "rehearsal"
    )
    verify(meta["scores"] == SCORES and set(meta["arms"]) == set(pool.ARMS), "joint score identity")
    rows = data.sealed(base / BOX, SCORES)
    restored = json.loads((folder / "receipts/restore-epoch.json").read_bytes())
    verify(restored["inventory"] == boxes["epoch"]["sha256"], "different recovery inventory")
    ledger = json.loads((nas / "epoch/epoch.json").read_bytes())
    token = ledger["files"]["epoch.members.json"]["sha256"]
    members = json.loads(data.checked(nas / "epoch/epoch.members.json", token).read_bytes())["members"]
    fits = {}
    for arm, r in meta["arms"].items():
        fit = fits[arm] = data.sealed(base / arm / "fit", r["fit"])
        test = data.sealed(base / arm / "eval", r["eval"])
        verify(test["success"] == r["counts"] and rows["endpoints"][arm + "-F"] == r["eval"], "model mismatch")
        prefix = f"outputs/research/{data.TAG}/epoch-01/{arm}/fit/"
        recovered = restored["states"][arm]
        verify(
            recovered["batch"] == 91
            and recovered["state"] == members[prefix + "batch-091/state.npz"]["sha256"]
            and recovered["adam"] == r["step"]
            and recovered["params"] == fit["runtime"]["nn"],
            "restored state",
        )
        r.update(
            parent=fit["config"]["parent"],
            parameters=fit["runtime"]["nn"],
            restored=recovered,
            first_update=fit["control"],
            fit_wall_s=fit["wall_s"],
            fit_cpu_s=fit["cpu_s"],
            eval_wall_s=test["wall_s"],
            eval_cpu_s=test["cpu_s"],
        )
    out.mkdir(parents=True, exist_ok=False)
    tables = {}
    for name in TABLES:
        dest = out / ("CANOPY_" + name.upper() + ".tsv")
        tables[dest.name] = portable_copy(base / BOX / (name + ".tsv"), dest, rows["tables"][name])
    path = out / "CANOPY_COVERAGE.tsv"
    coverage(path, fits)
    tables[path.name] = pool.digest(path)
    path = out / "CANOPY_OWN.tsv"
    own_table(path, rows["summary"])
    tables[path.name] = pool.digest(path)
    manifest = dict(
        campaign=data.TAG,
        execution=archive.REVISION,
        physics=pool.PHYSICS,
        protocol=train.PLAN,
        previous_manifest=data.D10,
        dataset=data.manifest()["pins"]["data"],
        split=pool.history()["split"],
        seed=pool.groups("F")[0],
        schedule=pool.STAGES["F"],
        controls=launch.CONTROLS,
        shards=launch.SHARDS,
        preflight=rx.READY,
        run=meta,
        slurm=record,
        score_wall_s=rows["wall_s"],
        inventory=boxes,
        history=rows["history"],
        common={k: v["common"] for k, v in rows["summary"].items()},
        score_inputs=rows["endpoints"],
        original=rows["tables"],
        tables=tables,
    )
    with (out / "CANOPY_MANIFEST.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(manifest, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    check(out)


def check(folder):
    path = folder / "CANOPY_MANIFEST.json"
    r = json.loads(path.read_bytes())
    verify(r["execution"] == archive.REVISION and r["physics"] == pool.PHYSICS and r["run"]["job"] == JOB, "release")
    verify(
        r["protocol"] == pool.digest(pool.HERE / "CANOPY_PROTOCOL.md") and r["previous_manifest"] == data.D10, "plan"
    )
    verify(r["run"]["scores"] == SCORES and r["seed"] == pool.groups("F")[0], "score and order")
    verify(set(r["tables"]) == {"CANOPY_" + k.upper() + ".tsv" for k in (*TABLES, "coverage", "own")}, "table list")
    for name, pin in r["tables"].items():
        data.checked(folder / name, pin)
    with (folder / "CANOPY_METRICS.tsv").open(encoding="utf8", newline="") as f:
        seen = set()
        for row in csv.DictReader(f, delimiter="\t"):
            key = "/".join(row[k] for k in ("scope", "reference", "mode"))
            sites = r["common"][key]
            verify(len(sites) == len(set(sites)) == int(row["common"]) and set(sites) <= set(data.plan.DEV), "panel")
            seen.add(key)
        verify(len(seen) == len(r["common"]) == 16, "incomplete panels")
    print("verified", pool.digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--base", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--pin", required=True)
    pu = sub.add_parser("publish")
    pu.add_argument("--home", type=Path, required=True)
    pu.add_argument("--nas", type=Path, required=True)
    pu.add_argument("--out", type=Path, required=True)
    sub.add_parser("check").add_argument("--folder", type=Path, default=pool.HERE)
    args = p.parse_args()
    if args.mode == "extract":
        extract(args.base, args.out, args.pin)
    elif args.mode == "publish":
        publish(args.home, args.nas, args.out)
    else:
        check(args.folder)
