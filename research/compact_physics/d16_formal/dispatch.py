"""Exact-split dispatch with sealed and nonsealed processes, one claim per station."""

import gc
import json
import os
import platform
import re
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

from . import archive as ar
from .plan import PHYSICAL, SAMPLE, require, sha

PREVIOUS = ar.RT / "outputs/research/compact-unified-54eef0c6"
OLD_RUN = "c93ab1344cbdbdb90579d75069be26b99902fdf9d0421377f117cafef664e466"
FLOOR = dict(kib=176 * 2**20, entries=16000)
BUDGET = 288 * 3600
MAX_BYTES = 224 * 2**20


def input_map(route):
    require(route in ("public", "sealed"), "route")
    rows = ar.plan(ar.TRANSFER / "master.json")
    if route == "public":
        return {k: r for k, r in rows.items() if r["role"] != "test"}
    # The sealed reference is only resolved inside the blind Slurm step.
    require(
        os.getenv("SLURM_JOB_ID")
        and os.getenv("COMPACT_ROUTE") == "sealed"
        and Path(os.environ["TMPDIR"]).is_relative_to(ar.VAULT),
        "no access to protected records",
    )
    roster = {k: r for k, r in rows.items() if r["role"] == "test"}
    raw = (PREVIOUS / "roll-all-01/run.json").read_bytes()
    require(sha(raw) == OLD_RUN, "physical chain")
    groups = json.loads(raw)["ranks"]["panel-01"]
    signatures = {k: x for v in groups.values() for k, x in v["items"].items() if x["role"] == "test"}
    require(signatures.keys() == roster.keys(), "sealed identity")
    for key, r in roster.items():
        entry = signatures[key]
        require(
            entry["key"] == key and entry["code"] == PHYSICAL and entry["status"] == "complete", "reference identity"
        )
        r.update(
            panel=entry["archive"],
            panel_receipt=entry["receipt"],
            warnings=entry["warnings"],
            strict_water=entry["strict"],
        )
    return roster


def rebind_reference(key, row, root):
    """A new process must recover the private driver identity from its signed source."""
    if row["role"] != "test":
        return row
    require(
        os.getenv("SLURM_JOB_ID")
        and os.getenv("COMPACT_ROUTE") == "sealed"
        and ar.VAULT in root.parents
        and Path(os.environ["TMPDIR"]) == root,
        "blind reference",
    )
    path = PREVIOUS / "panel-01/test" / key / "column.zip"
    require(path.resolve(strict=True) == path and path.parent.parent == PREVIOUS / "panel-01/test", "source path")
    with zipfile.ZipFile(path) as z:
        raw = z.read("run.json")
        require(sha(raw) == row["panel_receipt"] == z.read("receipt").decode("ascii").strip(), "source receipt")
    m = json.loads(raw)
    require(
        m["key"] == key and m["role"] == "test" and m["code"] == PHYSICAL and m["status"] == "complete",
        "sealed source identity",
    )
    return dict(row, days_digest=m["input"]["days_digest"])


def space(home, horizon):
    from research.compact_physics.supply import quota

    pin = quota.capture(home, horizon, paired=True)
    return dict(
        pin=pin,
        capacity=quota.capacity(
            *quota.receipt(home, pin), now=int(time.time()), horizon=horizon, disk=os.statvfs(home), minimum=FLOOR
        ),
    )


def folder(route, label):
    home = (ar.VAULT if route == "sealed" else ar.OUTPUT) / label
    require(home.resolve(strict=True) == home, "worker directory")
    return home


def context(code, route, label, rank):
    require(
        re.fullmatch("[0-9a-f]{40}", code)
        and len(os.sched_getaffinity(0)) == 1
        and Path.cwd() == ar.BASE
        and os.getenv("COMPACT_ROUTE") == route,
        "CPU environment",
    )
    pilot = label.startswith("sample-")
    job = os.getenv("SLURM_JOB_ID")
    if pilot:
        require(
            route == "public"
            and not job
            and rank == 0
            and re.fullmatch("sample-[0-9]{2}", label)
            and platform.node().split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04"),
            "pilot node",
        )
    else:
        require(
            re.fullmatch("batch-[0-9]{2}", label)
            and job
            and job.isdigit()
            and os.getenv("SLURM_JOB_PARTITION") == "cnall"
            and 0 <= rank < int(os.environ["SLURM_NTASKS"]) <= 24,
            "allocation",
        )
    return dict(
        **ar.BIND,
        kind="sample" if pilot else "production",
        job=job,
        code=code,
        rank=rank,
        label=label,
        host=platform.node(),
        cpu=next(iter(os.sched_getaffinity(0))),
    )


def read_json(path, expected):
    require(path.resolve(strict=True) == path, "metadata alias")
    raw = path.read_bytes()
    require(sha(raw) == expected, "metadata digest")
    return json.loads(raw)


def schedule(route, root, ctx, rows):
    if ctx["kind"] == "sample":
        return list(SAMPLE), 1, 1500
    path = ar.TRANSFER / "permits" / (ctx["label"] + ".json")
    permit = read_json(path, os.environ["D16_PERMIT"])
    require(ar.bound(permit) and permit["code"] == ctx["code"], "authorization identity")
    seconds, ranks = permit["seconds"], permit["ranks"]
    require(
        0 <= permit["used"]
        and permit["used"] + seconds * ranks <= BUDGET
        and ranks == int(os.environ["SLURM_NTASKS"])
        and seconds == int(os.environ["D16_SECONDS"])
        and 0 < seconds <= 43200,
        "CPU ceiling",
    )
    sample = permit["sample"]
    doc = read_json(ar.OUTPUT / sample["label"] / "read-0.json", sample["digest"])
    require(
        doc["code"] == ctx["code"] and doc["keys"] == list(SAMPLE) and doc["ok"] and doc["kind"] == "sample",
        "preflight",
    )
    if ctx["label"] == "batch-01":
        require(permit["used"] == 0 and permit["subset"] is None, "initial manifest")
        keys = list(rows)
    else:
        # The admission document must bind all earlier runs and an automatic
        # exclusion of already signed station files for this route.
        before = permit["prior"]
        require(before == [f"batch-{i:02}" for i in range(1, int(ctx["label"][-2:]))], "prior attempts")
        keys = [k for k in rows if not any((root.parent / b / "shards" / (k + ".zip")).exists() for b in before)]
        require(sha(ar.encode(keys)) == permit["subset"][route], "recovery subset")
    return keys, ranks, seconds


def reserve(root, key, rank):
    p = root / "claims" / key
    try:
        ar.write(p, str(rank).encode())
        return True
    except FileExistsError:
        require(p.is_file() and not p.is_symlink(), "claim")
        return False


def run(root, rows, ctx, keys, ranks, seconds):
    from research.compact_physics.physical import inputs, panel
    from research.compact_physics.renewal import campaign
    from research.compact_physics.supply import remote

    from . import producer

    pilot = ctx["kind"] == "sample"
    rank = ctx["rank"]
    folder = root / ("rank-" + str(rank))
    folder.mkdir()
    quota = space(folder, seconds + 600)
    runtime = remote.environment()
    assets = inputs.PaperAssets()
    require(
        all(assets.scope[k]["role"] == r["role"] and assets.rows[k]["njsc"] == r["njsc"] for k, r in rows.items()),
        "scope",
    )
    sequence = keys if pilot or not keys else panel.order(keys, rows, ranks, rank)
    deadline = None if pilot else int(os.environ["D16_END"])
    sealed = []
    errors = {}
    reserve_s = 480
    t0 = time.monotonic()
    for key in sequence:
        if not pilot and (deadline - time.time() < reserve_s or campaign.room() < 7500):
            print("reserve", rank, int(deadline - time.time()), campaign.room(), flush=True)
            break
        if not reserve(root, key, rank):
            continue
        row = rows[key]
        start = time.monotonic()
        try:
            dest = root / "shards" / (key + ".zip")
            require(not dest.exists() and not dest.is_symlink(), "destination")
            with tempfile.TemporaryDirectory(dir=folder) as scratch:
                src = Path(scratch) / dest.name
                info = producer.collect(src, Path(scratch), ctx, key, row, assets, deadline)
                require(info["bytes"] <= MAX_BYTES, "shard budget")
                ar.publish(src, dest)
                info.update(path=f"{ctx['label']}/shards/{key}.zip")
                seal = ar.write(root / "seals" / (key + ".json"), ar.encode(info))
                sealed.append(dict(key=key, seal=seal))
                print("sealed", key, int(time.monotonic() - start), info["bytes"], seal, flush=True)
        except Exception:
            errors[key] = traceback.format_exc()
            print("isolated", key, errors[key][-1800:], flush=True)
        gc.collect()
        if pilot and errors:
            break
        # Avoid repeating a common environmental failure for hundreds of sites.
        if not pilot and len(errors) >= 3 and not sealed:
            break
    result = dict(
        **ctx,
        results=sealed,
        errors=errors,
        capacity=quota,
        runtime=runtime,
        elapsed=time.monotonic() - t0,
        peak_kib=campaign.usage(),
    )
    pin = ar.write(folder / "report.json", ar.encode(result))
    ar.write(folder / "pin", (pin + "\n").encode())
    print("rank", rank, len(sealed), len(errors), pin, flush=True)


def fold(parity, data):
    x = np.frombuffer(data, np.uint8)
    if len(x) > len(parity):
        parity.resize(len(x), refcheck=False)
    parity[: len(x)] ^= x


def parity_proof(home, rank, verified):
    """One local recovery shard per rank. Restore a real member in memory before signing."""
    if not verified:
        return None
    parity = np.zeros(0, np.uint8)
    proof = []
    for row in verified:
        data = (home / "shards" / (row["key"] + ".zip")).read_bytes()
        require(len(data) == row["bytes"] and sha(data) == row["sha256"], "backup source")
        proof.append({k: row[k] for k in ("key", "bytes", "sha256")})
        fold(parity, data)
    name = f"recovery-{rank}.xor"
    pin = ar.write(home / name, parity.tobytes())
    rebuilt = bytearray((home / name).read_bytes())
    require(sha(rebuilt) == pin, "backup")
    vector = np.frombuffer(rebuilt, np.uint8)
    for v in proof[1:]:
        fold(vector, (home / "shards" / (v["key"] + ".zip")).read_bytes())
    require(
        sha(vector[: proof[0]["bytes"]]) == proof[0]["sha256"] and not vector[proof[0]["bytes"] :].any(), "recovery"
    )
    return dict(name=name, sha256=pin, bytes=len(vector), members=proof, restored=proof[0]["key"])


def reread(root, rows, ctx):
    rank = ctx["rank"]
    folder = root / ("rank-" + str(rank))
    pin = (folder / "pin").read_text().strip()
    log = read_json(folder / "report.json", pin)
    require(all(log[k] == v for k, v in ctx.items()), "rank identity")
    checked = []
    for item in log["results"]:
        key = item["key"]
        ack = read_json(root / "seals" / (key + ".json"), item["seal"])
        row = rebind_reference(key, rows[key], root)
        path = root / "shards" / (key + ".zip")
        v = ar.verify_shard(path, key, row, ctx["kind"], ctx["code"], ack["sha256"])
        require(
            ack == dict(v, path=f"{ctx['label']}/shards/{key}.zip") and rank == v["rank"] and ctx["job"] == v["job"],
            "readback",
        )
        checked.append(ack)
    recovery = parity_proof(root, rank, checked)
    keys = [v["key"] for v in checked]
    require(len(set(keys)) == len(keys), "duplicate")
    if ctx["kind"] == "sample":
        require(keys == list(SAMPLE) and all(q["windows"][0]["eligible"] for q in checked), "two formal controls")
    receipt = dict(**ctx, keys=keys, report=pin, recovery=recovery, ok=not log["errors"], errors=len(log["errors"]))
    token = ar.write(root / f"read-{rank}.json", ar.encode(receipt))
    print("independent-read", rank, len(checked), token, flush=True)


def gather(root, rows, ctx, keys, n):
    checked = {}
    faults = []
    used = []
    receipts = []
    for rank in range(n):
        read = root / f"read-{rank}.json"
        if not read.exists():
            faults.append(rank)
            continue
        tag = ar.digest(read)
        info = read_json(read, tag)
        require(
            info["rank"] == rank and info["job"] == ctx["job"] and info["code"] == ctx["code"] and ar.bound(info),
            "read identity",
        )
        report = read_json(root / f"rank-{rank}/report.json", info["report"])
        receipts.append(
            dict(rank=rank, sha256=tag, report=info["report"], peak_kib=report["peak_kib"], elapsed=report["elapsed"])
        )
        if not info["ok"]:
            faults.append(rank)
        require([v["key"] for v in report["results"]] == info["keys"], "verified keys")
        for item in report["results"]:
            key = item["key"]
            require(key in rows and key in keys and key not in checked, "key exclusion")
            a = read_json(root / "seals" / (key + ".json"), item["seal"])
            require(a["role"] == rows[key]["role"] and a["key"] == key and not a["fit_authorized"], "scope")
            checked[key] = a
        used.extend(report["errors"])
    missing = sorted(set(keys) - checked.keys())
    result = dict(
        **ctx,
        root=str(root.parent),
        sites=checked,
        expected=len(keys),
        missing=missing,
        errors=used,
        fit_authorized=False,
        receipts=receipts,
        failed_ranks=faults,
    )
    pin = ar.write(root / "index.json", ar.encode(result))
    ar.write(root / "index.sha256", (pin + "\n").encode())
    # This is the only sealed acknowledgement leaving the vault. No names,
    # per-window statistics, flags, or target-derived data in the public handoff.
    if ar.VAULT in root.parents:
        ack = dict(
            code=ctx["code"],
            job=ctx["job"],
            expected=len(keys),
            stored=len(checked),
            missing=len(missing),
            verified=not faults and not missing,
            fit_authorized=False,
        )
        ar.write(ar.TRANSFER / "permits" / (ctx["label"] + "-counts.json"), ar.encode(ack))
    print("gathered", len(checked), len(missing), pin)
    require(not missing and not faults, "incomplete allocation")


def main(mode, code, label, route):
    rank = int(os.getenv("SLURM_PROCID", 0))
    ctx = context(code, route, label, rank)
    root = folder(route, label)
    rows = input_map(route)
    keys, n, seconds = schedule(route, root, ctx, rows)
    if mode == "gather":
        gather(root, rows, ctx, keys, n)
    elif mode == "run":
        run(root, rows, ctx, keys, n, seconds)
    else:
        require(mode == "read", "mode")
        reread(root, rows, ctx)


if __name__ == "__main__":
    main(*sys.argv[1:])
