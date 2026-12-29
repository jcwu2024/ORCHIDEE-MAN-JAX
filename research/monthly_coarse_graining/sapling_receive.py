"""Archive only closed D14 groups. Nothing is packed or removed on the shared cluster."""

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath

from . import canopy_archive
from . import canopy_data as data
from . import forge_pool as pool
from . import sapling_plan as plan
from . import sapling_training as train
from .delivery_capture import verify
from .succession_receive import write_once

EXECUTION = "b95c57ea90cfd3a25f1c911770b70e5c7f540c06"
PROOF = "446a863ed2accde1f07733e5167db64f06b05b3ecde55c58087fbbd84a26c5aa"
SCRIPT = "9fbedbf510a8e09d2c0912354c6d34edad9791773574b91ff57d2008e10f5008"
BUNDLE = "a8761c84b3b5713ebc97ee2f272962c6157aea4af5e38882e6a4a09a2fefd9d5"
OUT = "outputs/research/" + plan.TAG + "/"
TP = "transfer/" + plan.TAG + "/"
RUN = OUT + "cpu-01/"
TRIAL = "check-01"
EPOCHS = {train.name(s, a, e): (s, a, e) for e in (2, 3) for s, a in train.PAIRS}
GROUPS = ("preflight", *EPOCHS, "results")
JOB = "17784394"


def paths(group, jobs):
    verify(group in GROUPS, "D14 groups only")
    if group == "preflight":
        verify(not jobs, "pilot without allocation")
        return [
            OUT + TRIAL,
            *(
                TP + n
                for n in (
                    "overnight.txt",
                    "overnight-ready.txt",
                    "overnight-cpu.sh",
                    "check-01.log",
                    "submit-once-cpu-01",
                    "tools/paid.py",
                )
            ),
        ]
    verify(
        jobs and jobs[0] == JOB and len(set(jobs)) == len(jobs) and all(re.fullmatch("[0-9]{1,14}", j) for j in jobs),
        "D14 job receipts",
    )
    if group in EPOCHS:
        return [RUN + group]
    return [RUN + "start.json", *(TP + f"overnight-{j}.{ext}" for j in jobs for ext in ("out", "err"))]


def members(path, group, jobs):
    roots = paths(group, jobs)
    seen, files = set(), {}
    with tarfile.open(path, "r:") as pack:
        for m in pack:
            k = m.name
            name = PurePosixPath(k)
            inside = any(k == r or k.startswith(r + "/") for r in roots)
            if group == "results":
                inside |= bool(re.fullmatch(re.escape(RUN) + r"(?:[a-zA-Z0-9-]+\.log|outcome-\d+\.json)", k))
            verify(
                inside
                and re.fullmatch("[0-9a-zA-Z_./-]+", k)
                and str(name) == k
                and ".." not in name.parts
                and k.casefold() not in seen,
                "invalid member",
            )
            seen.add(k.casefold())
            if m.isdir():
                continue
            verify(m.isreg() and 0 <= m.size < 128 * 2**20, "unsafe member")
            with pack.extractfile(m) as f:
                files[k] = dict(bytes=m.size, sha256=hashlib.file_digest(f, "sha256").hexdigest())
    verify(all(any(k == r or k.startswith(r + "/") for k in files) for r in roots), "incomplete group")
    if group in EPOCHS:
        verify(all(roots[0] + f"/{p}/release/complete.json" in files for p in ("fit", "eval")), "unsealed pair")
    elif group == "preflight":
        verify(
            files[OUT + TRIAL + "/ready.json"]["sha256"] == PROOF
            and files[TP + "overnight-cpu.sh"]["sha256"] == SCRIPT,
            "pilot or script",
        )
    else:
        verify(any(k.startswith(RUN + "outcome-") for k in files), "no process receipt")
    return files


def command(group, jobs):
    roots = paths(group, jobs)
    rt = plan.RT.as_posix()
    cmd = (
        f'set -eu; cd {rt}; test "$(pwd -P)" = "{rt}"; test "$(hostname -s)" = ibtest03; '
        f'printf "%s  %s\\n" {PROOF} {OUT}{TRIAL}/ready.json | sha256sum -c - >&2; '
        f'test "$(cat {TP}overnight.txt)" = "{EXECUTION} {SCRIPT}"; '
    )
    if group in EPOCHS:
        for k in ("fit", "eval"):
            cmd += f"test -f {roots[0]}/{k}/release/complete.json; "
    cmd += "set -- " + shlex.join(roots) + "; "
    if group == "results":
        cmd += f'for f in {RUN}*.log {RUN}outcome-*.json; do test -f "$f"; set -- "$@" "$f"; done; '
    cmd += 'for f in "$@"; do test "$(readlink -f "$f")" = "$PWD/$f"; done; exec tar -cf - -- "$@"'
    return [
        "ssh",
        "-T",
        "-n",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=35",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=6",
        "test03",
        cmd,
    ]


def receive(home, nas, group, jobs):
    verify(home.is_absolute() and home.name == "sapling_8b333478" and home.resolve() == home, "E campaign")
    verify(
        nas.is_absolute() and nas.name == plan.TAG and nas.resolve() == nas.parent.resolve() / plan.TAG, "N campaign"
    )
    base, dst = home / "archive" / group, nas.resolve() / group
    cmd = command(group, jobs)
    for p, limit in ((base, 32), (dst, 2)):
        verify(p.resolve() == p, "alias")
        p.mkdir(parents=True, exist_ok=True)
        verify(shutil.disk_usage(p).free > limit * 2**30, "storage headroom")
    target = base / (group + ".tar")
    index = target.with_suffix(".members.json")
    meta = dict(campaign=plan.TAG, execution=EXECUTION, proof=PROOF, group=group, jobs=jobs)
    if not target.exists():
        verify(not index.exists(), "missing local archive")
        temp = target.with_suffix(f".{time.time_ns()}.partial")
        start = time.monotonic()
        with temp.open("xb") as f:
            subprocess.run(cmd, stdout=f, timeout=3600, check=True)
        elapsed = time.monotonic() - start
        report = dict(
            **meta,
            command=cmd,
            wall_s=elapsed,
            members=members(temp, group, jobs),
            sha256=pool.digest(temp),
            bytes=temp.stat().st_size,
        )
        temp.rename(target)
        write_once(index, report)
    else:
        report = json.loads(index.read_bytes())
        verify(
            all(report[k] == x for k, x in meta.items()) and pool.digest(target) == report["sha256"],
            "different group or digest",
        )
    inventory = {p.name: canopy_archive.copy(p, dst / p.name, pool.digest(p)) for p in (target, index)}
    if group == "preflight":
        inventory["v04.bundle"] = canopy_archive.copy(home / "tools/v04.bundle", dst / "v04.bundle", BUNDLE)
    verify(members(dst / target.name, group, jobs) == report["members"], "NAS readback")
    manifest = dst / (group + ".json")
    write_once(manifest, dict(**meta, files=inventory))
    print(group, round(report["wall_s"], 1), len(report["members"]), report["bytes"], pool.digest(manifest), flush=True)


def inventory(nas, group, pin=None):
    base = nas / group
    path = base / (group + ".json")
    if pin:
        data.checked(path, pin)
    info = json.loads(path.read_bytes())
    expected = {group + ".tar", group + ".members.json"}
    if group == "preflight":
        expected.add("v04.bundle")
        verify(info["files"]["v04.bundle"]["sha256"] == BUNDLE, "execution history")
    verify(
        set(info["files"]) == expected
        and info["campaign"] == plan.TAG
        and info["execution"] == EXECUTION
        and info["group"] == group
        and info["proof"] == PROOF,
        "identity",
    )
    paths(group, info["jobs"])
    for n, r in info["files"].items():
        verify(data.checked(base / n, r["sha256"]).stat().st_size == r["bytes"], "archive size")
    rec = json.loads((base / (group + ".members.json")).read_bytes())
    verify(
        all(rec[k] == info[k] for k in ("campaign", "execution", "group", "proof", "jobs"))
        and rec["sha256"] == info["files"][group + ".tar"]["sha256"],
        "index",
    )
    return rec, dict(
        sha256=pool.digest(path),
        entries=len(expected) + 1,
        bytes=path.stat().st_size + sum(x["bytes"] for x in info["files"].values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", required=True, type=Path)
    p.add_argument("--nas", required=True, type=Path)
    p.add_argument("--job", action="append", default=[])
    p.add_argument("groups", nargs="+", choices=GROUPS)
    a = p.parse_args()
    for group in a.groups:
        receive(a.home, a.nas, group, a.job)
