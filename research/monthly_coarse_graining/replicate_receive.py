"""Stream one finished D13 group at a time. Never create a second archive on the cluster."""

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
from . import forge_pool as pool
from . import replicate_plan as plan
from .delivery_capture import verify
from .succession_receive import write_once

EXECUTION = "91b9c7550e8eeeb20dfc1b5fbaf4e49bba083853"
BUNDLE = "6e555b448c5cb75d62c91bfd2ca46008027f8b9454424dfb34a71efab95a638d"
SCRIPT = "449d328cb683b5de5243fa26882ac368e46abd354f494470f3333477d016e97e"
OUT = "outputs/research/" + plan.TAG + "/"
TP = "transfer/" + plan.TAG + "/"
EPOCHS = {
    plan.name(s, arm, k): (lane, s, arm, k)
    for lane in plan.LANES
    for k in plan.STEPS[lane]
    for s in plan.LANES[lane]
    for arm in pool.ARMS
}
GROUPS = ("preflight", *EPOCHS, "results")


def paths(group, trial, jobs):
    verify(group in GROUPS and re.fullmatch(r"check-[0-9]{2}", trial), "scope")
    if group == "preflight":
        verify(not jobs, "preflight scope")
        return [OUT + trial, TP + trial + ".log"] + [
            TP + name
            for name in (
                "selected.txt",
                "identity.txt",
                "replicate.sh",
                "prescribed.zip",
                "register.py",
                "inputs.sha256",
            )
        ]
    verify(
        1 <= len(jobs) <= 3 and len(set(jobs)) == len(jobs) and all(re.fullmatch("[0-9]{1,14}", j) for j in jobs),
        "job IDs",
    )
    if group in EPOCHS:
        return [OUT + EPOCHS[group][0] + "-01/" + group]
    verify(len(jobs) >= 2, "two completed lanes")
    return [OUT + lane + "-01/start.json" for lane in plan.LANES] + [
        TP + f"replicate-{j}.{ext}" for j in jobs for ext in ("out", "err")
    ]


def layout(name, roots, group):
    p = PurePosixPath(name)
    verify(
        str(p) == name and not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name,
        "unsafe name",
    )
    ok = any(name == root or name.startswith(root + "/") for root in roots)
    if group == "results":
        ok = ok or bool(
            re.fullmatch(re.escape(OUT) + r"(?:extend|seeds)-01/(?:[a-zA-Z0-9-]+\.log|outcome-\d+\.json)", name)
        )
        ok = ok or name == TP + "resume.txt"
    verify(ok, "outside group " + name)


def inspect(path, group, trial, jobs, proof):
    roots = paths(group, trial, jobs)
    contents, seen = {}, set()
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            name = member.name
            layout(name, roots, group)
            verify(name.casefold() not in seen, "duplicate member")
            seen.add(name.casefold())
            if member.isdir():
                continue
            verify(member.isreg() and 0 <= member.size < 128 * 2**20, "unsafe or oversized member")
            with archive.extractfile(member) as f:
                contents[name] = dict(bytes=member.size, sha256=hashlib.file_digest(f, "sha256").hexdigest())
    verify(all(any(k == r or k.startswith(r + "/") for k in contents) for r in roots), "missing files")
    if group == "preflight":
        for path, pin in (
            (OUT + trial + "/ready.json", proof),
            (TP + "replicate.sh", SCRIPT),
            (TP + "prescribed.zip", plan.EXTRA),
        ):
            verify(contents[path]["sha256"] == pin, "preflight checksum " + path)
    elif group in EPOCHS:
        for k in ["fit"] if EPOCHS[group][-1] == "P" else ["fit", "eval"]:
            verify(roots[0] + "/" + k + "/release/complete.json" in contents, "unfinished " + group)
    else:
        for lane in plan.LANES:
            verify(any(k.startswith(OUT + lane + "-01/outcome-") for k in contents), "missing process exits")
    return contents


def command(group, trial, jobs, proof, via):
    parts = paths(group, trial, jobs)
    verify(re.fullmatch("[0-9a-f]{64}", proof) and via in ("cln01", "cln02"), "gateway or proof")
    rt = plan.prior.RT.as_posix()
    cmd = (
        f'set -e; cd {rt}; test "$(pwd -P)" = "{rt}"; test "$(hostname -s)" = ibtest03; '
        f'printf "%s  %s\\n" {proof} {OUT}{trial}/ready.json | sha256sum -c - >&2; '
        f'test "$(cat {TP}selected.txt)" = "{trial} {proof} {EXECUTION}"; '
    )
    if group in EPOCHS:
        for k in ["fit"] if EPOCHS[group][-1] == "P" else ["fit", "eval"]:
            cmd += f"test -f {parts[0]}/{k}/release/complete.json; "
    cmd += "set -- " + shlex.join(parts) + "; "
    if group == "results":
        for lane in plan.LANES:
            cmd += f'for f in {OUT}{lane}-01/*.log {OUT}{lane}-01/outcome-*.json; do test -f "$f"; set -- "$@" "$f"; done; '
        if len(jobs) == 3:
            cmd += f'set -- "$@" {TP}resume.txt; '
    cmd += 'for f in "$@"; do test "$(readlink -f "$f")" = "$PWD/$f"; done; exec tar -cf - -- "$@"'
    opts = [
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
        "ConnectionAttempts=1",
        "-o",
        "ConnectTimeout=35",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=6",
    ]
    if via == "cln02":
        opts += [
            "-o",
            "ProxyCommand=ssh -o HostName=192.168.11.2 -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -W %h:%p cln01",
        ]
    return [*opts, "test03", cmd]


def receive(home, nas, group, trial, jobs, proof, via):
    verify(home.is_absolute() and home.name == "replicate_18ece7ee" and home.resolve() == home, "campaign")
    verify(nas.is_absolute() and nas.name == plan.TAG and nas.resolve() == nas.parent.resolve() / plan.TAG, "NAS")
    base, dst = home / "archive" / group, nas.resolve() / group
    cmd = command(group, trial, jobs, proof, via)
    for folder, minimum in ((base, 32), (dst, 2)):
        verify(folder.resolve() == folder, "archive alias")
        folder.mkdir(parents=True, exist_ok=True)
        verify(shutil.disk_usage(folder).free > minimum * 2**30, "storage headroom")
    target = base / (group + ".tar")
    index = target.with_suffix(".members.json")
    if not target.exists():
        verify(not index.exists(), "archive missing")
        temp = target.with_suffix(f".{time.time_ns()}.partial")
        start = time.monotonic()
        with temp.open("xb") as stream:
            subprocess.run(cmd, stdout=stream, check=True, timeout=3600)
        dt = time.monotonic() - start
        members = inspect(temp, group, trial, jobs, proof)
        report = dict(
            campaign=plan.TAG,
            execution=EXECUTION,
            group=group,
            trial=trial,
            jobs=jobs,
            proof=proof,
            via=via,
            wall_s=dt,
            sha256=pool.digest(temp),
            bytes=temp.stat().st_size,
            members=members,
        )
        temp.rename(target)
        write_once(index, report)
    else:
        report = json.loads(index.read_bytes())
        verify(
            (report["trial"], report["jobs"], report["proof"], report["group"]) == (trial, jobs, proof, group)
            and pool.digest(target) == report["sha256"],
            "local receipt",
        )
    records = {path.name: canopy_archive.copy(path, dst / path.name, pool.digest(path)) for path in (target, index)}
    if group == "preflight":
        records["d13.bundle"] = canopy_archive.copy(home / "transfer/d13.bundle", dst / "d13.bundle", BUNDLE)
    verify(report["members"] == inspect(dst / target.name, group, trial, jobs, proof), "NAS contents")
    manifest = dst / (group + ".json")
    write_once(manifest, dict(campaign=plan.TAG, execution=EXECUTION, group=group, files=records))
    print(
        "received",
        group,
        round(report["wall_s"], 2),
        len(report["members"]),
        report["bytes"],
        pool.digest(manifest),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--nas", type=Path, required=True)
    p.add_argument("--trial", required=True)
    p.add_argument("--proof", required=True)
    p.add_argument("--job", action="append", default=[])
    p.add_argument("--via", choices=("cln01", "cln02"), default="cln01")
    p.add_argument("groups", nargs="+", choices=GROUPS)
    a = p.parse_args()
    for name in a.groups:
        receive(a.home, a.nas, name, a.trial, a.job, a.proof, a.via)
