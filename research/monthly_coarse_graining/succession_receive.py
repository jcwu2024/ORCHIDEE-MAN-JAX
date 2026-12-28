"""Read back one immutable D12 endpoint at a time. No duplicate package on the shared volume."""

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
from . import succession_plan as plan
from .delivery_capture import verify

EXECUTION = "64bab151cfda74de488d7274cdedeb34c8aa968c"
BUNDLE = "06af378121d2b747c98858477ab4ea6af73620ac5b74d6b5f53c9b76e426b7ad"
SCRIPT = "2f13274cd71d442887acdc291eaa8db0be818b4013a184b8e33eaf8c2042df25"
OUTPUT = f"outputs/research/{plan.TAG}/"
TRANSFER = f"transfer/{plan.TAG}/"
RUN = OUTPUT + "run-01/"
ENDPOINTS = tuple(arm + "-" + k for k in plan.EPOCH for arm in pool.ARMS)
GROUPS = ("preflight", *ENDPOINTS, "results")


def requested(group, trial, jobs):
    verify(group in GROUPS and re.fullmatch(r"check-[0-9]{2}", trial), "scope")
    if group == "preflight":
        verify(not jobs, "rehearsal only")
        return [OUTPUT + trial, OUTPUT + trial + ".log"] + [
            TRANSFER + k
            for k in ("selected.txt", "identity.txt", "succession.sh", "parents.tar", "register.py", "inputs.sha256")
        ]
    verify(
        1 <= len(jobs) <= 2 and len(set(jobs)) == len(jobs) and all(re.fullmatch("[0-9]{1,14}", j) for j in jobs),
        "authorized job numbers",
    )
    if group in ENDPOINTS:
        return [RUN + group]
    return [RUN + "start.json", RUN + "scores-" + jobs[-1]] + [
        TRANSFER + f"succession-{job}.{ext}" for job in jobs for ext in ("out", "err")
    ]


def layout(name, roots, group):
    path = PurePosixPath(name)
    verify(
        str(path) == name
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and ":" not in name,
        "unsafe member " + name,
    )
    ok = any(name == root or name.startswith(root + "/") for root in roots)
    if group == "results":
        ok = ok or (
            name.startswith(RUN)
            and bool(
                re.fullmatch(
                    r"(?:[a-z0-9A-Z-]+\.log|outcome-[0-9]+\.json|scor(?:es|ing)-[0-9]+(?:/[^/]+)?)", name[len(RUN) :]
                )
            )
        )
    verify(ok, "out-of-scope member " + name)


def inspect(path, group, trial, jobs, proof):
    roots = requested(group, trial, jobs)
    members = {}
    seen = set()
    with tarfile.open(path, "r:") as archive:
        for entry in archive:
            name = entry.name
            layout(name, roots, group)
            verify(name.casefold() not in seen, "duplicate member")
            seen.add(name.casefold())
            if entry.isdir():
                continue
            verify(entry.isreg() and 0 <= entry.size < 512 * 2**20, "non-regular or oversized")
            with archive.extractfile(entry) as stream:
                members[name] = dict(bytes=entry.size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    verify(
        all(any(k == root or k.startswith(root + "/") for k in members) for root in roots), "missing required member"
    )
    if group == "preflight":
        for name, pin in (
            (OUTPUT + trial + "/ready.json", proof),
            (TRANSFER + "succession.sh", SCRIPT),
            (TRANSFER + "parents.tar", plan.PARENT_TAR),
        ):
            verify(members[name]["sha256"] == pin, "proof " + name)
    elif group in ENDPOINTS:
        for phase in ("fit", "eval"):
            verify(RUN + group + "/" + phase + "/release/complete.json" in members, "unsealed endpoint")
    else:
        verify(any(k.startswith(RUN + "outcome-") for k in members), "no process exits")
    return members


def command(group, trial, jobs, proof, via):
    parts = requested(group, trial, jobs)
    verify(re.fullmatch("[0-9a-f]{64}", proof) and via in ("cln01", "cln02"), "proof/gateway")
    rt = plan.RT.as_posix()
    cmd = (
        f'set -e; cd {rt}; test "$(pwd -P)" = "{rt}"; test "$(hostname -s)" = ibtest03; '
        f'printf "%s  %s\\n" {proof} {OUTPUT}{trial}/ready.json | sha256sum -c - >&2; '
        f'test "$(cat {TRANSFER}selected.txt)" = "{trial} {proof} {EXECUTION}"; '
    )
    if group in ENDPOINTS:
        for phase in ("fit", "eval"):
            cmd += f"test -f {RUN}{group}/{phase}/release/complete.json; "
    cmd += "set -- " + shlex.join(parts) + "; "
    if group == "results":
        # Keep failed-attempt logs and receipts as well. Never include the shared JIT directory.
        cmd += f"for f in {RUN}*.log {RUN}outcome-*.json {RUN}scoring-* {RUN}scores-*; do "
        cmd += f'if test -e "$f" && test "$f" != "{RUN}scores-{jobs[-1]}"; then set -- "$@" "$f"; fi; done; '
    cmd += 'for f in "$@"; do test "$(readlink -f "$f")" = "$PWD/$f"; done; exec tar -cf - -- "$@"'
    args = [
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
        "ConnectTimeout=60",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=10",
    ]
    if via == "cln02":
        args += [
            "-o",
            "ProxyCommand=ssh -o HostName=192.168.11.2 -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -W %h:%p cln01",
        ]
    return [*args, "test03", cmd]


def write_once(path, value):
    raw = data.encoded(value)
    if path.exists():
        verify(path.read_bytes() == raw, "immutable " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(raw)
        verify(path.read_bytes() == raw, "write readback")


def receive(home, nas, group, trial, jobs, proof, via):
    verify(home.is_absolute() and home.name == "succession_67abc5fd" and home.resolve() == home, "campaign")
    # A mapped network drive resolves to its UNC prefix on Windows. Guard the campaign below it.
    verify(nas.is_absolute() and nas.name == plan.TAG and nas.resolve() == nas.parent.resolve() / plan.TAG, "NAS")
    nas = nas.resolve()
    cmd = command(group, trial, jobs, proof, via)
    base = home / "archive" / group
    dst = nas / group
    for folder, minimum in ((base, 16), (dst, 1)):
        verify(folder.resolve() == folder, "aliased folder")
        folder.mkdir(parents=True, exist_ok=True)
        verify(shutil.disk_usage(folder).free > minimum * 2**30, "headroom")
    target = base / (group + ".tar")
    index = target.with_suffix(".members.json")
    if not target.exists():
        verify(not index.exists(), "lost payload")
        tmp = target.with_suffix(f".{time.time_ns()}.partial")
        t = time.monotonic()
        with tmp.open("xb") as stream:
            subprocess.run(cmd, stdout=stream, check=True, timeout=14400)
        elapsed = time.monotonic() - t
        members = inspect(tmp, group, trial, jobs, proof)
        report = dict(
            campaign=plan.TAG,
            execution=EXECUTION,
            group=group,
            trial=trial,
            jobs=jobs,
            proof=proof,
            via=via,
            wall_s=elapsed,
            sha256=pool.digest(tmp),
            bytes=tmp.stat().st_size,
            members=members,
        )
        tmp.rename(target)
        write_once(index, report)
    else:
        report = json.loads(index.read_bytes())
        verify(
            (report["trial"], report["jobs"], report["proof"], report["group"]) == (trial, jobs, proof, group)
            and pool.digest(target) == report["sha256"],
            "different local receipt",
        )
    entries = {path.name: canopy_archive.copy(path, dst / path.name, pool.digest(path)) for path in (target, index)}
    if group == "preflight":
        entries["d12.bundle"] = canopy_archive.copy(home / "transfer/d12.bundle", dst / "d12.bundle", BUNDLE)
    # Re-read independent NAS bytes and every member, do not accept the transfer exit code alone.
    verify(report["members"] == inspect(dst / target.name, group, trial, jobs, proof), "NAS contents")
    manifest = dst / (group + ".json")
    write_once(manifest, dict(campaign=plan.TAG, execution=EXECUTION, group=group, files=entries))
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
    for group in a.groups:
        receive(a.home, a.nas, group, a.trial, a.job, a.proof, a.via)
