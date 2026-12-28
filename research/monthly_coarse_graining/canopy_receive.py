"""Read back only the named D11 evidence via SSH, without a second archive on shared storage."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath

from . import canopy_data as data
from . import canopy_run as launch
from . import forge_pool as pool
from .delivery_capture import verify

READY = "4d7a504d257ec851fd9c313100e40882482be3a884ad158952d1915df3cbfde5"


def requested(group, job):
    if group == "preflight":
        verify(job is None, "no job in a rehearsal")
        return [f"check-{i:02}{end}" for i in (1, 2, 3) for end in ("", ".pid", ".log")], [
            "identity.txt",
            "canopy.sh",
            "tool/source.attributes",
            "tool/source.sha256",
            "tool/r1",
            "tool/register.py",
            "tool/register_r2.py",
            "tool/before.txt",
            "tool/after.txt",
            "tool/before-r2.txt",
            "tool/after-r2.txt",
        ]
    verify(group == "epoch" and job and job.isascii() and job.isdecimal() and len(job) <= 14, "single numeric job")
    return ["epoch-01"], ["selected.txt", f"canopy-{job}.out", f"canopy-{job}.err"]


def verify_tar(path, group, job):
    output, implementation = requested(group, job)
    roots = {f"outputs/research/{data.TAG}/" + k for k in output} | {
        f"transfer/{data.TAG}/" + k for k in implementation
    }
    record = {}
    with tarfile.open(path, "r:") as archive:
        for entry in archive:
            name = entry.name
            parts = PurePosixPath(name)
            verify(
                any(name == k or name.startswith(k + "/") for k in roots)
                and not parts.is_absolute()
                and ".." not in parts.parts
                and "\\" not in name
                and name not in record
                and name == str(parts),
                "unexpected member",
            )
            if entry.isdir():
                continue
            verify(entry.isreg() and 0 <= entry.size < 512 * 2**20, "unsafe member")
            with archive.extractfile(entry) as f:
                record[name] = dict(bytes=entry.size, sha256=hashlib.file_digest(f, "sha256").hexdigest())
    verify(all(any(k == root or k.startswith(root + "/") for k in record) for root in roots), "missing required member")
    if group == "preflight":
        verify(record[f"outputs/research/{data.TAG}/check-03/ready.json"]["sha256"] == READY, "wrong receipt")
    return record


def receive(home, group, job, via):
    output, implementation = requested(group, job)
    home.mkdir(parents=True, exist_ok=True)
    dest = home / (group + ".tar")
    members_path = dest.with_suffix(".members.json")
    verify(not dest.exists() and not members_path.exists(), "already received")
    temp = dest.with_suffix(f".{time.time_ns()}.partial")
    opts = [
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "UpdateHostKeys=no",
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
        opts.extend(
            [
                "-o",
                "ProxyCommand=ssh -o HostName=192.168.11.2 -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -W %h:%p cln01",
            ]
        )
    paths = [f"outputs/research/{data.TAG}/" + k for k in output] + [
        f"transfer/{data.TAG}/" + k for k in implementation
    ]
    rt, output_root = launch.RT.as_posix(), launch.RESULT.as_posix()
    guard = (
        f'set -e; cd {rt}; test "$(pwd -P)" = "{rt}"; test "$(hostname -s)" = ibtest03; '
        + f'printf "%s  %s\\n" {READY} {output_root}/check-03/ready.json | sha256sum -c - >&2; '
        + "for f in "
        + " ".join(paths)
        + '; do test "$(readlink -f "$f")" = "$PWD/$f"; done; '
    )
    command = ["ssh", "-T", "-n", *opts, "test03", guard + "exec tar -cf - -- " + " ".join(paths)]
    t = time.monotonic()
    with temp.open("xb") as stream:
        # The complete epoch carries all optimizer checkpoints. Keep the SSH
        # liveness checks but allow a slow connection to finish a single copy.
        subprocess.run(command, stdout=stream, check=True, timeout=21600 if group == "epoch" else 7200)
    wall = time.monotonic() - t
    members = verify_tar(temp, group, job)
    receipt = dict(
        group=group,
        job=job,
        via=via,
        wall_s=wall,
        sha256=pool.digest(temp),
        size=temp.stat().st_size,
        members=members,
        entries=len(members),
    )
    temp.rename(dest)
    with members_path.open("x", encoding="utf8") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
    print(group, receipt["sha256"], len(members), receipt["size"], wall, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--group", choices=("preflight", "epoch"), required=True)
    p.add_argument("--job")
    p.add_argument("--via", choices=("cln01", "cln02"), default="cln01")
    args = p.parse_args()
    receive(args.home, args.group, args.job, args.via)
