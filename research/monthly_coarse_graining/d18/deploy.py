"""Bind a new D18 overlay to the immutable r15 deployment and its read-only dependencies."""

import datetime
import fcntl
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
BASE = RT / "transfer/hybrid-d17-20261231/r15"
R15 = "1040c792eb8f851d305c8f95f0d8f77f087920c3"
FIT = Path.cwd().parent == RT / "transfer/hybrid-d18-fit-01"
EVAL = Path.cwd().parent == RT / "transfer/hybrid-d18-eval-01"
TAG = "hybrid-d18-eval-01" if EVAL else "hybrid-d18-fit-01" if FIT else "hybrid-d18-20270101"
TP = RT / "transfer" / TAG
OUT = RT / "outputs/research" / TAG
OLD = RT / "outputs/research/hybrid-d17-20261231"
REL = "research/monthly_coarse_graining/d18"
DEP = RT / "deployment"
REPO = DEP / "repository.git"
KEY = TAG.replace("-", "_")


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--git-dir=" + str(REPO), *args]).decode().strip()


def write(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    verify(path.resolve() == path and path.read_bytes() == raw, "receipt")


def main():
    rev, commit, bundle, previous = sys.argv[1:]
    verify(
        sys.flags.isolated
        and not sys.flags.optimize
        and re.fullmatch("ibtest0[1-4]", socket.gethostname().split(".")[0]),
        "test node",
    )
    wd = TP / rev
    verify(
        wd == Path.cwd() and re.fullmatch("r[0-9]{2}", rev) and re.fullmatch("[a-f0-9]{40}", commit),
        "working directory",
    )
    for p in (BASE, TP, OUT, OLD, wd, REPO, DEP, DEP / "registry.json"):
        verify(p.resolve(strict=True) == p, str(p))
    ref = f"refs/experiments/{TAG}/{rev}"
    verify(git("rev-parse", ref) == commit and sha((wd / "source.bundle").read_bytes()) == bundle, "unbound commit")
    verify(
        git("rev-parse", commit + ":jax_orchidee")
        == git("rev-parse", R15 + ":jax_orchidee")
        == "6219279e75803ed1d36847771e56e18689a55001",
        "physics",
    )
    verify(not (REPO / "objects/info/alternates").exists(), "external git objects")
    raw = (BASE / "registration.json").read_bytes()
    verify(sha(raw) == "be3afbaec275509db6edcbcd3969c0511e7e375c506b27c587d6cf2fbad14601", "r15 changed")
    parent = json.loads(raw)["release"]
    verify(parent["overlay"] == R15 and parent["checks"] == sha((BASE / "checks.sha256").read_bytes()), "r15 release")
    subprocess.run(["sha256sum", "--quiet", "-c", "checks.sha256"], cwd=BASE, check=True)
    files = {str(p) for p in Path("research").rglob("*") if p.is_file()}
    expected = set(git("ls-tree", "--name-only", "-r", commit, "--", REL).splitlines())
    verify(files == expected and REL + "/deploy.py" in files, "extra file")
    pins = {}
    for k in sorted(files):
        p = Path(k)
        verify(p.resolve() == wd / k and git("hash-object", k) == git("rev-parse", commit + ":" + k), k)
        if k.endswith(".sh"):
            subprocess.run(["bash", "-n", k], check=True)
        pins[k] = sha(p.read_bytes())
    content = "".join(f"{v}  {k}\n" for k, v in pins.items()).encode()
    write(wd / "commit.txt", (commit + "\n").encode())
    write(wd / "checks.sha256", content)
    registry = DEP / "registry.json"
    with (DEP / ".registry.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = registry.read_bytes()
        verify(sha(before) == previous, "registry changed")
        doc = json.loads(before)
        old = doc["hybrid_d17_independent_20261231"]
        verify(
            old["releases"]["r15"] == parent and old["formal_jobs"]["17856850"]["closed"]["updates"] == 1922, "parent"
        )
        if EVAL:
            verify(rev in ("r01", "r02", "r80", "r81", "r82", "r83"), "evaluation release")
            original = doc["hybrid_d18_fit_01"]["jobs"]["r01"]
            verify(original["closed"]["state"] == "COMPLETED" and original["job"] == "17877016", "unverified fit")
            entry = doc.setdefault(
                KEY,
                dict(
                    branch="research/efficient-differentiable-hybrid",
                    transfer=str(TP),
                    output=str(OUT),
                    releases={},
                    scope="Forward only, D18-01 frozen E2 and E3. 535 train, 67 validation. No test or updates.",
                    budget=dict(
                        r01=7.2,
                        r02=4.8,
                        total_CNY=12.0,
                        nodes=1,
                        gpu=1,
                        cpu=4,
                        partition="gnall",
                        attempts_per_revision=1,
                        requeue=False,
                    ),
                ),
            )
            jobs = entry.get("jobs", {})
            verify(rev not in jobs and all("closed" in j for j in jobs.values()), "pending/duplicate evaluation")
            if rev == "r02":
                verify(jobs["r01"]["closed"]["terminal"] and jobs["r01"]["closed"]["missing"], "nothing to repair")
        if FIT:
            verify(rev in ("r01", "r80", "r81", "r82", "r83"), "fit release")
            verify(doc["hybrid_d18_20270101"]["jobs"]["r91"]["closed"]["state"] == "COMPLETED", "pilot not closed")
            doc.setdefault(
                KEY,
                dict(
                    branch="research/efficient-differentiable-hybrid",
                    transfer=str(TP),
                    output=str(OUT),
                    releases={},
                    scope="D18-01 E6 transfer, three epochs. r8x only free CPU checks.",
                    budget=dict(
                        rev="r01",
                        nodes=1,
                        cpu=4,
                        gpu=1,
                        partition="gnall",
                        hours=7,
                        limit="06:59:00",
                        total_CNY=16.8,
                        attempts=1,
                        requeue=False,
                    ),
                ),
            )
            verify(not doc[KEY].get("jobs"), "allocation already attempted")
        rec = doc.setdefault(
            KEY,
            dict(
                branch="research/efficient-differentiable-hybrid",
                transfer=str(TP),
                output=str(OUT),
                releases={},
                scope="Paired validation, blocked-batch diagnosis, D18 pilot. No training. r90 once, r91 gaps only.",
                budget={
                    "r90": 7.2,
                    "r91": 4.8,
                    "total_CNY": 12.0,
                    "nodes": 1,
                    "gpu": 1,
                    "cpu": 4,
                    "partition": "gnall",
                },
            ),
        )
        verify(rec["transfer"] == str(TP) and rec["output"] == str(OUT) and rev not in rec["releases"], "revision")
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        release = dict(
            rev=rev,
            commit=commit,
            mirror_ref=ref,
            base=str(BASE),
            parent_sha=R15,
            archive_sha256=parent["archive_sha256"],
            data_sha256=parent["data_sha256"],
            loss_sha256=parent["loss_sha256"],
            source_sha256=bundle,
            checks=sha(content),
            output=str(OUT),
            path=str(wd),
            registry_before=previous,
            utc=stamp,
        )
        rec["releases"][rev] = release
        doc["updated_utc"] = stamp
        write(wd / "registry-before.json", before)
        new = (json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
        pending = DEP / ("." + KEY + "-" + rev + "-" + previous[:12] + ".pending")
        write(pending, new)
        pending.chmod(registry.stat().st_mode & 0o777)
        verify(registry.read_bytes() == before, "registry conflict")
        pending.replace(registry)
        verify(registry.read_bytes() == new, "registry write")
        write(
            wd / "registration.json",
            json.dumps(dict(release=release, registry_after=sha(new)), sort_keys=True).encode(),
        )
        print("D18", rev, commit, sha(new))


if __name__ == "__main__":
    main()
