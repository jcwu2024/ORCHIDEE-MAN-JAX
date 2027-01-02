"""Bind the D19 package and its unchanged D18 dependencies to the immutable r15 deployment and its read-only dependencies."""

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
TAG = "hybrid-d19-fit-01"
TP = RT / "transfer" / TAG
OUT = RT / "outputs/research" / TAG
OLD = RT / "outputs/research/hybrid-d17-20261231"
REL = "research/monthly_coarse_graining/d19"
HELPERS = REL[:-2] + "18"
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
    expected = set(git("ls-tree", "--name-only", "-r", commit, "--", REL, HELPERS).splitlines())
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
            old["releases"]["r15"] == parent and old["formal_jobs"]["17856850"]["closed"]["updates"] == 1922,
            "parent",
        )
        verify(rev == "r01" or re.fullmatch("r8[0-9]", rev), "release tag")
        for key, job in [("hybrid_d18_fit_01", "17877016"), ("hybrid_d18_eval_01", "17885415")]:
            closed = doc[key]["jobs"]["r01"]
            verify(closed["job"] == job and closed["closed"]["state"] == "COMPLETED", key)
        rec = doc.setdefault(
            KEY,
            dict(
                branch="research/efficient-differentiable-hybrid",
                transfer=str(TP),
                output=str(OUT),
                releases={},
                scope="D19 E2 transfer. Real preflight only. No training or payment until separately authorized.",
                jobs={},
                budget=None,
            ),
        )
        verify(not rec["jobs"], "prior submission")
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
        print("D19", rev, commit, sha(new))


if __name__ == "__main__":
    main()
