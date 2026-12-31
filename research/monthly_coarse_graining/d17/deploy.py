"""Install an independent D17 source release from a verified, immutable Git ref.

Run with the public CPU interpreter on test01..04 after importing the bundle.
Only the small D17 directory is materialized per release. The other Python
sources are one immutable, content-addressed ZIP shared by subsequent refs.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
TAG = "hybrid-d17-20261231"
TP = RT / "transfer" / TAG
SHARED = TP / "shared-v1"
OUT = RT / "outputs/research" / TAG
DEPLOY = RT / "deployment"
REPO = DEPLOY / "repository.git"
REGISTRY = DEPLOY / "registry.json"
REL = "research/monthly_coarse_graining/d17"
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
SUPPORT = "da03f2de3563a01ef4508aa8bad2f343259d783eace0fc15370694bef776bab5"
ROUTES = "abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79"
VENV = RT.parent / ".venvs/orcjax_gpu"
REGKEY = "hybrid_d17_independent_20261231"


def must(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--git-dir=" + str(REPO), *args]).decode().strip()


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


def put(p, payload, mode=0o400):
    if not p.exists():
        with p.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        p.chmod(mode)
    must(p.resolve(strict=True) == p and p.read_bytes() == payload, str(p))


def support():
    """The detached archive contains 11 runtime libraries and Python add-ons only."""
    package = SHARED / "support-v1.zip"
    must(package.resolve(strict=True) == package and digest(package) == SUPPORT, "dependency archive")
    checks = {}
    with zipfile.ZipFile(package) as z:
        must(len(set(z.namelist())) == len(z.namelist()) == 149, "dependency count")
        for name in sorted(z.namelist()):
            p = SHARED / name
            must(name.startswith(("lib/", "python/")) and p.resolve() == p and p.is_relative_to(SHARED), name)
            p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            payload = z.read(name)
            put(p, payload, 0o500 if name.startswith("lib/") else 0o400)
            checks[str(p)] = sha(payload)
    return checks


def source(sha1):
    """Git tree, not the machine's branch tip or a historical execution checkout."""
    code, current = {}, {}
    for line in git("ls-tree", "-r", sha1, "--", "jax_orchidee", "research/monthly_coarse_graining").splitlines():
        attrs, path = line.split("\t", 1)
        mode, obj, oid = attrs.split()
        if path.startswith(REL + "/"):
            current[path] = oid
        elif path.endswith(".py"):
            code[path] = oid
        else:
            continue
        must(obj == "blob" and mode in ("100644", "100755") and ".." not in path, path)
    must(len(code) > 100 and "jax_orchidee/__init__.py" in code, "source inventory")
    material = {str(p) for p in Path("research").rglob("*") if p.is_file()}
    must(set(current) == material and REL + "/deploy.py" in current, "unexpected release files")
    for name, oid in current.items():
        path = Path(name)
        must(path.resolve() == Path.cwd() / path and git("hash-object", name) == oid, name)
    fingerprint = sha(canonical(code))
    archive = SHARED / ("src-" + fingerprint + ".zip")
    if not archive.exists():
        # One cat-file process, regular blobs only. Explicit directory entries allow namespace imports.
        parents = sorted({str(d) + "/" for k in code for d in Path(k).parents if str(d) != "."})
        raw = subprocess.check_output(
            ["git", "--git-dir=" + str(REPO), "cat-file", "--batch"],
            input="".join(oid + "\n" for oid in code.values()).encode(),
        )
        tmp = Path.cwd() / "src.pending"
        with zipfile.ZipFile(tmp, "x") as z:
            for directory in parents:
                z.writestr(zipfile.ZipInfo(directory), b"")
            i = 0
            for name, oid in code.items():
                stop = raw.index(b"\n", i)
                key, kind, amount = raw[i:stop].decode().split()
                must(key == oid and kind == "blob", name)
                i = stop + 1
                z.writestr(zipfile.ZipInfo(name), raw[i : i + int(amount)])
                i += int(amount) + 1
            must(i == len(raw), "trailing bytes")
        tmp.chmod(0o400)
        os.link(tmp, archive)
        tmp.unlink()
    must(archive.resolve(strict=True) == archive, "foreign archive")
    with zipfile.ZipFile(archive) as z:
        must([k for k in z.namelist() if not k.endswith("/")] == list(code), "wrong Python snapshot")
        for name, oid in code.items():
            b = z.read(name)
            must(hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == oid, name)
    return archive, current, fingerprint, len(code)


def register(rev, release, expected):
    # Cooperate with other research branches and reject concurrent changes under a different lock.
    with (TP / "register.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = REGISTRY.read_bytes()
        doc = json.loads(before)
        key = doc.setdefault(
            REGKEY,
            dict(
                branch="research/efficient-differentiable-hybrid",
                output=str(OUT),
                transfer=str(TP),
                scope="D17 independent immutable releases. Registration grants no compute budget.",
                releases={},
            ),
        )
        releases = key["releases"]
        if rev in releases:
            old = releases[rev]
            must(all(old[k] == v for k, v in release.items()), "registry identity")
            return old, sha(before)
        must(sha(before) == expected, "registry changed, recheck before registration")
        put(Path.cwd() / ("registry-before-" + expected[:12] + ".json"), before)
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        release.update(utc=stamp, registry_before=expected)
        releases[rev] = release
        doc["updated_utc"] = stamp
        raw = (json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
        with tempfile.NamedTemporaryFile(dir=DEPLOY, prefix=".d17-" + rev + "-", delete=False) as f:
            tmp = Path(f.name)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        tmp.chmod(REGISTRY.stat().st_mode & 0o777)
        must(json.loads(tmp.read_bytes()) == doc and REGISTRY.read_bytes() == before, "concurrent writer")
        tmp.replace(REGISTRY)
        must(REGISTRY.read_bytes() == raw, "registration readback")
        return release, sha(raw)


def main():
    ap = argparse.ArgumentParser()
    for key in ("revision", "commit", "bundle", "before"):
        ap.add_argument(key)
    a = ap.parse_args()
    must(
        sys.flags.isolated
        and not sys.flags.optimize
        and re.fullmatch(r"ibtest0[1-4]", socket.gethostname().split(".")[0]),
        "registration host",
    )
    must(re.fullmatch(r"r\d{2}", a.revision) and re.fullmatch(r"[a-f0-9]{40}", a.commit), "identity")
    here = TP / a.revision
    must(Path.cwd() == here and Path(__file__).resolve() == here / REL / "deploy.py", "registration location")
    for p in (here, SHARED, OUT, REPO, VENV):
        must(p.resolve(strict=True) == p, str(p))
    ref = f"refs/experiments/{TAG}/{a.revision}"
    must(git("rev-parse", ref) == a.commit and git("rev-parse", a.commit + ":jax_orchidee") == PHYSICS, "code")
    must(digest(here / "source.bundle") == a.bundle and not (REPO / "objects/info/alternates").exists(), "Git custody")
    archive, files, source_key, count = source(a.commit)
    checks = support()
    for name, pin in json.loads((here / REL / "environment.json").read_bytes()).items():
        p = (RT if name.startswith("toolchains/") else VENV) / name
        must(digest(p) == pin, str(p))
        checks[str(p)] = pin
    checks[str(archive)] = digest(archive)
    seal = OUT / "routes/receipt.json"
    must(digest(seal) == ROUTES, "teacher version")
    checks[str(seal)] = ROUTES
    for k in files:
        if k.endswith(".sh"):
            subprocess.run(["bash", "-n", k], check=True)
        checks[k] = digest(Path(k))
    put(here / "identity.txt", f"{a.commit} {archive.name}\n".encode())
    checks["identity.txt"] = digest(here / "identity.txt")
    put(here / "checks.sha256", "".join(f"{pin}  {p}\n" for p, pin in sorted(checks.items())).encode())
    release = dict(
        overlay=a.commit,
        physics=PHYSICS,
        mirror_ref=ref,
        path=str(here),
        bundle_sha256=a.bundle,
        split=checks[REL + "/groups.tsv"],
        checks=digest(here / "checks.sha256"),
        sources=str(archive),
        source_tree_sha256=source_key,
        python_files=count,
        archive_sha256=checks[str(archive)],
        support_sha256=SUPPORT,
        runtime=str(SHARED),
        environment=str(VENV),
        environment_pin=checks[REL + "/environment.json"],
        data_sha256=ROUTES,
        teacher_dirs=[str(OUT.parent / f"compact-d16-{x}-20261230") for x in ("formal", "vault")],
        training=f"bash {REL}/fit-d17.sh check",
        probe=f"bash {REL}/fit-d17.sh check 5",
        loss_sha256=sha(canonical(json.loads(Path(REL + "/loss_c.json").read_bytes()))),
    )
    release, after = register(a.revision, release, a.before)
    reg = here / "registration.json"
    if reg.exists():
        must(json.loads(reg.read_bytes())["release"] == release, "existing release")
    else:
        put(reg, canonical(dict(release=release, registry_after=after)))
    print("registered", a.revision, a.commit, count, archive.name, after)


if __name__ == "__main__":
    main()
