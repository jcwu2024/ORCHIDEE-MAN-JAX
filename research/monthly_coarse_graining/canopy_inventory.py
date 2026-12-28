"""Read-only D11 closeout inventory, streamed to test03 on stdin with Python -B.

No Git index refresh, checkout, shell interpolation, payload extraction, artifact
writes or network calls. Inspect tracked code, not teacher or prediction values.
"""

import collections
import datetime
import hashlib
import json
import os
import socket
import stat
import subprocess
from pathlib import Path

ROOT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
MIRROR = ROOT / "deployment/repository.git"
D9 = "hybrid-atlas-f5e254c1"


def run(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def entries(path):
    for root, dirs, files in os.walk(path, onerror=fail, followlinks=False):
        root = Path(root)
        for name in sorted(dirs + files):
            yield root / name


def fail(error):
    raise error


def measure(path, tracked=None):
    seen = set()
    extra, changed, eol, links, shared = [], {}, {}, {}, []
    missing = set(tracked or {})
    sizes = collections.Counter()
    children = collections.Counter()
    for p in (path, *entries(path)):
        x = p.lstat()
        mode = x.st_mode
        rel = p.relative_to(path).as_posix()
        key = x.st_dev, x.st_ino
        sizes["paths"] += 1
        if key not in seen:
            seen.add(key)
            sizes["allocated"] += 512 * x.st_blocks
            sizes["logical"] += x.st_size
            sizes["inodes"] += 1
            if x.st_nlink == 1 or stat.S_ISDIR(mode):
                sizes["single_inodes"] += 1
                sizes["single_allocated"] += 512 * x.st_blocks
            else:
                shared.append(rel)
        if stat.S_ISLNK(mode):
            links[rel] = os.readlink(p)
        if stat.S_ISDIR(mode):
            sizes["directories"] += 1
            continue
        if not stat.S_ISREG(mode):
            continue
        sizes["files"] += 1
        children[rel.split("/")[0]] += 1
        if tracked is None or rel.startswith(".git/"):
            continue
        if rel not in tracked:
            extra.append(rel)
            continue
        missing.remove(rel)
        flags, expected = tracked[rel]
        b = p.read_bytes()

        def blob(v):
            return hashlib.sha1(f"blob {len(v)}\0".encode() + v).hexdigest()

        if blob(b) != expected:
            if blob(b.replace(b"\r\n", b"\n")) == expected:
                eol[rel] = hashlib.sha256(b).hexdigest()
            else:
                changed[rel] = hashlib.sha256(b).hexdigest()
        if (flags == "100755") != bool(mode & stat.S_IXUSR):
            changed[rel] = "executable bit"
    return dict(
        **sizes,
        shared=shared[:20],
        shared_count=len(shared),
        links=links,
        extra_count=len(extra),
        extra=extra[:40],
        missing=sorted(missing),
        changed=changed,
        crlf=eol,
        by_top=dict(children),
    )


def checkout(path, registry):
    head = run(path, "rev-parse", "HEAD").decode().strip()
    tree = {}
    for part in run(path, "ls-tree", "-rz", "HEAD").split(b"\0"):
        if not part:
            continue
        info, name = part.split(b"\t", 1)
        mode, kind, blob = info.decode().split()
        if kind != "blob":
            raise ValueError("unexpected submodule")
        tree[name.decode()] = (mode, blob)
    # Diff the cached tree only. Compare working bytes to the recorded Git blobs separately.
    staged = run(path, "diff-index", "--cached", "--name-only", "HEAD", "--").decode().splitlines()
    obj = path / ".git/objects/info/alternates"
    attr = path / ".git/info/attributes"
    users = [
        v["path"]
        for v in registry["retained_checkouts"]
        if str(path / ".git/objects") in v.get("alternate_dependencies", [])
    ]
    registered = [v for v in registry["retained_checkouts"] if v["path"] == str(path)]
    in_mirror = (
        subprocess.run(
            ["git", "--git-dir=" + str(MIRROR), "cat-file", "-e", head + "^{commit}"], check=False
        ).returncode
        == 0
    )
    return dict(
        head=head,
        registered=registered,
        tracked=len(tree),
        staged=staged,
        in_mirror=in_mirror,
        alternates=obj.read_text().splitlines() if obj.exists() else [],
        registered_consumers=users,
        attributes=attr.read_text().splitlines() if attr.exists() else [],
        attributes_sha=sha(attr) if attr.exists() else None,
        **measure(path, tree),
    )


def main():
    if Path.cwd() != ROOT or not socket.gethostname().split(".")[0].startswith("ibtest"):
        raise ValueError("read-only CPU test-node inventory required")
    reg = ROOT / "deployment/registry.json"
    r = json.loads(reg.read_bytes())
    work, transfer, results = ROOT / "worktrees", ROOT / "transfer", ROOT / "outputs/research"
    out = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        node=socket.gethostname(),
        registry=sha(reg),
        checkouts={},
        transfer={},
        activity=[],
        reverse=[],
    )
    for path in sorted(work.glob("hybrid-*")):
        if path.is_dir() and path.resolve() == path:
            out["checkouts"][path.name] = checkout(path, r)
    for path in sorted(transfer.glob("hybrid-*")):
        if not path.is_dir() or path.resolve() != path:
            continue
        scripts = {}
        for p in sorted(path.iterdir()):
            if p.is_symlink() or not p.is_file() or p.suffix not in (".sh", ".py", ".sha256", ".bundle"):
                continue
            v = scripts[p.name] = dict(sha=sha(p), size=p.stat().st_size)
            if p.suffix in (".sh", ".py"):
                v["refs"] = [
                    line[:240]
                    for line in p.read_text(errors="replace").splitlines()
                    if any(
                        k in line for k in ("hybrid-", "worktrees/", "PYTHONPATH", "transfer/", "/outputs/research/")
                    )
                ][:24]
        out["transfer"][path.name] = scripts
    # Only reverse references pointing back into a Hybrid worktree are recorded.
    for alt in work.glob("hybrid-*/.git/objects/info/alternates"):
        for line in alt.read_text().splitlines():
            if "/worktrees/hybrid-" in line:
                out["reverse"].append([str(alt), line])
    out["d9"] = measure(results / D9)
    out["active_snapshots"] = {}
    for d in sorted(results.glob("hybrid-canopy-*")):
        out["active_snapshots"][d.name] = measure(d)
    for p in Path("/proc").iterdir():
        if not p.name.isdecimal() or p.name == str(os.getpid()):
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            cwd = os.readlink(p / "cwd")
            cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace")
            paths = [
                t for t in ("worktrees/hybrid-", "transfer/hybrid-", "outputs/research/hybrid-") if t in cmd or t in cwd
            ]
            if paths:
                out["activity"].append(dict(pid=p.name, cwd=cwd if "hybrid-" in cwd else None, links=paths))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    print(json.dumps(out, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
