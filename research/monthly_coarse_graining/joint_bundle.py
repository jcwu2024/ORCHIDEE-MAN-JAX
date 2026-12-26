"""Write-once D7 study ZIP, separate from per-station payloads. Verify and reopen from N:."""

import argparse
import hashlib
import subprocess
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter

from . import joint_archive as backup
from . import joint_common as jc
from . import joint_fit as fit
from . import joint_plan as plan
from . import multisoil_archive as tree
from .delivery_capture import sha, verify

BASELINE = jc.OUT.parent / "growth_a9103e80" / "m96-18" / "runtime-01" / "model"
NAME = "study.zip"


def inventory(root):
    items = {}
    home = tree.checked(root / jc.OUT)
    # Never add a live campaign, a scratch folder or any old training data by glob.
    required = {"logs", "storage", "eval", "use", "fit", "report-01", "figure-01", "canopy-01"}
    required.update(p.name for p in home.glob("canopy-0[2-9]") if p.is_dir())
    dirs = {entry.name for entry in home.iterdir()}
    verify(dirs == required | {"sites"}, "review extra or missing output before packaging")
    for directory in (root / BASELINE, *(home / k for k in sorted(required))):
        files, _ = tree.tree(tree.checked(directory))
        verify(files and not any(f.endswith(".tmp") for f in files), "empty or unfinished output")
        for name, size in files.items():
            path = directory / name
            n, digest = tree.stream_file(path)
            verify(n == size, "changing file")
            items[path.relative_to(root).as_posix()] = dict(size=size, sha256=digest)
    return items


def member_ok(name):
    parts = name.split("/")
    for p in parts:
        tree.component(p)
    return name.startswith((jc.OUT.as_posix() + "/", BASELINE.as_posix() + "/"))


def verify_zip(archive, items, output=None):
    """Hash every member, reject duplicates, aliases and path escape before writing."""
    verify(items and len(items) == len({k.casefold() for k in items}), "ambiguous member")
    with zipfile.ZipFile(archive, "r") as src:
        verify(src.namelist() == sorted(items), "archive member mismatch")
        verify(all(member_ok(k) and src.getinfo(k).file_size == v["size"] for k, v in items.items()), "scope or size")
        if output is not None:
            output = tree.checked(output)
            output.mkdir(parents=True, exist_ok=False)
        for name, entry in items.items():
            h = hashlib.sha256()
            with src.open(name) as file:
                while block := file.read(tree.CHUNK):
                    h.update(block)
            verify(h.hexdigest() == entry["sha256"], name)
            if output is not None:
                target = output / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f, src.open(name) as file:
                    while block := file.read(tree.CHUNK):
                        verify(f.write(block) == len(block), "short restore")
                verify(tree.stream_file(target) == (entry["size"], entry["sha256"]), "restored entry")


def restore_models(root):
    import jax

    from . import joint_scores as scores
    from . import shared_fit

    _, norm = fit.frozen(root)
    result = {}
    for arm in fit.ARMS:
        p, stamp, link = fit.restore(root, arm, norm)
        folder = root / jc.OUT / "fit" / f"{arm}-01" / fit.ck.name(fit.TOTAL)
        init, _ = shared_fit.optimizer(fit.RATE)
        moments = shared_fit.load_tree(folder / "adam.npz", stamp["adam"], init(p))
        result[arm] = dict(**link, adam=stamp["adam"], adam_leaves=len(jax.tree.leaves(moments)))
    scores.audit_fits(root)
    report, token = jc.receipt(root / jc.OUT / "report-01", "summary")
    for key, row in report["tables"].items():
        verify(sha((root / jc.OUT / "report-01" / f"JOINT_{key}.tsv").read_bytes()) == row["sha256"], key)
    return dict(base=fit.PACKAGE, report=token, models=result)


def pack(root, archive, attempt):
    started = perf_counter()
    plan.registered()
    home = tree.checked(archive)
    verify(home.name == backup.NAME and home.parent.name == "ORCHIDEE-MAN-JAX", "D7 study only")
    target = home / f"study-{attempt:02}"
    members = inventory(root)
    n = sum(v["size"] for v in members.values())
    tree.space(target, n + 2**24, 60)
    target.mkdir(exist_ok=False)
    tree.write(target / "members.json", members)
    path = target / NAME
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as out:
        for key in sorted(members):
            out.write(root / key, key)
    verify_zip(path, members)
    verify(inventory(root) == members, "source changed during copy")
    scratch = tree.checked(root / "tmp" / plan.NAME)
    scratch.mkdir(parents=True, exist_ok=True)
    tree.space(scratch, n + 2**24, 80)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="d7-study-") as name:
        view = Path(name) / "recovered"
        verify_zip(path, tree.read(target / "members.json"), view)
        restored = restore_models(view)
    size, token = tree.stream_file(path)
    info = dict(
        archive=NAME,
        digest=token,
        bytes=size,
        files=len(members),
        payload=n,
        verified=restored,
        members=tree.stream_file(target / "members.json")[1],
        protocol=plan.PROTOCOL,
        source=sha(Path(__file__).read_bytes()),
        wall_s=perf_counter() - started,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    tree.write(target / "complete.json", info)
    verify(tree.read(target / "complete.json") == info, "archive receipt")
    print(target.name, len(members), size, token, tree.stream_file(target / "complete.json")[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--attempt", type=int, choices=range(1, 10), default=1)
    args = parser.parse_args()
    from .memory_inputs import pin

    pin(args.cpu)
    pack(args.root, args.archive, args.attempt)
