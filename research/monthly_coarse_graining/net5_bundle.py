"""Seal only the D8 delta. Restore D7 and D8 into a fresh directory and reproduce every table."""

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter

from . import joint_bundle as old
from . import multisoil_archive as tree
from . import net5_common as study
from . import net5_verify
from .delivery_capture import sha, verify

BATCH = "hybrid-net5-a57d8bd6"
ARCHIVE = "study.zip"
STAGES = {"logs", "fit-01", "forecast-01", "report-01", "canopy-01", "supply-01", "figure-01", "NET5_ROUTES.tsv"}


def inventory(root):
    folder = tree.checked(root / study.OUT)
    files, _ = tree.tree(folder)
    verify({k.split("/")[0] for k in files} == STAGES, "review extra or missing outputs")
    result = {}
    for name, size in files.items():
        verify(size > 0 and not name.endswith((".tmp", "failure.json")), "unfinished stage")
        path = folder / name
        n, token = tree.stream_file(path)
        verify(n == size, "changed file")
        result[path.relative_to(root).as_posix()] = dict(size=size, sha256=token)
    return result


def checked_archive(folder, complete):
    def checked_file(name, digest):
        path = tree.checked(folder / name)
        verify(tree.stream_file(path)[1] == digest, "archive checksum " + name)
        return path

    receipt = tree.read(checked_file("complete.json", complete))
    members = tree.read(checked_file("members.json", receipt["members"]))
    archive = checked_file(ARCHIVE, receipt["digest"])
    verify(
        receipt["archive"] == ARCHIVE
        and len(members) == receipt["files"]
        and sum(v["size"] for v in members.values()) == receipt["payload"]
        and archive.stat().st_size == receipt["bytes"],
        "archive dimensions",
    )
    return archive, members, receipt


def unpack_delta(path, members, view):
    """Add a new D8 subdirectory only. D7 has already been restored by its own reader."""
    verify(members and len(members) == len({k.casefold() for k in members}), "ambiguous name")
    with zipfile.ZipFile(path) as src:
        verify(src.namelist() == sorted(members), "archive member mismatch")
        for name, row in members.items():
            for component in name.split("/"):
                tree.component(component)
            verify(name.startswith(study.OUT.as_posix() + "/") and src.getinfo(name).file_size == row["size"], "scope")
        tree.checked(view / study.OUT).mkdir(parents=True, exist_ok=False)
        for name, row in members.items():
            target = view / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with src.open(name) as stream, target.open("xb") as f:
                while block := stream.read(tree.CHUNK):
                    verify(f.write(block) == len(block), "short restore")
            verify(tree.stream_file(target) == (row["size"], row["sha256"]), name)
    verify(inventory(view) == members, "restored content")


def verify_supply(root):
    folder = root / study.OUT
    snap = tree.read(folder / "supply-01" / "snapshot.json")
    verify(not snap["production"] and snap["dependencies"]["joint"] == study.D7, "wrong deployment mode")
    verify(len(snap["tables"]) == 6, "supply scope")
    for name, token in snap["tables"].items():
        tree.component(name)
        verify(sha((folder / "supply-01" / name).read_bytes()) == token == sha((study.HERE / name).read_bytes()), name)
    routes = (folder / "NET5_ROUTES.tsv").read_bytes()
    verify(routes == (study.HERE / "NET5_ROUTES.tsv").read_bytes(), "routing snapshot")


def recover(archive_root, path, members, report, view):
    d7 = study.register()["archive"]
    folder = archive_root / d7["batch"] / d7["study"]
    src, index, receipt = checked_archive(folder, d7["complete"])
    verify(all(receipt[k] == d7[k] for k in ("digest", "members", "files", "bytes", "payload")), "D7 dependency")
    view = tree.checked(view)
    tree.space(view, d7["payload"] + sum(v["size"] for v in members.values()) + 2**24, 8)
    old.verify_zip(src, index, view)
    unpack_delta(path, members, view)
    verify_supply(view)
    return net5_verify.audit(view, report)


def restore(archive_root, attempt, complete, view):
    folder = archive_root / BATCH / f"study-{attempt:02}"
    path, members, r = checked_archive(folder, complete)
    verify(r["protocol"] == study.PROTOCOL and r["d7"] == study.D7, "protocol")
    recovered = recover(archive_root, path, members, r["verified"]["report"], view)
    verify(recovered == r["verified"], "recovery checks")
    return recovered


def pack(root, archive_root, attempt, report):
    start = perf_counter()
    verify_supply(root)
    verified = net5_verify.audit(root, report)
    members = inventory(root)
    n = sum(v["size"] for v in members.values())
    home = tree.checked(archive_root / BATCH)
    verify(home.parent.name == "ORCHIDEE-MAN-JAX" and not home.is_relative_to(root.resolve()), "archive root")
    target = home / f"study-{attempt:02}"
    tree.space(target, n + 2**24, 60)
    target.mkdir(parents=True, exist_ok=False)
    tree.write(target / "members.json", members)
    path = target / ARCHIVE
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as out:
        for key in sorted(members):
            out.write(root / key, key)
    size, token = tree.stream_file(path)
    with tempfile.TemporaryDirectory(prefix="orchidee-net5-") as scratch:
        restored = recover(archive_root, path, tree.read(target / "members.json"), report, Path(scratch) / "view")
    verify(restored == verified and inventory(root) == members, "source or restored data changed")
    info = dict(
        archive=ARCHIVE,
        digest=token,
        bytes=size,
        files=len(members),
        payload=n,
        verified=restored,
        members=tree.stream_file(target / "members.json")[1],
        protocol=study.PROTOCOL,
        d7=study.D7,
        d7_archive=study.register()["archive"]["complete"],
        source=sha(Path(__file__).read_bytes()),
        wall_s=perf_counter() - start,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    tree.write(target / "complete.json", info)
    verify(tree.read(target / "complete.json") == info, "receipt readback")
    print(target.name, len(members), size, token, tree.stream_file(target / "complete.json")[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--attempt", type=int, choices=range(1, 10), default=1)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("pack")
    build.add_argument("--root", required=True, type=Path)
    build.add_argument("--report-pin", required=True)
    read = actions.add_parser("restore")
    read.add_argument("--output", required=True, type=Path)
    read.add_argument("--pin", required=True)
    args = parser.parse_args()
    from .memory_inputs import pin

    pin(args.cpu)
    if args.action == "pack":
        pack(args.root, args.archive_root, args.attempt, args.report_pin)
    else:
        print(restore(args.archive_root, args.attempt, args.pin, args.output))
