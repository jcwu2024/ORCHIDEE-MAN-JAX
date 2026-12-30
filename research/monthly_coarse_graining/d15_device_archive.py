"""Close only D15 device probes. Recover from NAS and rebuild all reported comparisons."""

import argparse
import re
import shutil
import tarfile
import time
from pathlib import Path, PurePosixPath

from . import canopy_archive
from . import d15_archive as cpu
from . import d15_device_read as reader
from . import d15_plan as plan
from .delivery_capture import verify
from .succession_receive import write_once
from .succession_restore import restore

KEY = "v100"
PREFLIGHT = "de0ff66eb5fdf014c399f7503805eb1cb2ef185ab2d554312d28374c6a046da0"
PATTERNS = (
    "device/**/*",
    "GPU*AUTHORIZATION.md",
    "tools/register_*.py",
    "logs/device-*.log",
    "logs/v100-*.log",
    "logs/profile-*-01.json",
)


def safe(name):
    p = PurePosixPath(name)
    return (
        re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
        and not p.is_absolute()
        and str(p) == name
        and ".." not in p.parts
        and p.parts[0] in ("logs", "tools", "device", "report", "GPU_AUTHORIZATION.md", "GPU_PAID_AUTHORIZATION.md")
    )


def checks(device):
    """Validate both the executed overlays and the byte-for-byte copies of test-node files."""
    meta = device / "slurm"
    for rev, (commit, pin) in reader.DRIVERS.items():
        where = meta / rev
        listing = plan.data.checked(where / "checks.sha256", pin)
        for entry in listing.read_text().splitlines():
            expected, filename = entry.split()
            verify(re.fullmatch(r"[a-zA-Z0-9_.-]+", filename), "unexpected source entry")
            plan.data.checked(where / filename, expected)
        verify((where / "identity.txt").read_text().split() == [cpu.BASE, commit, cpu.TRIAL, cpu.PROOF], "pilot")
        if rev in reader.JOBS:
            verify((where / "submitted-01").read_text().split() == [commit, pin], "different submitted source")
    seen = set()
    for entry in (meta / "results.sha256").read_text().splitlines():
        pin, name = entry.split()
        verify(safe("device/" + name) and name.startswith(("r01-", "r03-", "r05-")), "probe scope")
        plan.data.checked(device / name, pin)
        seen.add(name)
    local = {
        p.relative_to(device).as_posix()
        for p in device.rglob("*")
        if p.is_file() and p.relative_to(device).parts[0].startswith(("r01-", "r03-", "r05-"))
    }
    verify(seen and seen == local, "missing probe result")


def package(home, report, nas):
    verify(home.resolve() == home and report.resolve().parent == home, "new local report only")
    checks(home / "device")
    inputs = {p.relative_to(home).as_posix(): p for pat in PATTERNS for p in home.glob(pat) if p.is_file()}
    inputs.update({"report/" + p.name: p for p in report.iterdir() if p.is_file()})
    verify("report/index.json" in inputs and "GPU_PAID_AUTHORIZATION.md" in inputs, "missing controls")
    target = home / "archive" / KEY
    remote = nas / KEY
    for folder, margin in ((target, 32), (remote, 2)):
        verify(folder == folder.resolve(), "link in archive")
        folder.mkdir(exist_ok=True, parents=True)
        verify(shutil.disk_usage(folder).free > margin * 2**30, "margin")
    files = {}
    artifact, inventory = target / "v100.tar", target / "v100.members.json"
    for name, path in sorted(inputs.items()):
        verify(safe(name) and path.resolve() == path and path.stat().st_size < 32 * 2**20, "member")
        files[name] = dict(sha256=cpu.digest(path), bytes=path.stat().st_size)
    if not artifact.exists():
        tmp = artifact.with_suffix(f".{time.time_ns()}.partial")
        with tarfile.open(tmp, "x:") as out:
            for name in files:
                out.add(inputs[name], arcname=name, recursive=False)
        tmp.rename(artifact)
    write_once(inventory, dict(members=files, sha256=cpu.digest(artifact)))
    data = {p.name: canopy_archive.copy(p, remote / p.name, cpu.digest(p)) for p in (artifact, inventory)}
    manifest = remote / "v100.json"
    write_once(manifest, dict(**cpu.META, jobs=reader.JOBS, preflight=PREFLIGHT, files=data))
    return cpu.digest(manifest)


def recover(nas, target, pin):
    root = nas / KEY
    header = plan.jread(plan.data.checked(root / "v100.json", pin))
    files = header["files"]
    verify(header == dict(**cpu.META, preflight=PREFLIGHT, jobs=reader.JOBS, files=files), "campaign")
    verify(set(files) == {"v100.tar", "v100.members.json"}, "inventory")
    for name, item in files.items():
        verify(plan.data.checked(root / name, item["sha256"]).stat().st_size == item["bytes"], "truncated")
    record = plan.jread(root / "v100.members.json")
    verify(record["sha256"] == files["v100.tar"]["sha256"], "wrong package")
    verify(target.is_absolute() and target == target.resolve() and not target.exists(), "new recovery folder")
    work = target.with_name(f"recovering-{time.time_ns()}")
    work.mkdir(parents=True)
    with tarfile.open(root / "v100.tar", "r:") as pack:
        names = set(record["members"])
        verify(
            sorted(names) == sorted(pack.getnames()) and len(names) == len({n.casefold() for n in names}),
            "extra or duplicate member",
        )
        read = restore(pack, record, "", work, names)
        for name in sorted(names):
            verify(safe(name) and len(read(name)) == record["members"][name]["bytes"], "unsafe or short member")
    checks(work / "device")
    cpu.recover(nas, "preflight", work / "review", PREFLIGHT)
    reader.summarize(work, work / "independent")
    rebuilt = {p.name: cpu.digest(p) for p in (work / "independent").iterdir()}
    verify(rebuilt == {p.name: cpu.digest(p) for p in (work / "report").iterdir()}, "recalculated tables changed")
    result = dict(manifest=pin, tables=rebuilt, size=sum(v["bytes"] for v in files.values()), members=len(names))
    write_once(work / "verified.json", result)
    work.rename(target)
    print("verified", KEY, pin, result["size"], result["members"], "items", len(rebuilt), "tables", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home", type=Path)
    cli.add_argument("nas", type=Path)
    cli.add_argument("target", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", type=Path)
    mode.add_argument("--recover-pin")
    a = cli.parse_args()
    verify(a.home.name == "d15_20261230" and a.nas.resolve() == a.nas.parent.resolve() / plan.TAG, "wrong D15")
    loc = a.nas.resolve()
    digest = a.recover_pin or package(a.home, a.report, loc)
    recover(loc, a.target, digest)
