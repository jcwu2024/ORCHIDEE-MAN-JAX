"""Pack the D16 B CPU probes once. Verify the independent copy without a JAX backend or station runs."""

import argparse
import json
import shutil
import tarfile
import zipfile
from hashlib import sha256
from pathlib import Path

from .. import forge_pool
from ..delivery_capture import verify
from . import reachability, readback, windows

PINS = {
    "r01": "cd388a5cc8a265450a5cefb3c9a780c62d0b8e3c542f63089312bfbedc85a3d5",
    "r02": "266221c5111006dbd619234077f9b36e791859051aff65336ff7a54a0753f91f",
}
SAMPLE = "621ae07d33dc388c25cdac98477627979c2716045ccba8e04b3525339f92edc3"
MEMBERS = (
    "README.md",
    "deploy/register.py",
    "deploy/sample.zip",
    "deploy/sample.json",
    "review/inventory.json",
    "review/legacy.json",
    "review/reachability.json",
    *(
        path
        for version in PINS
        for path in (f"deploy/{version}.bundle", f"review/{version}.tar", f"review/{version}.json")
    ),
)
digest = forge_pool.digest


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def verify_payload(directory):
    sample = directory / "deploy/sample.zip"
    index = read(sample.with_suffix(".json"))
    verify(digest(sample) == index["sha256"] == SAMPLE and sample.stat().st_size == index["bytes"], "input pilot")
    verify(tuple(map(tuple, index["sample"])) == windows.SAMPLE, "windows")
    with zipfile.ZipFile(sample) as z:
        reader = windows.Reader(z)
        findings = {s: reachability.evidence(reader, s, first) for s, first in windows.SAMPLE}
        verify(reader.pins == index["members"] and sorted(z.namelist()) == sorted(reader.pins), "input files")
        reference = read(directory / "review/reachability.json")
        for site, row in findings.items():
            expected = reference[site].copy()
            verify(
                abs(row.pop("canopy_reconstruction_mm") - expected.pop("canopy_reconstruction_mm")) < 1e-10
                and row == expected,
                "reachability",
            )
    proof = {}
    for key, pin in PINS.items():
        packet = directory / f"review/{key}.tar"
        result = readback.verify_packet(packet, pin, key)
        verify(
            result == read(packet.with_suffix(".json")) and result["receipt"]["pins"] == reader.pins,
            "independent readback",
        )
        verify(digest(directory / f"deploy/{key}.bundle") == result["release"]["bundle_sha256"], "source package")
        with tarfile.open(packet, "r:") as tar:
            checks = tar.extractfile(f"transfer/{readback.TAG}/{key}/checks.sha256").read().decode()
            verify(
                digest(directory / "deploy/register.py") + "  register.py" in checks.splitlines(), "registration entry"
            )
        proof[key] = dict(
            sealed=result["sealed"],
            version=result["release"]["overlay"],
            initial=result["update"]["update"]["initial"],
            updated=result["update"]["update"]["updated"],
        )
    verify(proof["r01"]["initial"] == proof["r02"]["initial"], "different random weights")
    inventory, old = [read(directory / f"review/{name}.json") for name in ("inventory", "legacy")]
    union = inventory["rows"] | old["rows"]
    verify(
        set(union) == set(reader.pool) and len(union) == inventory["sites"] + old["sites"], "fixed training membership"
    )
    pairs = [(station, year) for station, row in union.items() for year in row["first"]]
    verify(len(pairs) == len(windows.YEARS) * len(union) == inventory["windows"] + old["windows"], "inventory only")
    schedules = {}
    for size in (8, 16, 32):
        seed, batches = windows.shuffle(pairs, 0, size)
        verify(sorted(item for batch in batches for item in batch) == sorted(pairs), "tail")
        schedules[size] = dict(
            seed=seed,
            updates=len(batches),
            tail=len(batches[-1]),
            order_sha256=sha256(json.dumps(batches, separators=(",", ":")).encode()).hexdigest(),
        )
    return dict(
        inputs=len(reader.pins),
        sample=SAMPLE,
        proof=proof,
        verified_windows=len(windows.SAMPLE),
        catalog_only=dict(
            stations=len(union),
            windows=len(pairs),
            bytes=inventory["bytes"] + old["bytes"],
            entries=inventory["members"] + old["members"],
            plans=schedules,
        ),
    )


def package(home, nas):
    verify(home.name == "d16_74fef2e4" and home == home.resolve() and home != nas, "wrong input")
    verify(shutil.disk_usage(nas.parent).free > 2 * 2**30, "space")
    files = {}
    for name in MEMBERS:
        path = home / name
        verify(path == path.resolve() and path.is_file() and path.stat().st_size < 32 * 2**20, "unsafe member")
        files[name] = dict(bytes=path.stat().st_size, sha256=digest(path))
    verify_payload(home)
    nas.mkdir(exist_ok=False)
    pack = nas / "evidence.zip"
    with zipfile.ZipFile(pack, "x") as z:
        for name in sorted(files):
            z.writestr(zipfile.ZipInfo(name), (home / name).read_bytes())
    header = nas / "manifest.json"
    write(header, dict(bytes=pack.stat().st_size, sha256=digest(pack), members=files, scope=readback.TAG))
    return digest(header)


def recover(nas, output, pin):
    header = nas / "manifest.json"
    verify(digest(header) == pin, "archive manifest")
    record = read(header)
    pack = nas / "evidence.zip"
    verify(
        record["scope"] == readback.TAG and digest(pack) == record["sha256"] and pack.stat().st_size == record["bytes"],
        "archive",
    )
    verify(
        set(record["members"]) == set(MEMBERS)
        and output.resolve() == output
        and not output.is_relative_to(nas.resolve()),
        "members or path",
    )
    output.mkdir(exist_ok=False, parents=True)
    with zipfile.ZipFile(pack) as z:
        verify(sorted(z.namelist()) == sorted(MEMBERS), "unexpected entry")
        for name in MEMBERS:
            value = record["members"][name]
            verify(z.getinfo(name).file_size == value["bytes"] < 32 * 2**20, "member length")
            path = output / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write(z.read(name))
            verify(digest(path) == value["sha256"], "member digest")
    result = verify_payload(output)
    result.update(manifest=pin, members=len(MEMBERS), archive_bytes=record["bytes"] + header.stat().st_size)
    write(output / "verified.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("nas", type=Path)
    cli.add_argument("output", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--home", type=Path)
    mode.add_argument("--pin")
    args = cli.parse_args()
    verify(
        args.nas.name == readback.TAG
        and args.nas.is_absolute()
        and args.nas.resolve() == args.nas.parent.resolve() / readback.TAG
        and args.output.is_absolute()
        and not args.output.exists(),
        "new recovery directory",
    )
    pin = package(args.home, args.nas) if args.home else args.pin
    print("archive pin", pin, flush=True)
    print(json.dumps(recover(args.nas, args.output, pin), indent=2))
