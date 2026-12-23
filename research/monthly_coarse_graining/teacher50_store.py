"""D2. Fixed-scope jobs, immutable receipts and shared file identity checks."""

import argparse
import json
import os
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import archive_panel, compact_run, daily_fit
from . import bridge_cold_native as native
from . import bridge_origin_teacher as origin
from . import compact_package as pkg
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PROTOCOL = "2082ece6f78e413cef9f237ad7caec42424bccbefc00d74f3a20893efcc20d66"
PACKAGE = "b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361"
SITES = ("021.0-111.0", "281.0-103.0")
ARMS = daily_fit.FIT_ARMS
YEARS = tuple(range(1961, 2011))
ENDS = YEARS[4::5]
DAYS = 5 * 365
SOURCES = (*origin.SOURCES, "archive_panel", "compact_audit", "teacher50_store")


def scope(site, arm=None):
    verify(site in SITES, "outside two admitted training sites")
    verify(arm is None or arm in ARMS, "not a training arm")


def contract():
    origin.verified(Path(__file__).with_name("TEACHER50_PROTOCOL.md"), PROTOCOL)
    verify(ARMS == ("base", "vc90", "vc110", "slow_minus", "slow_plus"), "arm order")
    return dict(protocol=PROTOCOL, physics=native.PHYSICS, package=PACKAGE)


def new_parser(doc):
    parser = argparse.ArgumentParser(description=doc)
    for arg in ("root", "cache", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--site", choices=SITES, required=True)
    return parser


def seal(folder, record):
    path = folder / "run.json"
    marker = folder / "complete.json"
    verify(not path.exists() and not marker.exists() and not (folder / "failure.json").exists(), "immutable receipt")
    write(path, record)
    digest = sha(path.read_bytes())
    write(marker, dict(report=digest))
    return digest


def sealed(folder, digest=None):
    verify(not (folder / "failure.json").exists(), "failed stage")
    marker = json.loads((folder / "complete.json").read_bytes())
    expected = marker["report"] if digest is None else digest
    verify(marker == dict(report=expected), "receipt was replaced")
    return json.loads(origin.verified(folder / "run.json", expected)), expected


def receipt(folder, stage, site, sources, digest=None):
    record, actual = sealed(folder, digest)
    verify(record["stage"] == stage and record["site"] == site, "stage or site")
    verify(record["contract"] == contract() and record["source"] == scripts(sources), "stage code")
    verify(record["physics"] == native.PHYSICS and record["runtime"]["source_sha256"] == PACKAGE, "physical module")
    verify(record["precision"] == "float64" and record["backend"] == "cpu", "runtime")
    return record, actual


def equal(fields, expected):
    verify(fields.keys() == expected.keys() and fields, "numeric fields")
    for k, a in fields.items():
        np.testing.assert_array_equal(a, expected[k], strict=True, err_msg=k)


def saved(path, arrays):
    verify(all(a.dtype.kind in "biuf" and np.isfinite(a).all() for a in arrays.values()), "numeric archive only")
    digest = pkg.save_npz(path, arrays)
    equal(pkg.read_npz(path, digest), arrays)
    return digest


def elapsed(start):
    t, c = start
    return dict(wall_s=perf_counter() - t, cpu_s=process_time() - c)


def job(args, stage, sources, work):
    start = (perf_counter(), process_time())
    if args.site is not None:
        scope(args.site)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(site=args.site, stage=stage)
    proc = None
    try:
        proc, ident = runtime(args)
        report.update(
            identity(args),
            runtime=ident,
            contract=contract(),
            source=scripts(sources),
            env={key: os.getenv(key) for key in compact_run.ENV},
        )
        verify(report["physics"] == native.PHYSICS and ident["source_sha256"] == PACKAGE, "changed physics")
        verify(Path(report["module"]).resolve().parents[1] == Path(__file__).resolve().parents[2], "module location")
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(args.output / "inputs.json", report)
        work(args, report)
        verify(report["source"] == scripts(sources) and report["contract"] == contract(), "code changed during job")
        report.update(**elapsed(start), peak_mib=proc.memory_info().peak_wset / 2**20)
        digest = seal(args.output, report)
        print(stage, args.site, digest, report["cpu_s"], report["wall_s"], "completed", flush=True)
        return digest
    except BaseException:
        report.update(**elapsed(start), error=traceback.format_exc())
        if proc is not None:
            report.update(peak_mib=proc.memory_info().peak_wset / 2**20)
        write(args.output / "failure.json", report)
        raise


def files(args, report):
    # Only the file bytes are hashed globally. Site arrays are extracted later
    # for the two declared training locations by the original land-point reader.
    report["config"] = archive_panel.stable_file(args.root / "configs/orchidee_man_250919.yaml")
    records = report["years"] = {}
    for year in YEARS:
        records[str(year)] = archive_panel.stable_file(args.root / f"data/forcing/cruncep_twodeg_{year}.nc")
        if year % 10 == 0:
            print("source through", year, flush=True)


def checked_files(root, folder):
    record, digest = receipt(folder, "files", None, SOURCES)
    archive_panel.stable_file(root / "configs/orchidee_man_250919.yaml", record["config"])
    verify(list(record["years"]) == list(map(str, YEARS)), "weather year set")
    for year in YEARS:
        archive_panel.stable_file(root / f"data/forcing/cruncep_twodeg_{year}.nc", record["years"][str(year)])
    return record["years"], digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.set_defaults(site=None)
    job(parser.parse_args(), "files", SOURCES, files)
