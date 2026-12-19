"""Prepare fixed 1963–1965 spatial cases from trusted C108-era restarts.

No old trajectories are used as labels and no model trajectory is run here.
Admission is by source identity, checkpoint integrity and the compact model's
declared physical domain; the fixed station list is never ranked by outcome.
"""

import argparse
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .delivery_capture import sha, verify
from .fit_horizon import write

SELECTION = (
    "085.0-105.0",
    "109.0-103.0",
    "185.0-097.0",
    "229.0-079.0",
    "281.0-097.0",
    "299.0-095.0",
    "313.0-057.0",
    "331.0-097.0",
)
OLD_COMMIT = "6a006d79"
OLD_SOURCE = "9e189d2353ddbeeaec75a3948bb6a67483ed4d2ad35e13a4213ea86ae9a09949"


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def old_sources(old, worktree):
    """Verify the historical recorded package against the recorded Git commit."""
    lines = (old / "code.sha256").read_text(encoding="utf8").splitlines()
    expected = {}
    for line in lines:
        digest, name = line.split(None, 1)
        name = name.strip()
        if name.startswith("jax_orchidee/") or name in (
            "configs/orchidee_man_250919.yaml",
            "configs/pft_catalogs/orchidee_man_paper_250919.json",
        ):
            verify(name not in expected, "duplicate historical source")
            expected[name] = digest
    blob = subprocess.check_output(
        ["git", "archive", "--format=tar", OLD_COMMIT, "jax_orchidee", "configs"], cwd=worktree
    )
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as archive:
        members = {item.name: item for item in archive if item.isfile() and item.name in expected}
        verify(set(members) == set(expected), "historical source file set")
        for name, item in members.items():
            verify(sha(archive.extractfile(item).read()) == expected[name], "historical source " + name)
    changed = [
        name
        for name, digest in expected.items()
        if not (worktree / name).is_file() or file_sha(worktree / name) != digest
    ]
    verify((old / "package-source-digest.txt").read_text().strip() == OLD_SOURCE, "historical package digest")
    return dict(
        commit=subprocess.check_output(["git", "rev-parse", OLD_COMMIT], cwd=worktree, text=True).strip(),
        source_sha256=OLD_SOURCE,
        source_manifest_sha256=file_sha(old / "code.sha256"),
        verified_files=len(expected),
        changed_from_current=changed,
        old_physics_tree=subprocess.check_output(
            ["git", "rev-parse", f"{OLD_COMMIT}:jax_orchidee"], cwd=worktree, text=True
        ).strip(),
        current_physics_tree=subprocess.check_output(
            ["git", "rev-parse", "HEAD:jax_orchidee"], cwd=worktree, text=True
        ).strip(),
    )


def inspect_site(old, site, shard):
    """Verify the stored committed checkpoint pair and early source-domain gates."""
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.run_def_materialization import read_run_def_values

    folder = old / "results" / site / "compiled_checkpoints"
    state_path = folder / "paper_driver_1962_year_end_state.pkl"
    summary_path = folder / "multiyear_partial_through_1962.json"
    data = state_path.read_bytes()
    summary = json.loads(summary_path.read_bytes())
    verify(sha(data) == summary["state_sha256"], "checkpoint-summary SHA256")
    # This pickle is a locally controlled checkpoint with a matching historical
    # manifest, not an untrusted data exchange format.
    payload = pickle.loads(data)
    for key in ("run_identity", "start_year", "end_year", "landpoint_id", "year_summaries", "pft_layout"):
        verify(
            json.dumps(payload[key], sort_keys=True) == json.dumps(summary[key], sort_keys=True), "checkpoint " + key
        )
    verify(
        payload["landpoint_id"] == site
        and payload["start_year"] == 1961
        and payload["end_year"] == 1962
        and payload["days_per_year"] == 365
        and payload["previous_state_cache"] is None,
        "checkpoint provenance",
    )
    verify(
        payload["run_identity"]["runtime"]["source_sha256"] == OLD_SOURCE
        and payload["run_identity"]["initial_source"] == "cold-start",
        "historical run identity",
    )
    years = payload["year_summaries"]
    verify(
        [r["year"] for r in years] == [1961, 1962]
        and all(
            r["requested_days"] == 365 and r["closed_modelout_days"] == 365 and r["ready_for_requested_days"]
            for r in years
        ),
        "historical handoff",
    )
    verify(
        years[1]["handoff_gap_count_before_year"] == 0 and years[1]["source_clock"]["last_istp"] == 35040,
        "historical cursor",
    )
    state = payload["state"]
    verify(int(state.tstep) == 17519 and int(state.source_clock_runtime.last_applied_istp) == 35040, "restart cursor")
    verify(not d.driver_year_handoff_state_gaps(state), "restart handoff fields")
    layout = payload["pft_layout"]
    verify(layout["fractions"] == [0.0] * 13 + [1.0] and layout["fortran_pft_ids"] == list(range(1, 15)), "PFT")
    options = list((old / "cache" / f"shard-{shard}" / "paper_250919_materialized_run_defs").rglob("used_run.*.def"))
    decks = [p for p in options if site in p.parts and p.name == Path(payload["run_def"]).name]
    verify(len(decks) == 1 and payload["run_def"] == summary["run_def"], "materialized deck identity")
    relative = decks[0].relative_to(old / "cache" / f"shard-{shard}")
    saved_deck = old / "receipt/prepare" / relative
    verify(file_sha(decks[0]) == file_sha(saved_deck), "materialized deck receipt")
    deck = read_run_def_values(decks[0])
    keys = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
    params = [float(deck[k + "__00014"]) for k in keys]
    verify(np.isfinite(params).all(), "PFT parameters")
    records = json.loads((old / "site-staging.json").read_bytes())
    source = [r for r in records if r["id"] == site and r["member"].endswith("/run.def")]
    verify(len(source) == 1, "original site run.def receipt")
    reference = old.parents[1] / "reference" / source[0]["member"]
    verify(
        reference.stat().st_size == source[0]["bytes"] and file_sha(reference) == source[0]["sha256"],
        "original site run.def fingerprint",
    )
    original = read_run_def_values(reference)
    np.testing.assert_allclose([float(original[k + "__00014"]) for k in keys], params, rtol=0, atol=1e-13)
    verify(float(original["ARJV__00014"]) == float(deck["ARJV__00014"]), "site ARJV")
    h = state.fields_by_component["hydrol_previous_step_state"]
    njsc = int(np.asarray(h["njsc"]).item())
    record = dict(
        site=site,
        shard=shard,
        checkpoint_sha256=sha(data),
        checkpoint_summary_sha256=file_sha(summary_path),
        deck_sha256=file_sha(decks[0]),
        deck_path=str(decks[0]),
        materialized_deck_receipt_sha256=file_sha(saved_deck),
        original_site_deck_sha256=source[0]["sha256"],
        original_site_deck_path=str(reference),
        checkpoint_path=str(state_path),
        parameters=params,
        arjv=float(deck["ARJV__00014"]),
        initial_clock=35040,
        njsc=njsc,
        historical_years=[1961, 1962],
        history_source_sha256=OLD_SOURCE,
        status="candidate" if njsc == 2 else "excluded",
        reason=None if njsc == 2 else f"unsupported USDA texture njsc={njsc}; compact mineral column requires 2",
    )
    return record


def admission(args):
    """Inventory every predetermined candidate before preparing meteorology."""
    from .memory_inputs import runtime

    started = perf_counter()
    proc, ident = runtime(args)
    old = args.root / "outputs/e8-17080612"
    selection = old / "selection.json"
    verify(file_sha(selection) == (old / "selection.sha256").read_text().split()[0], "selection fingerprint")
    verify(tuple(json.loads(selection.read_bytes())["selected_landpoint_ids"]) == SELECTION, "fixed selection")
    sources = old_sources(old, Path.cwd())
    records = []
    for shard, site in enumerate(SELECTION):
        if site.startswith("109."):
            continue
        try:
            records.append(inspect_site(old, site, shard))
        except Exception as exc:
            records.append(dict(site=site, shard=shard, status="excluded", reason=f"{type(exc).__name__}: {exc}"))
        print(json.dumps(records[-1], allow_nan=False), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    data = dict(
        selection_sha256=file_sha(selection),
        selection=list(SELECTION),
        developed_site="109.0-103.0",
        fixed_start_year=1963,
        fixed_lengths=[365, 365, 365],
        old_sources=sources,
        runtime=ident,
        command=sys.argv,
        records=records,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - started,
        note="Early provenance and texture screening; candidates require deck/context, forcing and restart admission.",
    )
    verify(data["peak_mib"] < 3584, "admission memory cap")
    write(args.output / "admission.json", data)


def free_virtual_kib():
    return int(
        subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"],
            text=True,
        ).strip()
    )


def create_bundle(args, record, ident, physics, forcing_sha):
    """Create an ordinary hybrid_inputs control bundle from a verified packet."""
    from .compact_prepare import check_domain
    from .delivery_capture import prepare
    from .native_carbon_inputs import initial_state, validate_deck

    raw = Path(record["checkpoint_path"]).read_bytes()
    verify(sha(raw) == record["checkpoint_sha256"], "restart changed")
    payload = pickle.loads(raw)
    deck = Path(record["deck_path"]).read_bytes()
    verify(sha(deck) == record["deck_sha256"], "deck changed")
    start = dict(
        site=record["site"],
        year=1963,
        parameter_readback=record["parameters"],
        initial_clock=35040,
        checkpoint_sha256=record["checkpoint_sha256"],
        forcing_sha256=forcing_sha,
    )
    tmp = args.scratch / "context" / record["site"]
    tmp.mkdir(parents=True, exist_ok=False)
    _, ctx, checks = prepare(args.root, tmp, start, deck, 1.0)
    check_domain(ctx, payload["state"])
    validate_deck(ctx.run_def_values, start)
    native = initial_state(payload["state"])
    verify(native.clock == start["initial_clock"] and checks["arjv"] == record["arjv"], "initial state/readback")
    dest = args.output / "bundles" / record["site"][:3]
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "start.pkl").write_bytes(raw)
    (dest / "used_run.def").write_bytes(deck)
    manifest = dict(
        format=1,
        site_code=record["site"][:3],
        start=start,
        package=ident["source_sha256"],
        physics=physics,
        deck=record["deck_sha256"],
        config=file_sha(args.root / "configs/orchidee_man_250919.yaml"),
        mode="control",
        name="control",
        history=dict(
            source_sha256=OLD_SOURCE,
            checkpoint_summary_sha256=record["checkpoint_summary_sha256"],
            commit=OLD_COMMIT,
            scope="1961–1962 historical C108-era physics; no teacher trajectory labels",
        ),
    )
    write(dest / "manifest.json", manifest)
    return dest, checks


def worker(args):
    """Prepare one site, including weather validation and round-trip export."""
    from . import compact_driver, compact_package
    from .memory_inputs import runtime

    verify(free_virtual_kib() > 9 * 1024**2, "FreeVirtualMemory below 9 GiB")
    proc, ident = runtime(args)

    def enforce_memory():
        while not stop.wait(1.0):
            if proc.memory_info().peak_wset >= 3584 * 2**20:
                print("worker stopped: 3.5 GiB peak working-set limit", file=sys.stderr, flush=True)
                os._exit(70)

    stop = threading.Event()
    threading.Thread(target=enforce_memory, daemon=True).start()
    selection = json.loads((args.output / "admission.json").read_bytes())
    (record,) = [r for r in selection["records"] if r["site"][:3] == args.site]
    verify(record["status"] == "candidate", "site failed early admission")
    checked_record = inspect_site(args.root / "outputs/e8-17080612", record["site"], record["shard"])
    for key in ("status", "checkpoint_sha256", "checkpoint_summary_sha256", "deck_sha256", "parameters", "arjv"):
        verify(record[key] == checked_record[key], "changed admission " + key)
    record = checked_record
    physics = subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip()
    forcing_sha = file_sha(args.root / "data/forcing/cruncep_twodeg_1963.nc")
    start, cpu = perf_counter(), process_time()
    bundle, checks = create_bundle(args, record, ident, physics, forcing_sha)
    verify(proc.memory_info().peak_wset < 3584 * 2**20, "memory cap after restart admission")
    weather = args.output / "weather" / args.site
    meteor_args = argparse.Namespace(
        root=args.root, cache=args.cache, bundle=bundle, output=weather, days=[365, 365, 365], cpu=4
    )
    compact_driver.run(meteor_args)
    verify(proc.memory_info().peak_wset < 3584 * 2**20, "memory cap after weather")
    case = args.output / "cases" / args.site
    export_args = argparse.Namespace(
        root=args.root, cache=args.cache, bundle=bundle, weather=weather, output=case, cpu=4
    )
    compact_package.export(export_args)
    verify(proc.memory_info().peak_wset < 3584 * 2**20, "memory cap after export")
    result = dict(
        site=record["site"],
        status="admitted",
        case_sha256=file_sha(case / "case.json"),
        bundle_sha256=file_sha(bundle / "manifest.json"),
        forcing_sha256=forcing_sha,
        checks=checks,
        historical=record,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / f"site-{args.site}.json", result)
    stop.set()
    print(json.dumps(result, allow_nan=False), flush=True)


def finalize(args):
    """Verify saved cases and publish a read-only inventory without running a model."""
    from .memory_inputs import runtime

    proc, ident = runtime(args)
    started = perf_counter()
    admission_path = args.output / "admission-verified.json"
    admission = json.loads(admission_path.read_bytes())
    verify(admission["selection"] == list(SELECTION), "selection")
    met_hashes = {
        str(year): file_sha(args.root / f"data/forcing/cruncep_twodeg_{year}.nc") for year in (1963, 1964, 1965)
    }
    outcomes = []
    for row in admission["records"]:
        if row["status"] == "excluded":
            outcomes.append(dict(site=row["site"], status="excluded", reason=row["reason"], njsc=row.get("njsc")))
            continue
        site = row["site"][:3]
        path = args.output / f"site-{site}.json"
        verify(path.exists(), f"unfinished candidate {site}")
        receipt = json.loads(path.read_bytes())
        case = args.output / "cases" / site
        bundle = args.output / "bundles" / site
        verify(
            receipt["status"] == "admitted"
            and receipt["site"] == row["site"]
            and receipt["case_sha256"] == file_sha(case / "case.json")
            and receipt["bundle_sha256"] == file_sha(bundle / "manifest.json"),
            f"site receipt {site}",
        )
        manifest = json.loads((case / "case.json").read_bytes())
        native = json.loads((bundle / "manifest.json").read_bytes())
        verify(
            manifest["bundle"] == native
            and native["mode"] == native["name"] == "control"
            and manifest["native_manifest"] == receipt["bundle_sha256"],
            f"control bundle {site}",
        )
        verify(
            file_sha(bundle / "start.pkl") == row["checkpoint_sha256"]
            and file_sha(bundle / "used_run.def") == row["deck_sha256"]
            and file_sha(case / "initial.npz") == manifest["initial"]
            and file_sha(case / "weather/run.json") == manifest["weather"],
            f"case hashes {site}",
        )
        start = native["start"]
        verify(
            start["site"] == row["site"]
            and start["year"] == 1963
            and start["initial_clock"] == 35040
            and start["parameter_readback"] == row["parameters"]
            and native["deck"] == row["deck_sha256"]
            and native["history"]["source_sha256"] == OLD_SOURCE,
            f"case lineage {site}",
        )
        with np.load(case / "initial.npz", allow_pickle=False) as initial:
            np.testing.assert_array_equal(initial["params"], row["parameters"])
            verify(int(initial["column.clock"]) == 35040, f"case clock {site}")
        weather = json.loads((case / "weather/run.json").read_bytes())
        verify(
            weather["counts"] == [365, 365, 365]
            and len(weather["years"]) == 3
            and file_sha(case / "weather/atmosphere.npz") == weather["forcing"],
            f"weather {site}",
        )
        for i, yr in enumerate(weather["years"]):
            year = 1963 + i
            verify(
                yr["year"] == year
                and yr["days"] == 365
                and yr["first"] == 35041 + i * 17520
                and yr["last"] == 35040 + (i + 1) * 17520
                and yr["forcing_sha256"] == met_hashes[str(year)],
                f"weather clock or source {site} {year}",
            )
        verify(receipt["peak_mib"] < 3584, f"worker peak {site}")
        outcomes.append(
            dict(
                site=row["site"],
                status="admitted",
                njsc=row["njsc"],
                parameters=row["parameters"],
                arjv=row["arjv"],
                case_sha256=receipt["case_sha256"],
                bundle_sha256=receipt["bundle_sha256"],
                receipt_sha256=file_sha(path),
                old_restart_sha256=row["checkpoint_sha256"],
                original_deck_sha256=row["original_site_deck_sha256"],
                initial_sha256=manifest["initial"],
                weather_sha256=manifest["weather"],
                atmosphere_sha256=weather["forcing"],
                peak_mib=receipt["peak_mib"],
                wall_s=receipt["wall_s"],
                cpu_s=receipt["cpu_s"],
            )
        )
    report = dict(
        selection_sha256=admission["selection_sha256"],
        admission_sha256=file_sha(admission_path),
        old_sources=admission["old_sources"],
        current_runtime=ident,
        code_sha256=file_sha(__file__),
        forcing_sha256=met_hashes,
        sites=outcomes,
        admitted=sum(x["status"] == "admitted" for x in outcomes),
        excluded=sum(x["status"] == "excluded" for x in outcomes),
        limitation="Historical large forcing inputs had byte counts but no recorded full SHA256; these hashes identify current files, not an independent historical byte comparison.",
        history="Fixed 1961–1962 prehistory uses old 6a006d79 physical source; no historic trajectory is a label.",
        weights="Control-only bundles; no network weights embedded.",
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - started,
        command=sys.argv,
    )
    verify(report["peak_mib"] < 3584, "inventory memory cap")
    dest = args.output / "manifest.json"
    verify(not dest.exists(), "inventory already exists")
    write(dest, report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("admission", "worker", "finalize"))
    for name in ("root", "cache", "scratch", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--site", choices=[s[:3] for s in SELECTION if not s.startswith("109.")])
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()
    verify(args.cpu == 4 and os.environ.get("PJRT_NPROC") == "1", "CPU4 PJRT_NPROC=1")
    if args.phase == "admission":
        admission(args)
    elif args.phase == "worker":
        verify(args.site is not None, "worker site")
        worker(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
