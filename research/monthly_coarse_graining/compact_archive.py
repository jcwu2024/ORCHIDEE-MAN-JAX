"""Freeze spatially separated site groups and recover trusted C108 year-end packets."""

import argparse
import json
import os
import pickle
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from time import perf_counter

import numpy as np

from .compact_sites import OLD_COMMIT, OLD_SOURCE, SELECTION, file_sha, old_sources
from .delivery_capture import sha, verify
from .fit_horizon import write
from .paired_cost import pin

SEED = 20261219
COUNTS = {"train": 32, "validation": 8, "test": 16}
EXCLUDED = (*SELECTION, "359.0-071.0")
YEAR = 1962
CLOCK = 35040
PRODUCTION = "6a006d79808fc4a14f967239fd4938bc7e5ecbfe"
ROLL = "outputs/reviews/main-physics-20261205/explore-rolling"
PROOF = "outputs/reviews/main-physics-20261207/exceedance-distribution/annual-inputs-proof.json"
PARAMETERS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")


def inventory(root):
    """Read the archive identities and site roster, irrespective of past outcomes."""
    origins = {}

    def add(site, archive, digest, length, receipt, batch, checkpoint=None):
        verify(site not in origins and archive.is_file() and archive.stat().st_size == length, "archive inventory")
        origins[site] = dict(
            batch=batch,
            archive=str(archive.relative_to(root)),
            archive_sha256=digest,
            archive_bytes=length,
            receipt=str(receipt.relative_to(root)),
            receipt_sha256=file_sha(receipt),
            checkpoint=checkpoint,
        )

    proof = json.loads((root / PROOF).read_bytes())
    for src in proof["sources"]:
        if isinstance(src["batch"], str) and src["batch"].startswith("rolling-"):
            folder = (root / src["path"]).parent
            receipt = folder / "receipts/archive-receipt.json"
            r = json.loads(receipt.read_bytes())
            (archive,) = (folder / "transfer").glob("batch-*-evidence.tar.gz")
            for site in src["sites"]:
                add(site, archive, r["sha256"], r["bytes"], receipt, r["batch"])
    for receipt in sorted((root / ROLL / "handoff").glob("batch-*.backed-up.json")):
        r = json.loads(receipt.read_bytes())
        verify(r["status"] == "backup_verified" and r["complete_batch"], "complete archive receipt")
        verify(r["frozen_production"] == PRODUCTION, "C108 production")
        archive = root / ROLL / "batches" / f"batch-{r['batch']:03d}" / f"batch-{r['batch']:03d}-evidence.tar.gz"
        for row in r["stations"]:
            checkpoint = row["checkpoints"][str(YEAR)]
            verify(checkpoint["source_istp"] == CLOCK and row["runtime"]["source_sha256"] == OLD_SOURCE, "history")
            add(row["site"], archive, r["archive_sha256"], r["archive_bytes"], receipt, r["batch"], checkpoint)
    verify(len(origins) == 653, "82 complete rolling archive batches")
    return origins


def original_site(root, site):
    folder = root / "reference/OUT/orc_calibrate_250919_sen/arg2_1.0" / site
    (deck,) = folder.glob("*/*/run.def")
    return deck


def static_screen(root, site):
    """Read the reference static soil class and initial land-cover support."""
    from netCDF4 import Dataset

    deck = original_site(root, site)
    path = deck.with_name("sechiba_start.nc")
    with Dataset(path) as f:
        data = {
            k: np.asarray(f[k][:])
            for k in ("njsc", "veget_max", "frac_nobio", "peatC", "snow", "snowdz", "free_drain_coef")
        }
    failures = []
    if not np.array_equal(data["njsc"].reshape(-1), [2]):
        failures.append("reference njsc not 2")
    if not np.array_equal(data["veget_max"].reshape(-1), np.r_[np.zeros(13), 1.0]):
        failures.append("reference vegetation not full PFT14")
    for name in ("frac_nobio", "peatC", "snow", "snowdz"):
        if np.any(data[name] != 0.0):
            failures.append("reference " + name + " nonzero")
    if np.any(data["free_drain_coef"] != 1.0):
        failures.append("reference free drainage not 1")
    return dict(
        njsc=int(data["njsc"].item()),
        reference=str(path.relative_to(root)),
        original_deck=str(deck.relative_to(root)),
        failures=failures,
    )


def coordinate(site):
    x, y = map(float, site.split("-"))
    return x - 180.0, y - 90.0


def block(site):
    lon, lat = coordinate(site)
    return int(np.floor(lon / 10)), int(np.floor(lat / 10))


def split(sites, seed=SEED, counts=COUNTS):
    """Use distinct 10-degree blocks for every selected site when available."""
    by_block = defaultdict(list)
    for site in sorted(sites):
        by_block[block(site)].append(site)
    rng = np.random.default_rng(seed)
    blocks = sorted(by_block)
    need = sum(counts.values())
    verify(len(blocks) >= need, f"{len(blocks)} blocks available, {need} required")
    indices = rng.permutation(len(blocks))[:need]
    sites = [str(rng.choice(by_block[blocks[i]])) for i in indices]
    groups = {}
    i = 0
    for name, n in counts.items():
        groups[name] = sites[i : i + n]
        i += n
    return groups


def select(root, panel):
    origins = inventory(root)
    screened = []
    eligible = []
    by_site = {}
    for site in sorted(origins):
        if site in EXCLUDED:
            row = dict(site=site, failures=["previously assigned site"])
        else:
            try:
                row = dict(site=site, **static_screen(root, site))
            except Exception as exc:
                row = dict(site=site, failures=[f"{type(exc).__name__}: {exc}"])
        if not row["failures"]:
            eligible.append(site)
            by_site[site] = row
        screened.append(row)
    groups = split(eligible)
    selected = [
        dict(site=s, group=g, block=block(s), coordinate=coordinate(s), static=by_site[s], origin=origins[s])
        for g, sites in groups.items()
        for s in sites
    ]
    record = dict(
        format=1,
        seed=SEED,
        groups=groups,
        sites=selected,
        excluded=EXCLUDED,
        archived_sites=len(origins),
        screened=screened,
        eligible=len(eligible),
        eligible_blocks=len({block(s) for s in eligible}),
        source=file_sha(__file__),
        history=dict(production=PRODUCTION, source_sha256=OLD_SOURCE, year=YEAR, clock=CLOCK),
        method="One randomly chosen site per randomly ordered distinct 10-degree longitude/latitude block; no historical output sorting.",
    )
    panel.mkdir(parents=True, exist_ok=True)
    path = panel / "selection.json"
    verify(not path.exists(), "selection frozen")
    write(path, record)
    print("frozen", file_sha(path), len(eligible), record["eligible_blocks"], groups, flush=True)


def archive_records(root, origin, sites):
    """Validate the enclosing tar and stream only selected sites' small members."""
    a = root / origin["archive"]
    receipt = root / origin["receipt"]
    verify(file_sha(receipt) == origin["receipt_sha256"], "archive receipt changed")
    verify(a.stat().st_size == origin["archive_bytes"] and file_sha(a) == origin["archive_sha256"], "archive changed")
    prefix = f"batch-{origin['batch']:03d}/"
    selected = {site: {} for site in sites}
    common = {}
    with tarfile.open(a, mode="r|gz") as archive:
        for member in archive:
            path = member.name
            if not member.isfile() or not path.startswith(prefix):
                continue
            relative = path[len(prefix) :]
            name = PurePosixPath(relative).name
            if relative in ("archive-manifest.json", "site-staging.json"):
                verify(relative not in common and member.size < 2**22, "archive control member")
                common[relative] = archive.extractfile(member).read()
                continue
            match = set(PurePosixPath(relative).parts) & selected.keys()
            if not match:
                continue
            (site,) = match
            if name in (f"paper_driver_{YEAR}_year_end_state.pkl", f"multiyear_partial_through_{YEAR}.json") or (
                name.startswith("used_run.") and name.endswith(".def")
            ):
                verify(relative not in selected[site] and member.size < 2**24, "selected member")
                selected[site][relative] = archive.extractfile(member).read()
    manifest = json.loads(common["archive-manifest.json"])
    verify(manifest["batch"] == origin["batch"], "archive batch")
    for name, payload in {
        "site-staging.json": common["site-staging.json"],
        **{k: v for rows in selected.values() for k, v in rows.items()},
    }.items():
        r = manifest["members"][name]
        verify(len(payload) == r["bytes"] and sha(payload) == r["sha256"], "member digest " + name)
    return selected, json.loads(common["site-staging.json"]), sha(common["archive-manifest.json"])


def admit(root, row, members, staging, site_out, bundle, selection_sha, ident, physics, force_sha):
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.run_def_materialization import read_run_def_values

    site, origin = row["site"], row["origin"]
    (cursor,) = [
        k for k in members if k.endswith(f"/multiyear_partial_through_{YEAR}.json") and "/compiled_checkpoints/" in k
    ]
    (checkpoint,) = [
        k for k in members if k.endswith(f"/paper_driver_{YEAR}_year_end_state.pkl") and "/compiled_checkpoints/" in k
    ]
    summary = json.loads(members[cursor])
    verify(summary["state_sha256"] == sha(members[checkpoint]), "journal checkpoint digest")
    if origin["checkpoint"] is not None:
        verify(
            origin["checkpoint"]["sha256"] == summary["state_sha256"] and origin["checkpoint"]["member"] == checkpoint,
            "backup checkpoint receipt",
        )
    (deck,) = [k for k in members if PurePosixPath(k).name == PurePosixPath(summary["run_def"]).name]
    data = pickle.loads(members[checkpoint])
    for k in ("run_identity", "start_year", "end_year", "landpoint_id", "year_summaries", "pft_layout", "run_def"):
        verify(json.dumps(data[k], sort_keys=True) == json.dumps(summary[k], sort_keys=True), "checkpoint " + k)
    verify(
        data["landpoint_id"] == site
        and data["start_year"] == 1961
        and data["end_year"] == YEAR
        and data["days_per_year"] == 365
        and data["previous_state_cache"] is None,
        "historical run scope",
    )
    verify(
        data["run_identity"]["runtime"]["source_sha256"] == OLD_SOURCE
        and data["run_identity"]["initial_source"] == "cold-start",
        "historical runtime",
    )
    years = data["year_summaries"]
    verify(
        [a["year"] for a in years] == [1961, 1962]
        and all(
            a["requested_days"] == a["closed_modelout_days"] == 365 and a["ready_for_requested_days"] for a in years
        ),
        "historical handoff",
    )
    verify(
        years[1]["handoff_gap_count_before_year"] == 0 and years[1]["source_clock"]["last_istp"] == CLOCK,
        "historical clock",
    )
    state = data["state"]
    verify(int(state.tstep) == 17519 and int(state.source_clock_runtime.last_applied_istp) == CLOCK, "restart clock")
    verify(not d.driver_year_handoff_state_gaps(state), "current handoff fields")
    d.validate_source_clock_packet_cursor(state, source_istp=CLOCK)
    verify(data["pft_layout"]["fractions"] == [0.0] * 13 + [1.0], "PFT14 layout")
    h = state.fields_by_component["hydrol_previous_step_state"]
    verify(int(np.asarray(h["njsc"]).item()) == 2, "restart njsc outside compact domain")
    (original_receipt,) = [r for r in staging if r["id"] == site and r["member"].endswith("/run.def")]
    original = root / "reference" / original_receipt["member"]
    verify(
        original == root / row["static"]["original_deck"]
        and original.stat().st_size == original_receipt["bytes"]
        and file_sha(original) == original_receipt["sha256"],
        "original deck digest",
    )
    site_out.mkdir(parents=True, exist_ok=False)
    (site_out / "start.pkl").write_bytes(members[checkpoint])
    (site_out / "summary.json").write_bytes(members[cursor])
    (site_out / "used_run.def").write_bytes(members[deck])
    (site_out / "original_run.def").write_bytes(original.read_bytes())
    actual = read_run_def_values(site_out / "used_run.def")
    base = read_run_def_values(site_out / "original_run.def")
    keys = [k + "__00014" for k in (*PARAMETERS, "ARJV")]
    values = np.asarray([float(actual[k]) for k in keys])
    verify(np.isfinite(values).all(), "physiological parameters")
    np.testing.assert_allclose(values[:4], [float(base[k]) for k in keys[:4]], rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(values[-1], float(base[keys[-1]]))
    start = dict(
        site=site,
        year=YEAR + 1,
        parameter_readback=values[:4].tolist(),
        initial_clock=CLOCK,
        checkpoint_sha256=summary["state_sha256"],
        forcing_sha256=force_sha,
    )
    history = dict(
        commit=OLD_COMMIT,
        source_sha256=OLD_SOURCE,
        checkpoint_summary_sha256=sha(members[cursor]),
        archive=origin["archive"],
        archive_sha256=origin["archive_sha256"],
        checkpoint_member=checkpoint,
        journal_member=cursor,
        materialized_deck_member=deck,
        original_deck_path=str(original),
        original_deck_sha256=original_receipt["sha256"],
        scope="1961–1962 historical C108 prehistory only",
    )
    manifest = dict(
        format=1,
        site_code=site,
        start=start,
        package=ident["source_sha256"],
        physics=physics,
        deck=sha(members[deck]),
        config=file_sha(root / "configs/orchidee_man_250919.yaml"),
        mode="control",
        name="control",
        history=history,
        panel_selection=selection_sha,
    )
    bundle.mkdir(parents=True, exist_ok=False)
    (bundle / "start.pkl").write_bytes(members[checkpoint])
    (bundle / "used_run.def").write_bytes(members[deck])
    write(bundle / "manifest.json", manifest)
    return dict(
        bundle=str(bundle),
        manifest_sha256=file_sha(bundle / "manifest.json"),
        history=history,
        parameters=start["parameter_readback"],
        arjv=float(values[-1]),
    )


def bundles(root, panel, proc):
    from jax_orchidee.runners.run_identity import runtime_identity

    ident = runtime_identity()
    verify(ident["backend"] == "cpu" and ident["x64"] and proc.cpu_affinity() == [12], "CPU12 x64")
    verify(os.getenv("PJRT_NPROC") == "1", "single process")
    physics = subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip()
    sources = old_sources(root / "outputs/e8-17080612", Path.cwd())
    force_sha = file_sha(root / f"data/forcing/cruncep_twodeg_{YEAR + 1}.nc")
    selection_path = panel / "selection.json"
    selection_sha = file_sha(selection_path)
    s = json.loads(selection_path.read_bytes())
    verify(s["seed"] == SEED and [len(v) for v in s["groups"].values()] == list(COUNTS.values()), "selection")
    rows = {r["site"]: r for r in s["sites"]}
    ordered = [site for v in s["groups"].values() for site in v]
    verify(len(set(ordered)) == len(set(block(site) for site in ordered)) == sum(COUNTS.values()), "spatial split")
    dest = panel / "bundle-receipts"
    dest.mkdir(exist_ok=True)
    record = dict(
        selection=selection_sha,
        source=file_sha(__file__),
        physics=physics,
        runtime=ident,
        old_sources=sources,
        forcing_sha256=force_sha,
        records=[],
    )
    t = perf_counter()
    cached = {}
    for site in ordered:
        row = rows[site]
        origin = row["origin"]
        info = dict(site=site, group=row["group"], block=row["block"], selection=selection_sha)
        try:
            a = origin["archive"]
            if a not in cached:
                selected = [r["site"] for r in s["sites"] if r["origin"]["archive"] == a]
                cached[a] = archive_records(root, origin, selected)
            members, staging, manifest_sha = cached[a]
            result = admit(
                root,
                row,
                members[site],
                staging,
                panel / "archive" / site,
                panel / "bundles" / site,
                selection_sha,
                ident,
                physics,
                force_sha,
            )
            info.update(status="admitted", archive_manifest_sha256=manifest_sha, **result)
            del members[site]
            if not members:
                del cached[a]
        except Exception as exc:
            info.update(status="excluded", reason=f"{type(exc).__name__}: {exc}")
        verify(proc.memory_info().peak_wset < 1.5 * 2**30, "1.5 GiB cap")
        info["peak_mib"] = proc.memory_info().peak_wset / 2**20
        write(dest / f"{site}.json", info)
        record["records"].append(info)
        record["wall_s"] = perf_counter() - t
        write(panel / "archive-run.json", record)
        print(site, row["group"], info["status"], info.get("reason", ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "bundles"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--cpu", type=int, default=12)
    args = p.parse_args()
    proc = pin(args.cpu)
    if args.action == "select":
        select(args.root, args.panel)
    else:
        bundles(args.root, args.panel, proc)
