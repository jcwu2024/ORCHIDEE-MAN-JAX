"""Prepare fixed out-of-texture cases from the verified e8 native restart archive.

Stages are separate processes so original-data weather and context preparation
can release their worksets. No trajectory or historical labels are generated.
"""

import argparse
import json
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter, process_time

from .compact_sites import OLD_COMMIT, OLD_SOURCE, SELECTION, file_sha, free_virtual_kib, inspect_site
from .delivery_capture import prepare, sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FIXED = {"185": ("185.0-097.0", 1), "281": ("281.0-097.0", 3), "299": ("299.0-095.0", 4)}


def _bundle(args, proc, ident, physics):
    from .compact_texture import check_domain
    from .native_carbon_inputs import initial_state, validate_deck

    site, njsc = FIXED[args.site]
    old = args.root / "outputs/e8-17080612"
    selection = old / "selection.json"
    verify(file_sha(selection) == (old / "selection.sha256").read_text().split()[0], "fixed e8 selection fingerprint")
    verify(
        tuple(json.loads(selection.read_bytes())["selected_landpoint_ids"]) == SELECTION,
        "fixed historical station list",
    )
    record = inspect_site(old, site, SELECTION.index(site))
    verify(record["njsc"] == njsc, "site texture readback")
    # Preserve the original exclusion record and independently admit the new
    # texture branch after source config and checkpoint checks.
    raw = Path(record["checkpoint_path"]).read_bytes()
    verify(sha(raw) == record["checkpoint_sha256"], "restart changed")
    packet = pickle.loads(raw)["state"]
    deck = Path(record["deck_path"]).read_bytes()
    verify(sha(deck) == record["deck_sha256"], "deck changed")
    forcing_sha = file_sha(args.root / "data/forcing/cruncep_twodeg_1963.nc")
    start = dict(
        site=site,
        year=1963,
        parameter_readback=record["parameters"],
        initial_clock=35040,
        checkpoint_sha256=record["checkpoint_sha256"],
        forcing_sha256=forcing_sha,
    )
    scratch = args.scratch / "context" / args.site
    scratch.mkdir(parents=True, exist_ok=False)
    _, ctx, checks = prepare(args.root, scratch, start, deck, 1.0)
    check_domain(ctx, packet)
    validate_deck(ctx.run_def_values, start)
    native = initial_state(packet)
    verify(native.clock == start["initial_clock"] and checks["arjv"] == record["arjv"], "initial state/readback")
    dest = args.output / "bundles" / args.site
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "start.pkl").write_bytes(raw)
    (dest / "used_run.def").write_bytes(deck)
    manifest = dict(
        format=1,
        site_code=args.site,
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
            scope="1961–1962 historical C108-era physics; checkpoint initial state only",
        ),
    )
    write(dest / "manifest.json", manifest)
    return dict(
        site=site,
        njsc=njsc,
        historical=record,
        selection_sha256=file_sha(selection),
        checks=checks,
        bundle_sha256=file_sha(dest / "manifest.json"),
    )


def _weather(args, proc, ident, physics):
    from . import compact_driver

    bundle = args.output / "bundles" / args.site
    dest = args.output / "weather" / args.site
    compact_driver.run(
        argparse.Namespace(root=args.root, cache=args.cache, bundle=bundle, output=dest, days=args.days, cpu=args.cpu)
    )
    record = json.loads((dest / "run.json").read_bytes())
    return dict(
        site=FIXED[args.site][0],
        njsc=FIXED[args.site][1],
        days=args.days,
        weather_sha256=file_sha(dest / "run.json"),
        forcing_sha256=record["forcing"],
    )


def _export(args, proc, ident, physics):
    import jax
    import numpy as np

    from . import compact_driver as driver
    from . import compact_package, compact_texture
    from .hybrid_inputs import checked

    bundle = args.output / "bundles" / args.site
    weather = args.output / "weather" / args.site
    manifest, packet, deck, key = driver.bundle_inputs(args.root, bundle, ident, physics)
    days, salt, tide, met = driver.load(weather, key)
    scratch = args.scratch / "export-context" / args.site
    scratch.mkdir(parents=True, exist_ok=False)
    _, ctx, checks = prepare(args.root, scratch, manifest["start"], deck, 1.0)
    site, state, params = compact_texture.initialize(ctx, packet, manifest["start"], salt, tide)
    verify(int(site.heat.njsc[0]) == FIXED[args.site][1], "export texture")
    dest = args.output / "cases" / args.site
    dest.mkdir(exist_ok=False, parents=True)
    fields = compact_package.flatten(dict(site=site, column=state, params=params))
    initial = compact_package.save_npz(dest / "initial.npz", fields)
    folder = dest / "weather"
    folder.mkdir()
    weather_blob = (weather / "run.json").read_bytes()
    (folder / "run.json").write_bytes(weather_blob)
    (folder / "atmosphere.npz").write_bytes(checked(weather / "atmosphere.npz", met["forcing"]))
    sources = compact_package.SOURCES + (
        "compact_texture",
        "compact_texture_cases",
        "compact_fast",
        "compact_heat_scan",
        "compact_water_scan",
    )
    report = dict(
        format=1,
        initial=initial,
        weather=sha(weather_blob),
        bundle=manifest,
        native_manifest=file_sha(bundle / "manifest.json"),
        checks=checks,
        source=scripts(sources),
        runtime=ident,
        **identity(args),
    )
    write(dest / "case.json", report)
    readback, _, _ = compact_package.load(dest, ident, physics, learned=False)
    jax.tree.map(np.testing.assert_array_equal, (site, state, params, days), readback[:4])
    return dict(
        site=FIXED[args.site][0],
        njsc=FIXED[args.site][1],
        case_sha256=file_sha(dest / "case.json"),
        initial_sha256=initial,
        weather_sha256=report["weather"],
        fields=len(fields),
        days=len(days.new_year),
        bundle_sha256=report["native_manifest"],
        forcing_sha256=met["forcing"],
        checks=checks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bundle", "weather", "export"))
    parser.add_argument("--site", required=True, choices=tuple(FIXED))
    for name in ("root", "cache", "scratch", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--days", type=int, nargs="+", default=[365, 365, 365])
    parser.add_argument("--cpu", type=int, default=20)
    args = parser.parse_args()
    verify(args.cpu == 20 and os.environ.get("PJRT_NPROC") == "1", "CPU20 PJRT_NPROC=1")
    verify(free_virtual_kib() > 7 * 1024**2, "FreeVirtualMemory below 7 GiB")
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    stop = threading.Event()

    def enforce_cap():
        while not stop.wait(1.0):
            if proc.memory_info().peak_wset >= 3.4 * 2**30:
                print("texture case worker stopped: 3.4 GiB peak cap", file=sys.stderr, flush=True)
                os._exit(70)

    threading.Thread(target=enforce_cap, daemon=True).start()
    physics = subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip()
    stages = {"bundle": _bundle, "weather": _weather, "export": _export}
    result = stages[args.phase](args, proc, ident, physics)
    result.update(
        runtime=ident,
        physics=physics,
        phase=args.phase,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        command=sys.argv,
    )
    verify(result["peak_mib"] < 3.4 * 1024, "worker memory cap")
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / f"{args.site}-{args.phase}.json", result)
    stop.set()
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
