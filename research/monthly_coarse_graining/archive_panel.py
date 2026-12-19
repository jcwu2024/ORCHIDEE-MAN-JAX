"""Read-only admission and materialization of the frozen C108 spatial panel.

The supervisor runs one station worker at a time. A station receipt is published
only after the case has passed the ordinary compact loader. The first admitted
station is independently compared to both original public preparation entry points.
"""

import argparse
import os
import re
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time, sleep
from types import SimpleNamespace

import numpy as np

from . import compact_driver as driver
from . import compact_package as package
from .compact_audit import array_sha, read_json
from .compact_audit import sha as file_sha
from .compact_sites import free_virtual_kib
from .delivery_capture import prepare, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_run import check_year, schedule
from .memory_inputs import runtime

GROUPS = {"train": 32, "validation": 8, "test": 16}
YEAR = 1963
COUNTS = [365] * 6
CLOCK = 35040
YEARS = tuple(range(YEAR, YEAR + len(COUNTS)))
VM_MIN_KIB = 8 * 1024**2
PEAK_LIMIT = 3584
FIRST_FIELDS = (*driver.Atmosphere._fields, "precip_snow", "salinity", "tide_height")
WEATHER_SOURCE = ("compact_driver", "decoder_weather", "hybrid_inputs", "hybrid_run", "delivery_capture")


def selection(path):
    r = read_json(path)
    verify(r["seed"] == 20261219 and set(r["groups"]) == set(GROUPS), "frozen selection seed/groups")
    order = []
    for group, size in GROUPS.items():
        sites = r["groups"][group]
        verify(len(sites) == size, f"frozen {group} count")
        for site in sites:
            verify(re.fullmatch(r"\d{3}\.0-\d{3}\.0", site) is not None, "full site identifier")
            order.append((site, group))
    verify(len({site for site, _ in order}) == len(order), "overlapping spatial groups")
    verify([(s["site"], s["group"]) for s in r["sites"]] == order, "selection record ordering")
    return order, file_sha(path)


def signature(path):
    s = path.stat()
    return dict(
        path=str(path.resolve()),
        size=s.st_size,
        mtime_ns=s.st_mtime_ns,
        ctime_ns=s.st_ctime_ns,
        device=s.st_dev,
        inode=s.st_ino,
    )


def stable_file(path, receipt=None):
    before = signature(path)
    if receipt is None:
        digest = file_sha(path)
        verify(signature(path) == before, f"file modified during hashing: {path}")
        return dict(**before, sha256=digest)
    verify({k: receipt[k] for k in before} == before, f"forcing file signature changed: {path}")
    verify(isinstance(receipt["sha256"], str) and re.fullmatch("[a-f0-9]{64}", receipt["sha256"]), "file hash")
    return receipt


def forcing_receipts(root, folder):
    path = folder / "forcing.json"
    if not path.exists():
        entries = {str(year): stable_file(root / f"data/forcing/cruncep_twodeg_{year}.nc") for year in YEARS}
        write(
            path,
            dict(
                years=entries,
                config=stable_file(root / "configs/orchidee_man_250919.yaml"),
                source=scripts(("archive_panel", "compact_driver", "hybrid_run")),
            ),
        )
    r = read_json(path)
    verify(set(r["years"]) == {str(y) for y in YEARS}, "forcing cache years")
    for year in YEARS:
        stable_file(root / f"data/forcing/cruncep_twodeg_{year}.nc", r["years"][str(year)])
    stable_file(root / "configs/orchidee_man_250919.yaml", r["config"])
    return r


def source_year_cached(root, ctx, year, clock, receipt):
    """The annual native source admission with a previously streamed file SHA.

    The archived stat signature is checked before and after this year's
    collection. The effective forcing origin and all first-day hashes are
    still reconstructed separately for every individual site.
    """
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.domain import forcing_file_for_year, read_annual_co2

    cfg = d.load_case_config(ctx.config_path)
    path = forcing_file_for_year(cfg, year)
    verify(path.resolve() == (root / f"data/forcing/cruncep_twodeg_{year}.nc").resolve(), "forcing path")
    stable_file(path, receipt)
    verify(d._source_clock_setup(ctx).forcing_year == year, "forcing year")
    first = d._paper_compiled_forcing_day(ctx, year=year, start_tstep=0, steps_per_stomate=48)
    ppm = float(read_annual_co2(ctx.config_path, year))
    np.testing.assert_array_equal(np.ravel(first.source_clock.istp), clock + 1 + np.arange(48))
    np.testing.assert_array_equal(np.ravel(first.source_clock.local_tstep), np.arange(48))
    check_year(first, year, ppm)
    fields = {k: array_sha(getattr(first, k)) for k in FIRST_FIELDS}
    return first, dict(forcing_path=str(path), forcing_sha256=receipt["sha256"], co2=ppm, first_forcing=fields)


def collect(root, ctx, packet, start, receipts):
    """Collect exactly the driver's daily fields, avoiding repeated raw file hashing."""
    import jax

    from jax_orchidee.driver import orchestration as d

    schedule(COUNTS, 0)
    previous = packet.source_clock_runtime
    clock = start["initial_clock"]
    years, parts, aux = [], [], {}
    for i, (year, nd) in enumerate(zip(YEARS, COUNTS, strict=True)):
        ctx = driver.rebind(ctx, previous, year)
        origin = d._source_clock_setup(ctx).runtime
        first, fs = source_year_cached(root, ctx, year, clock, receipts[str(year)])
        if i == 0:
            verify(fs["forcing_sha256"] == start["forcing_sha256"], "unexpected first forcing")
        verify(not ctx.diffuco_pft14_static_kwargs["ldq_cdrag_from_gcm"], "GCM drag")
        days = []
        for j in range(nd):
            f = (
                first
                if j == 0
                else d._paper_compiled_forcing_day(ctx, year=year, start_tstep=j * 48, steps_per_stomate=48)
            )
            verify(f.watchout is None, "watchout")
            for k in ("salinity", "tide_height"):
                v = np.asarray(getattr(f, k))
                a = aux.setdefault(k, v[0].copy())
                verify(np.all(v == a), "varying " + k)
            days.append(f._replace(tide_height=None, salinity=None))
        forcing = jax.tree.map(lambda *x: np.stack(x), *days)
        state = SimpleNamespace(tstep=-1, source_clock_runtime=origin)
        d._validate_compiled_source_clock_series(ctx, state, forcing, whole_days=True)
        check_year(forcing, year, fs["co2"])
        values = {
            k: np.asarray(getattr(forcing, k)).reshape(nd, 48) for k in (*driver.Atmosphere._fields, "precip_snow")
        }
        values.update(istp=np.asarray(forcing.source_clock.istp), new_year=np.arange(nd) == 0)
        parts.append(values)
        end = int(values["istp"][-1, -1])
        years.append(dict(year=year, days=nd, first=clock + 1, last=end, **fs))
        previous = replace(origin, last_applied_istp=np.int64(end))
        clock = end
        stable_file(Path(fs["forcing_path"]), receipts[str(year)])
        print("forcing", start["site"], year, nd, fs["co2"], clock, process_time(), flush=True)
    return {**aux, **{k: np.concatenate([q[k] for q in parts]) for k in parts[0]}}, years


def verify_first_fields(data, years):
    offset = 0
    for year in years:
        verify(set(year["first_forcing"]) == set(FIRST_FIELDS), "first forcing fields")
        for key in FIRST_FIELDS:
            value = data[key]
            first = np.repeat(value[None], 48, axis=0) if key in ("salinity", "tide_height") else value[offset]
            verify(array_sha(first) == year["first_forcing"][key], f"first forcing {year['year']} {key}")
        offset += year["days"]


def confirm_bundle(m, site, selected_sha, cached_receipts):
    verify(m["site_code"] == site and m["start"]["site"] == site, "full-site bundle identifier")
    verify(m["panel_selection"] == selected_sha, "frozen bundle selection identity")
    verify(m["format"] == 1 and m["mode"] == m["name"] == "control" and "weights" not in m, "bundle mode")
    start = m["start"]
    verify(start["year"] == YEAR and start["initial_clock"] == CLOCK, "checkpoint date")
    verify(start["forcing_sha256"] == cached_receipts["years"][str(YEAR)]["sha256"], "bundle start forcing")
    verify(m["config"] == cached_receipts["config"]["sha256"], "bundle config")
    verify(isinstance(m["history"], dict) and m["history"], "historical bundle provenance")


def peak_guard(proc):
    def watch():
        while not stop.wait(1.0):
            if proc.memory_info().peak_wset >= PEAK_LIMIT * 2**20:
                print("worker stopped: 3.5 GiB peak working-set cap", flush=True, file=sys.stderr)
                os._exit(70)

    stop = threading.Event()
    threading.Thread(target=watch, daemon=True).start()
    return stop


def peak(proc):
    value = proc.memory_info().peak_wset / 2**20
    verify(value < PEAK_LIMIT, f"3.5 GiB peak working-set cap reached ({value:.1f} MiB)")
    return value


def compare_fields(first, second, key):
    """Check exact numeric trees, including each shape and dtype."""
    verify(set(first) == set(second), f"{key} field set")
    for k in first:
        a, b = first[k], second[k]
        verify(a.shape == b.shape and a.dtype == b.dtype, f"{key} shape/dtype {k}")
        np.testing.assert_array_equal(a, b, err_msg=f"{key}:{k}")
    return len(first)


def numeric_npz(path, expected):
    verify(file_sha(path) == expected, f"array archive hash: {path}")
    with np.load(path, allow_pickle=False) as z:
        verify(len(z.files) == len(set(z.files)), "NPZ duplicate names")
        result = dict(z)
    verify(all(v.dtype.kind in "biuf" and np.isfinite(v).all() for v in result.values()), "invalid numeric archive")
    return result


def verify_control(panel, site, public_weather, public_case):
    weather = panel / "weather" / site
    case = panel / "cases" / site
    a, b = (read_json(p / "run.json") for p in (weather, public_weather))
    for key in ("format", "inputs", "counts", "years", "checks", "source"):
        verify(a[key] == b[key], f"ordinary weather metadata: {key}")
    x, y = (numeric_npz(p / "atmosphere.npz", r["forcing"]) for p, r in ((weather, a), (public_weather, b)))
    nweather = compare_fields(x, y, "ordinary atmosphere")
    ca, cb = (read_json(p / "case.json") for p in (case, public_case))
    for key in ("format", "bundle", "native_manifest", "checks", "source"):
        verify(ca[key] == cb[key], f"ordinary case metadata: {key}")
    x, y = (numeric_npz(p / "initial.npz", r["initial"]) for p, r in ((case, ca), (public_case, cb)))
    ninitial = compare_fields(x, y, "ordinary initial")
    for folder, r, m in ((case, ca, a), (public_case, cb, b)):
        verify(file_sha(folder / "weather/run.json") == r["weather"], "embedded weather receipt")
        verify(file_sha(folder / "weather/atmosphere.npz") == m["forcing"], "embedded atmosphere")
        verify(file_sha(folder / "used_run.def") == r["bundle"]["deck"], "embedded used run.def")
    return dict(
        site=site,
        exact=True,
        weather_fields=nweather,
        initial_fields=ninitial,
        days=sum(a["counts"]),
        optimized_weather=file_sha(weather / "run.json"),
        ordinary_weather=file_sha(public_weather / "run.json"),
        optimized_case=file_sha(case / "case.json"),
        ordinary_case=file_sha(public_case / "case.json"),
        ordinary_weather_path=str(public_weather),
        ordinary_case_path=str(public_case),
    )


def worker(args):
    """Read the original bundle once, prepare one context, export and read back."""
    wait_vm()
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    stop = peak_guard(proc)
    import jax

    from .compact_prepare import check_domain, initialize
    from .native_carbon_inputs import initial_state, validate_deck

    stage = args.panel / "receipts" / "work" / args.site
    recpath = args.panel / "receipts" / (args.site + ".json")
    report = dict(
        site=args.site,
        group=args.group,
        selection_sha256=args.selection_sha,
        status="preparing",
        bundle=str(args.bundle),
        runtime=ident,
    )
    stage_name = "bundle"
    try:
        stage.mkdir(parents=True, exist_ok=False)
        forcing = forcing_receipts(args.root, args.panel / "receipts")
        ident_record = identity(args)
        recorded_manifest_sha = file_sha(args.bundle / "manifest.json")
        m, packet, deck, key = driver.bundle_inputs(args.root, args.bundle, ident, ident_record["physics"])
        confirm_bundle(m, args.site, args.selection_sha, forcing)
        bundle_receipt_path = args.panel / "bundle-receipts" / (args.site + ".json")
        bundle_receipt = read_json(bundle_receipt_path)
        verify(
            bundle_receipt["site"] == args.site
            and bundle_receipt["group"] == args.group
            and bundle_receipt["selection"] == args.selection_sha
            and bundle_receipt["status"] == "admitted",
            "bundle receipt selection identity",
        )
        verify(
            recorded_manifest_sha == bundle_receipt["manifest_sha256"] and m["history"] == bundle_receipt["history"],
            "bundle receipt manifest or historical origin",
        )
        verify(bundle_receipt["parameters"] == m["start"]["parameter_readback"], "bundle receipt parameters")
        verify(
            file_sha(Path(m["history"]["original_deck_path"])) == m["history"]["original_deck_sha256"],
            "historical original deck fingerprint",
        )
        report["bundle_receipt_sha256"] = file_sha(bundle_receipt_path)
        report["bundle_sha256"] = recorded_manifest_sha
        report["forcing_receipt_sha256"] = file_sha(args.panel / "receipts/forcing.json")
        weather, case = stage / "weather", stage / "case"
        weather.mkdir()
        case.mkdir()
        stage_name = "context/domain"
        _, ctx, checks = prepare(args.root, case, m["start"], deck, 1.0)
        (weather / "used_run.def").write_bytes(deck)
        check_domain(ctx, packet)
        validate_deck(ctx.run_def_values, m["start"])
        native = initial_state(packet)
        verify(native.clock == CLOCK and checks["deck_sha256"] == m["deck"], "native state and deck")
        verify(checks["arjv"] == bundle_receipt["arjv"], "bundle receipt ARJV")
        prepared = process_time() - cpu
        peak(proc)
        stage_name = "weather"
        data, years = collect(args.root, ctx, packet, m["start"], forcing["years"])
        days = driver.validate(data, COUNTS, CLOCK)
        atmosphere = weather / "atmosphere.npz"
        forcing_sha = package.save_npz(atmosphere, data)
        weather_record = dict(
            **ident_record,
            format=1,
            inputs=key,
            counts=COUNTS,
            years=years,
            runtime=ident,
            forcing=forcing_sha,
            source=scripts(WEATHER_SOURCE),
            checks=checks,
            prepare_cpu_s=prepared,
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=peak(proc),
            archive_panel=scripts(("archive_panel",)),
        )
        write(weather / "run.json", weather_record)
        weather_record = read_json(weather / "run.json")
        archived = numeric_npz(atmosphere, forcing_sha)
        compare_fields(data, archived, "saved atmosphere")
        verify_first_fields(archived, years)
        del archived
        weather_back, salt, tide, back_meta = driver.load(weather, key)
        jax.tree.map(np.testing.assert_array_equal, days, weather_back)
        verify(back_meta == weather_record, "weather metadata readback")
        stage_name = "case"
        site, state, params = initialize(ctx, packet, m["start"], salt, tide)
        fields = package.flatten(dict(site=site, column=state, params=params))
        initial = package.save_npz(case / "initial.npz", fields)
        case_weather = case / "weather"
        case_weather.mkdir()
        weather_raw = (weather / "run.json").read_bytes()
        (case_weather / "run.json").write_bytes(weather_raw)
        (case_weather / "atmosphere.npz").write_bytes(atmosphere.read_bytes())
        verify(file_sha(case_weather / "atmosphere.npz") == forcing_sha, "copied atmosphere SHA")
        verify(file_sha(args.bundle / "manifest.json") == recorded_manifest_sha, "bundle manifest changed")
        case_record = dict(
            **ident_record,
            format=1,
            initial=initial,
            weather=file_sha(weather / "run.json"),
            bundle=m,
            native_manifest=recorded_manifest_sha,
            checks=checks,
            source=scripts(package.SOURCES),
            runtime=ident,
            archive_panel=scripts(("archive_panel",)),
        )
        write(case / "case.json", case_record)
        restored, origin, met = package.load(case, ident, ident_record["physics"], learned=False)
        jax.tree.map(np.testing.assert_array_equal, (site, state, params, days), restored[:4])
        verify(met == weather_record and restored[4:] == (None, None), "ordinary numeric package readback")
        verify(origin["case"] == file_sha(case / "case.json") and origin["forcing"] == forcing_sha, "case receipt")
        details = dict(
            case=origin["case"],
            fields=len(fields),
            days=len(days.new_year),
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=peak(proc),
        )
        write(case / "export.json", details)
        # Stage and destination share the output volume; use literal, distinct site paths.
        stage_name = "publish"
        published_weather = args.panel / "weather" / args.site
        published_case = args.panel / "cases" / args.site
        verify(not published_weather.exists() and not published_case.exists(), "existing panel package")
        verify(stage.resolve().parent == (args.panel / "receipts/work").resolve(), "stage containment")
        verify(
            published_weather.resolve().parent == (args.panel / "weather").resolve()
            and published_case.resolve().parent == (args.panel / "cases").resolve(),
            "publication containment",
        )
        weather.rename(published_weather)
        case.rename(published_case)
        stage.rmdir()
        report.update(
            status="prepared" if args.control_pending else "admitted",
            case=str(published_case),
            weather=str(published_weather),
            case_sha256=origin["case"],
            initial_sha256=origin["initial"],
            weather_sha256=origin["weather"],
            atmosphere_sha256=origin["forcing"],
            checks=checks,
            historical=m["history"],
            years=years,
            days=sum(COUNTS),
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=peak(proc),
        )
        write(recpath, report)
        print("prepared", args.site, report["status"], report["case"], report["peak_mib"], flush=True)
    except Exception as exc:
        report.update(
            status="excluded"
            if stage_name in ("context/domain", "weather", "case") and isinstance(exc, (ValueError, AssertionError))
            else "failed",
            stage=stage_name,
            reason=f"{type(exc).__name__}: {exc}",
            partial_path=str(stage),
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(recpath, report)
        print("station rejected", args.site, stage_name, report["reason"], flush=True)
    finally:
        stop.set()


def wait_vm():
    while True:
        available = free_virtual_kib()
        if available >= VM_MIN_KIB:
            return available
        print(f"waiting: free virtual memory {available / 1024**2:.2f} GiB (< 8 GiB)", flush=True)
        sleep(20)


def child(args, module, flags):
    wait_vm()
    env = dict(
        os.environ,
        PJRT_NPROC="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
    )
    return subprocess.run(
        [sys.executable, "-m", "research.monthly_coarse_graining." + module, *flags], env=env, check=False
    ).returncode


def terminal_bundle(panel, site):
    path = panel / "bundle-receipts" / (site + ".json")
    manifest = panel / "bundles" / site / "manifest.json"
    while True:
        if path.exists():
            r = read_json(path)
            verify(r["status"] in ("admitted", "excluded"), f"invalid bundle terminal state {site}")
            if r["status"] == "admitted":
                verify(manifest.exists(), f"admitted bundle has no manifest: {site}")
            return r, manifest
        print("waiting for frozen station bundle", site, flush=True)
        sleep(15)


def public_control(args, site, bundle):
    dest = args.panel / "receipts" / "public-control" / site
    weather, case = dest / "weather", dest / "case"
    dest.mkdir(parents=True, exist_ok=True)
    common = ["--root", str(args.root), "--cache", str(args.cache), "--bundle", str(bundle), "--cpu", str(args.cpu)]
    if not (weather / "run.json").exists():
        code = child(args, "compact_driver", common + ["--output", str(weather), "--days", *map(str, COUNTS)])
        verify(code == 0, f"ordinary public weather command status {code}")
    if not (case / "export.json").exists():
        code = child(args, "compact_package", common + ["--weather", str(weather), "--output", str(case)])
        verify(code == 0, f"ordinary public case command status {code}")
    report = verify_control(args.panel, site, weather, case)
    write(dest / "comparison.json", report)
    write(args.panel / "receipts" / "public-control.json", report)
    return report


def inventory(panel, ordered, selected_sha):
    rows = []
    for site, group in ordered:
        path = panel / "receipts" / (site + ".json")
        if path.exists():
            r = read_json(path)
            verify(
                r["selection_sha256"] == selected_sha and r["site"] == site and r["group"] == group,
                "station receipt selection identity",
            )
            rows.append(
                dict(
                    site=site,
                    group=group,
                    status=r["status"],
                    receipt=file_sha(path),
                    case=r.get("case"),
                    reason=r.get("reason"),
                )
            )
        else:
            rows.append(dict(site=site, group=group, status="pending"))
    values = sorted({r["status"] for r in rows})
    counts = {
        group: {v: sum(r["group"] == group and r["status"] == v for r in rows) for v in values} for group in GROUPS
    }
    record = dict(
        selection_sha256=selected_sha,
        groups=counts,
        rows=rows,
        complete=all(r["status"] in ("admitted", "excluded", "failed") for r in rows),
    )
    write(panel / "receipts" / "inventory.json", record)
    return record


def supervise(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    selection_path = args.panel / "selection.json"
    while not selection_path.exists():
        print("waiting for frozen selection", selection_path, flush=True)
        sleep(15)
    ordered, selected_sha = selection(selection_path)
    for name in ("weather", "cases", "receipts"):
        (args.panel / name).mkdir(parents=True, exist_ok=True)
    # Hash each original DIM2 source once (streamed), then recheck its signature per station.
    forcing_receipts(args.root, args.panel / "receipts")
    control_path = args.panel / "receipts" / "public-control.json"
    inventory(args.panel, ordered, selected_sha)
    for site, group in ordered:
        verify(file_sha(selection_path) == selected_sha, "selection changed while processing panel")
        receipt = args.panel / "receipts" / (site + ".json")
        current = read_json(receipt) if receipt.exists() else None
        if current and current["status"] in ("admitted", "excluded", "failed"):
            verify(current["selection_sha256"] == selected_sha, "existing station receipt")
            continue
        bundle_receipt, manifest = terminal_bundle(args.panel, site)
        bundle = manifest.parent
        if bundle_receipt["status"] == "excluded":
            report = dict(
                site=site,
                group=group,
                selection_sha256=selected_sha,
                status="excluded",
                stage="bundle",
                reason=bundle_receipt["reason"],
                bundle_receipt=file_sha(args.panel / "bundle-receipts" / (site + ".json")),
            )
            write(receipt, report)
        elif current is None:
            flags = [
                "worker",
                "--root",
                str(args.root),
                "--panel",
                str(args.panel),
                "--cache",
                str(args.cache),
                "--cpu",
                str(args.cpu),
                "--site",
                site,
                "--group",
                group,
                "--bundle",
                str(bundle),
                "--selection-sha",
                selected_sha,
            ]
            if not control_path.exists():
                flags.append("--control-pending")
            status = child(args, "archive_panel", flags)
            if status != 0 and not receipt.exists():
                report = dict(
                    site=site,
                    group=group,
                    selection_sha256=selected_sha,
                    status="failed",
                    stage="worker",
                    reason=f"worker exit status {status}",
                )
                write(receipt, report)
        current = read_json(receipt)
        if current["status"] == "prepared":
            control = public_control(args, site, bundle)
            verify(control["exact"], "zero-change control")
            current.update(status="admitted", public_control_sha256=file_sha(control_path))
            write(receipt, current)
            print("ordinary zero-change control passed", site, flush=True)
        elif current["status"] == "admitted":
            verify(control_path.exists(), "missing ordinary zero-change control")
        record = inventory(args.panel, ordered, selected_sha)
        print("panel progress", record["groups"], flush=True)
    record = inventory(args.panel, ordered, selected_sha)
    verify(record["complete"] and control_path.exists(), "panel did not complete with a zero-change control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("supervise", "worker"))
    for key in ("root", "panel", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=14)
    parser.add_argument("--site")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--selection-sha")
    parser.add_argument("--control-pending", action="store_true")
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args)
    else:
        supervise(args)
