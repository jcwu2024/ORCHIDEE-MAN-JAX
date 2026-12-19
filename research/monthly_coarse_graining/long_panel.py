"""Fixed training-only long-horizon source runs using the original compact CLI.

The supervisor launches each public command as an independent process and
checks the resulting packets against the first six years of the existing
training panel. It never opens other panel sites or label arms.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SITES = ("021.0-111.0", "189.0-093.0", "083.0-113.0", "313.0-079.0")
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
START_YEAR = 1963
CLOCK = 35040
DAYS = 365
PREFIX_YEARS = 6
PRIMARY_YEARS = 48
FALLBACK_YEARS = 20
ATOL = 1e-8
MIN_VIRTUAL_KIB = 11 * 1024**2
PEAK_CAP = 4 * 2**30
PARAMS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
OBS = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
DOMAIN_MESSAGES = (
    "warm no-snow forcing",
    "compact heat requires zero snow depth",
    "compact heat requires warm soil",
    "new heat profile is outside warm branch",
    "unsupported water/energy transition",
    "unsupported daily plant transition",
)
ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def read_checked(path, digest):
    require(file_sha(path) == digest, f"SHA256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), f"duplicate field: {path}")
        out = dict(z)
    require(
        all(x.dtype.kind in "biuf" and np.isfinite(x).all() for x in out.values()), f"invalid numeric field: {path}"
    )
    return out


def field_report(reference, candidate, *, atol):
    """Absolute comparison with exact discrete values and explicit denominator."""
    a, b = np.asarray(reference), np.asarray(candidate)
    require(a.shape == b.shape and a.dtype == b.dtype, "shape or dtype differs")
    finite = np.isfinite(a) & np.isfinite(b)
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    miss = (~finite) | ((a != b) if a.dtype.kind in "biu" else (delta > atol))
    first = list(map(int, np.unravel_index(int(np.argmax(miss)), miss.shape))) if miss.any() else None
    return dict(
        samples=int(a.size),
        mismatch=int(miss.sum()),
        exact=int((a == b).sum()),
        max_abs=float(delta[finite].max(initial=0)) if finite.any() else None,
        first_mismatch=first,
    )


def summarize_fields(fields):
    return dict(
        fields=fields,
        field_count=len(fields),
        samples=sum(x["samples"] for x in fields.values()),
        mismatch=sum(x["mismatch"] for x in fields.values()),
        exact=sum(x["exact"] for x in fields.values()),
        max_abs=max((x["max_abs"] for x in fields.values() if x["max_abs"] is not None), default=0.0),
        pass_all=all(not x["mismatch"] for x in fields.values()),
    )


def fixed_bundle(panel, site):
    require(site in SITES, "site outside fixed training-only list")
    directory = panel / "bundles" / site
    record = read_json(directory / "manifest.json")
    start = record["start"]
    require(record["format"] == 1 and record["site_code"] == start["site"] == site, "site identity")
    require(record["mode"] == record["name"] == "control" and "weights" not in record, "control only")
    require(
        record["physics"] == PHYSICS and start["year"] == START_YEAR and start["initial_clock"] == CLOCK,
        "restart identity",
    )
    require(file_sha(directory / "start.pkl") == start["checkpoint_sha256"], "restart hash")
    require(file_sha(directory / "used_run.def") == record["deck"], "deck hash")
    return directory, record


def verify_weather(panel, site, folder, years):
    _, bundle = fixed_bundle(panel, site)
    old_folder = panel / "cases" / site / "weather"
    old = read_json(old_folder / "run.json")
    new = read_json(folder / "run.json")
    key = {k: bundle[k] for k in ("physics", "deck", "config", "start")}
    require(new["format"] == old["format"] == 1 and new["inputs"] == old["inputs"] == key, "weather input identity")
    require(new["source"] == old["source"] and new["checks"] == old["checks"], "weather source or deck mismatch")
    require(old["counts"] == [DAYS] * PREFIX_YEARS and new["counts"] == [DAYS] * years, "weather schedule")
    require(new["years"][:PREFIX_YEARS] == old["years"], "annual forcing path/hash/CO2 metadata prefix")
    reference = read_checked(old_folder / "atmosphere.npz", old["forcing"])
    candidate = read_checked(folder / "atmosphere.npz", new["forcing"])
    require(set(reference) == set(candidate), "weather field set")
    n, total = PREFIX_YEARS * DAYS, years * DAYS
    comparisons = {}
    for k, a in reference.items():
        b = candidate[k]
        if k not in ("salinity", "tide_height"):
            require(a.shape[0] == n and b.shape[0] == total, f"weather day count: {k}")
            b = b[:n]
        comparisons[k] = field_report(a, b, atol=0.0)
    expected = CLOCK + np.arange(1, total * 48 + 1).reshape(total, 48)
    require(np.array_equal(candidate["istp"], expected), "full half-hour clock")
    require(np.array_equal(candidate["new_year"], np.arange(total) % DAYS == 0), "full year switches")
    require(len(new["years"]) == years, "annual record count")
    for i, row in enumerate(new["years"]):
        require(row["year"] == START_YEAR + i and row["days"] == DAYS, "annual weather calendar")
        require(
            row["first"] == CLOCK + i * DAYS * 48 + 1 and row["last"] == CLOCK + (i + 1) * DAYS * 48,
            "annual source clock",
        )
        require(np.all(candidate["ccanopy"][i * DAYS : (i + 1) * DAYS] == row["co2"]), "annual CO2")
    require(not candidate["precip_snow"].any() and candidate["temp_air"].min() > 273.15, "warm no-snow forcing")
    report = summarize_fields(comparisons)
    return dict(
        **report,
        years=years,
        days=total,
        minimum_air_K=float(candidate["temp_air"].min()),
        peak_mib=new["peak_mib"],
        prefix_days=n,
        old_receipt=file_sha(old_folder / "run.json"),
        new_receipt=file_sha(folder / "run.json"),
        old_forcing=old["forcing"],
        new_forcing=new["forcing"],
        first_clock=CLOCK + 1,
        last_clock=int(expected[-1, -1]),
    )


def verify_case(panel, site, folder, weather, years):
    bundle_folder, bundle = fixed_bundle(panel, site)
    origin = panel / "cases" / site
    old, new = (read_json(p / "case.json") for p in (origin, folder))
    for key in ("format", "bundle", "native_manifest", "checks", "source"):
        require(old[key] == new[key], f"case metadata {key}")
    require(
        new["bundle"] == bundle and new["native_manifest"] == file_sha(bundle_folder / "manifest.json"),
        "case bundle origin",
    )
    require(file_sha(folder / "used_run.def") == bundle["deck"], "case run.def")
    reference = read_checked(origin / "initial.npz", old["initial"])
    candidate = read_checked(folder / "initial.npz", new["initial"])
    require(set(reference) == set(candidate), "initial tree fields")
    fields = summarize_fields({k: field_report(reference[k], candidate[k], atol=0.0) for k in reference})
    require(np.array_equal(candidate["params"], bundle["start"]["parameter_readback"]), "physical parameters")
    require(
        int(candidate["column.clock"]) == CLOCK and int(candidate["site.heat.njsc"].item()) == 2,
        "compact start/texture",
    )
    met = read_json(weather / "run.json")
    require(met["counts"] == [DAYS] * years, "case weather count")
    require(
        file_sha(folder / "weather/run.json") == new["weather"] == file_sha(weather / "run.json"),
        "embedded weather metadata",
    )
    require(file_sha(folder / "weather/atmosphere.npz") == met["forcing"], "embedded forcing")
    return dict(
        **fields,
        case=file_sha(folder / "case.json"),
        old_case=file_sha(origin / "case.json"),
        initial=new["initial"],
        old_initial=old["initial"],
        weather=new["weather"],
        bundle=new["native_manifest"],
        peak_mib=read_json(folder / "export.json")["peak_mib"],
    )


def verify_control(panel, site, folder, case, years):
    _, bundle = fixed_bundle(panel, site)
    source_case = panel / "cases" / site
    label_folder = panel / "labels" / site
    labels_meta = read_json(label_folder / "run.json")
    base = labels_meta["arms"]["base"]
    receipt = read_json(folder / "run.json")
    cm = read_json(case / "case.json")
    require(receipt["format"] == 1 and receipt["contract"]["mode"] == "control", "physical control")
    require(receipt["origin"]["case"] == receipt["contract"]["case"] == file_sha(case / "case.json"), "control case")
    require(
        receipt["origin"]["bundle"] == bundle
        and receipt["origin"]["initial"] == cm["initial"]
        and receipt["origin"]["weather"] == cm["weather"],
        "control origin",
    )
    require(receipt["multipliers"] == list(base["multipliers"]) == [1.0] * 4, "baseline multipliers")
    values = bundle["start"]["parameter_readback"]
    require(
        receipt["contract"]["parameters"] == dict(zip(PARAMS, values, strict=True)) and base["parameters"] == values,
        "baseline four parameters",
    )
    require(
        labels_meta["origin"]["case"] == file_sha(source_case / "case.json")
        and labels_meta["days"] == PREFIX_YEARS * DAYS,
        "six-year base lineage",
    )
    require(labels_meta["source"] == receipt["source"], "original physical source differs")
    total, prefix = years * DAYS, PREFIX_YEARS * DAYS
    require(
        receipt["offset"] == 0
        and receipt["days"] == total
        and receipt["initial_clock"] == CLOCK
        and receipt["last_clock"] == CLOCK + 48 * total,
        "control interval",
    )
    a = read_checked(label_folder / "base.npz", base["sha"])
    b = read_checked(folder / "daily.npz", receipt["daily"])
    require(set(b).issubset(a), "base missing daily source field")
    comparisons = {}
    for k, v in b.items():
        require(len(v) == total and len(a[k]) == prefix, f"daily length: {k}")
        comparisons[k] = field_report(a[k], v[:prefix], atol=ATOL)
    daily = summarize_fields(comparisons)
    gates = field_report(a["obs"][:, 0] == 0.0, b["obs"][:prefix, 0] == 0.0, atol=0.0)
    require(np.array_equal(b["clock"], CLOCK + 48 * np.arange(1, total + 1)), "full daily clock")
    require(b["carbon.valid"].all(), "invalid daily transition")
    initial = read_checked(case / "initial.npz", cm["initial"])
    final = read_checked(folder / "final.npz", receipt["final"])
    require(int(final["column.clock"]) == CLOCK + 48 * total, "final cursor")
    carbon = b["carbon.live_carbon"]
    np.testing.assert_allclose(final["column.plant.carbon"][:12].sum(), carbon[-1], rtol=1e-14, atol=1e-10)
    delta = np.diff(np.r_[initial["column.plant.carbon"][:12].sum(), carbon])
    obs = b["obs"]
    require(obs.shape == (total, 6), "six daily observations")
    closure = dict(
        live_gC=float(np.abs(delta - obs[:, 1] + b["carbon.death"] + b["carbon.turnover"]).max()),
        npp_gC=float(np.abs(obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]).max()),
        **{k: float(np.abs(b["ledger." + k]).max()) for k in ("soil", "canopy", "evaporation", "energy")},
    )
    require(all(v < (1e-7 if k == "energy" else 1e-8) for k, v in closure.items()), ("full physical closure", closure))
    require(len(receipt["annual"]) == years, "annual output count")
    zeros = []
    for i, row in enumerate(receipt["annual"]):
        part = obs[i * DAYS : (i + 1) * DAYS]
        z = int((part[:, 0] == 0.0).sum())
        require(
            row["year"] == START_YEAR + i and row["days"] == DAYS and row["zero_gpp"] == z, "annual zero-day record"
        )
        np.testing.assert_allclose(
            [row["sums"][OBS[j]] for j in (0, 1, 4, 5)], [part[:, j].sum() for j in (0, 1, 4, 5)], atol=ATOL, rtol=0.0
        )
        np.testing.assert_array_equal([row["endpoint"][OBS[j]] for j in (2, 3)], part[-1, 2:4])
        zeros.append(z)
    return dict(
        years=years,
        days=total,
        prefix_days=prefix,
        prefix=daily,
        zero_gpp_gate=gates,
        pass_all=daily["pass_all"] and not gates["mismatch"],
        zero_days=sum(zeros),
        zero_days_annual=zeros,
        minimum_soil_K=float(b["ledger.heat_min"].min()),
        closure=closure,
        last_clock=int(b["clock"][-1]),
        receipt=file_sha(folder / "run.json"),
        daily=receipt["daily"],
        final=receipt["final"],
        label_receipt=file_sha(label_folder / "run.json"),
        base=base["sha"],
        peak_mib=receipt["peak_mib"],
    )


def failure_kind(text):
    return "warm-domain" if any(message in text for message in DOMAIN_MESSAGES) else "technical-or-other-gate"


def fallback_allowed(status):
    return status == "warm-domain"


class StageFailure(RuntimeError):
    def __init__(self, stage, status, reason, record):
        super().__init__(reason)
        self.stage, self.status, self.record = stage, status, record


def free_virtual_kib():
    return int(
        subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"],
            text=True,
        ).strip()
    )


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_stage(args, site, horizon, stage, module, folder, flags, marker):
    """Launch a public entry point and retain its complete log and peak memory."""
    import psutil

    log = args.output / "logs" / f"{site}-{stage}{horizon}.log"
    receipt_path = args.output / "attempts" / f"{site}-{stage}{horizon}.json"
    if (folder / marker).is_file():
        record = dict(
            stage=stage, status="existing-complete", directory=str(folder), artifact=file_sha(folder / marker)
        )
        meta = read_json(folder / marker)
        record.update(command=meta.get("command"), peak_mib=meta.get("peak_mib"), artifact_path=str(folder / marker))
        if log.is_file():
            record.update(log=str(log), log_sha256=file_sha(log))
        if receipt_path.is_file():
            record["prior_attempt"] = read_json(receipt_path)
        return record
    if folder.exists():
        status, reason = "technical-or-other-gate", f"unfinished target already exists: {folder}"
        record = dict(stage=stage, horizon=horizon, directory=str(folder), log=str(log), status=status, reason=reason)
        if log.is_file():
            text = log.read_text(encoding="utf8", errors="replace")
            status, reason = failure_kind(text), "\n".join(text.splitlines()[-15:])
            record.update(status=status, reason=reason, log_sha256=file_sha(log))
        save_json(receipt_path, record)
        raise StageFailure(stage, status, reason, record)
    while True:
        free = free_virtual_kib()
        if free > MIN_VIRTUAL_KIB:
            break
        print(site, stage, "waiting for free virtual memory", free, flush=True)
        time.sleep(60)
    require(
        subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip() == PHYSICS,
        "physics tree changed",
    )
    cmd = [
        sys.executable,
        "-m",
        "research.monthly_coarse_graining." + module,
        "--root",
        str(args.root),
        "--cache",
        str(args.cache),
        "--output",
        str(folder),
        "--cpu",
        "20",
        *flags,
    ]
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    record = dict(
        stage=stage,
        horizon=horizon,
        command=cmd,
        directory=str(folder),
        log=str(log),
        start_utc=utc(),
        free_virtual_kib=free,
    )
    print(site, stage, horizon, "start", free, flush=True)
    with log.open("x", encoding="utf8") as stream:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            env=os.environ.copy(),
        )
        process = psutil.Process(proc.pid)

        def read_lines():
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                print(site, stage, line.rstrip(), flush=True)

        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()
        peak, stopped = 0, False
        while proc.poll() is None:
            try:
                peak = max(peak, process.memory_info().peak_wset)
                if peak > PEAK_CAP:
                    stopped = True
                    process.terminate()
            except psutil.NoSuchProcess:
                break
            time.sleep(1)
        code = proc.wait()
        reader.join()
    record.update(
        exit_code=code,
        wall_s=time.monotonic() - started,
        finish_utc=utc(),
        peak_mib=peak / 2**20,
        log_sha256=file_sha(log),
    )
    if code or stopped:
        text = log.read_text(encoding="utf8", errors="replace")
        record.update(status="memory-cap" if stopped else failure_kind(text), reason="\n".join(text.splitlines()[-15:]))
        save_json(receipt_path, record)
        raise StageFailure(stage, record["status"], record["reason"], record)
    require((folder / marker).is_file(), f"{stage} completed without expected artifact")
    record.update(status="complete", artifact=file_sha(folder / marker))
    save_json(receipt_path, record)
    return record


def output_paths(output, site, years):
    original = [output / k / site for k in ("weather", "cases", "control")]
    if years == PRIMARY_YEARS:
        return (*original, PRIMARY_YEARS)
    weather, case, control = original
    reuse_weather = (weather / "run.json").is_file()
    reuse_case = reuse_weather and (case / "case.json").is_file()
    return (
        weather if reuse_weather else weather / "fallback20",
        case if reuse_case else case / "fallback20",
        control / "fallback20",
        PRIMARY_YEARS if reuse_weather else FALLBACK_YEARS,
    )


def evaluate_site(args, site, years):
    bundle, _ = fixed_bundle(args.panel, site)
    weather, case, control, weather_years = output_paths(args.output, site, years)
    report = dict(site=site, years=years, days=years * DAYS, stages={}, verification={})
    try:
        flags = ["--bundle", str(bundle), "--days", *([str(DAYS)] * weather_years)]
        report["stages"]["weather"] = run_stage(
            args, site, years, "weather", "compact_driver", weather, flags, "run.json"
        )
        report["verification"]["weather"] = verify_weather(args.panel, site, weather, weather_years)
        require(report["verification"]["weather"]["pass_all"], "weather prefix parity")
        flags = ["--bundle", str(bundle), "--weather", str(weather)]
        report["stages"]["case"] = run_stage(args, site, years, "case", "compact_package", case, flags, "case.json")
        report["verification"]["case"] = verify_case(args.panel, site, case, weather, weather_years)
        require(report["verification"]["case"]["pass_all"], "initial prefix parity")
        flags = ["--case", str(case), "--days", str(years * DAYS), "--scale", "1", "1", "1", "1"]
        report["stages"]["control"] = run_stage(args, site, years, "control", "compact_run", control, flags, "run.json")
        report["verification"]["control"] = verify_control(args.panel, site, control, case, years)
        require(report["verification"]["control"]["pass_all"], "daily or zero-day prefix parity")
        report["status"] = "pass"
    except StageFailure as exc:
        report["stages"][exc.stage] = exc.record
        report.update(status=exc.status, failure_stage=exc.stage, reason=str(exc))
    except (AssertionError, ValueError, OSError, KeyError) as exc:
        report.update(status="verification-failed", reason=f"{type(exc).__name__}: {exc}")
    report["finish_utc"] = utc()
    save_json(args.output / f"{site}-{years}-result.json", report)
    print(site, years, report["status"], report.get("reason", ""), flush=True)
    return report


def main():
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--sites", nargs="+", choices=SITES, default=SITES)
    args = parser.parse_args()
    require(
        len(set(args.sites)) == len(args.sites) and list(args.sites) == [x for x in SITES if x in args.sites],
        "fixed site order",
    )
    require(
        subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip() == PHYSICS, "physics tree"
    )
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([20])
    reports = {}
    for site in args.sites:
        primary_path = args.output / f"{site}-{PRIMARY_YEARS}-result.json"
        primary = read_json(primary_path) if primary_path.is_file() else evaluate_site(args, site, PRIMARY_YEARS)
        item = {"primary": primary}
        if fallback_allowed(primary["status"]):
            fallback_path = args.output / f"{site}-{FALLBACK_YEARS}-result.json"
            item["fallback"] = (
                read_json(fallback_path) if fallback_path.is_file() else evaluate_site(args, site, FALLBACK_YEARS)
            )
        reports[site] = item
        total = {
            site: read_json(args.output / f"{site}-{PRIMARY_YEARS}-result.json")
            for site in SITES
            if (args.output / f"{site}-{PRIMARY_YEARS}-result.json").is_file()
        }
        fallback_status = {
            site: read_json(args.output / f"{site}-{FALLBACK_YEARS}-result.json")["status"]
            for site in SITES
            if (args.output / f"{site}-{FALLBACK_YEARS}-result.json").is_file()
        }
        summary = dict(
            fixed_sites=list(SITES),
            primary_years=PRIMARY_YEARS,
            fallback_years=FALLBACK_YEARS,
            total=4,
            primary_pass=sum(r["status"] == "pass" for r in total.values()),
            primary_attempted=len(total),
            primary_status={site: r["status"] for site, r in total.items()},
            primary_failed=sum(r["status"] != "pass" for r in total.values()),
            fallback_attempted=len(fallback_status),
            fallback_pass=sum(status == "pass" for status in fallback_status.values()),
            fallback_status=fallback_status,
            physics=PHYSICS,
            source=file_sha(Path(__file__)),
            python=sys.executable,
            updated_utc=utc(),
        )
        save_json(args.output / "manifest.json", summary)
    print("fixed panel supervisor finished", {k: v["primary"]["status"] for k, v in reports.items()}, flush=True)


if __name__ == "__main__":
    main()
