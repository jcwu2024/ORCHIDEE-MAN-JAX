"""Audit and compare completed training-only long-horizon assessment reports.

Only the four fixed training sites and their existing physical base arrays are
read. Annual fluxes are sums; stocks are endpoints. No forecast is rerun.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import long_panel, long_shared

FLUX = ("GPP", "NPP", "resp_maint", "resp_growth")
STOCK = ("AGB", "BGB")
OBS = FLUX[:2] + STOCK + FLUX[2:]
ZERO = ("physical", "predicted", "false_zero", "missed_zero", "mismatches", "denominator")
WINDOWS = {
    "first24": (1963, 1986),
    "second24": (1987, 2010),
    "first6": (1963, 1968),
    "years7to24": (1969, 1986),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(np.isclose(actual, expected, rtol=1e-12, atol=1e-8), f"inconsistent {label}: {actual} != {expected}")


def relative(predicted, physical):
    """Signed percent in the original physical denominator; zero is undefined."""
    return None if physical == 0 else float((predicted - physical) / physical * 100)


def distribution(values):
    present = np.asarray([v for v in values if v is not None], dtype=np.float64)
    require(np.isfinite(present).all(), "nonfinite distribution")
    if not len(present):
        return dict(n=0, missing=len(values), mean=None, median=None, minimum=None, p10=None, p90=None, maximum=None)
    return dict(
        n=len(present),
        missing=len(values) - len(present),
        mean=float(present.mean()),
        median=float(np.median(present)),
        minimum=float(present.min()),
        p10=float(np.quantile(present, 0.1)),
        p90=float(np.quantile(present, 0.9)),
        maximum=float(present.max()),
    )


def slope(years, values):
    """Ordinary least squares in actual years; report the usable denominator."""
    pairs = [(float(y), float(v)) for y, v in zip(years, values, strict=True) if v is not None]
    if len(pairs) < 2:
        return dict(n=len(pairs), per_year=None)
    x, y = np.asarray(pairs).T
    x = x - x.mean()
    denom = float(x @ x)
    require(denom > 0 and np.isfinite(y).all(), "invalid trend years")
    return dict(n=len(pairs), per_year=float(x @ (y - y.mean()) / denom))


def validate_zero(zero, days):
    require(
        all(isinstance(zero[k], int) and not isinstance(zero[k], bool) for k in (*ZERO, "difference")), "zero counts"
    )
    a, b, false, missed = (zero[k] for k in ("physical", "predicted", "false_zero", "missed_zero"))
    require(zero["denominator"] == days and 0 <= a <= days and 0 <= b <= days, "zero denominator")
    require(0 <= missed <= a and 0 <= false <= days - a, "zero classifications")
    require(
        b == a - missed + false and zero["difference"] == b - a and zero["mismatches"] == false + missed,
        "zero accounting",
    )


def validate_annual(entry, physical):
    """Cross-check reported annual controls against the hashed physical daily series."""
    n_years = entry["years"]
    annual = entry["periods"]["annual"]
    require(n_years in (20, 48) and len(annual) == n_years and entry["days"] == n_years * 365, "annual length")
    obs, clock = physical["obs"], physical["clock"]
    require(obs.shape == (n_years * 365, 6) and np.isfinite(obs).all(), "physical observation shape")
    np.testing.assert_array_equal(clock, long_panel.CLOCK + 48 * np.arange(1, len(obs) + 1))
    for i, row in enumerate(annual):
        year = long_panel.START_YEAR + i
        require(row["first_year"] == row["last_year"] == year and row["days"] == 365, f"calendar {year}")
        validate_zero(row["zero"], 365)
        sample = obs[i * 365 : (i + 1) * 365]
        require(row["zero"]["physical"] == int(np.sum(sample[:, 0] == 0)), f"physical zero {year}")
        for j, name in enumerate(OBS):
            a, b = row["physical"][name], row["predicted"][name]
            require(np.isfinite(a) and np.isfinite(b) and np.isfinite(row["error"][name]), f"finite {year}/{name}")
            expected = float(sample[:, j].sum() if name in FLUX else sample[-1, j])
            close(a, expected, f"physical {year}/{name}")
            close(row["error"][name], b - a, f"error {year}/{name}")
    for key, start, end in (
        ("full", 0, n_years),
        ("first6", 0, 6),
        ("year7_onward", 6, n_years),
        ("last6", n_years - 6, n_years),
    ):
        original = entry["periods"][key]
        derived = period(annual[start:end])
        require(
            original["first_year"] == derived["first_year"]
            and original["last_year"] == derived["last_year"]
            and original["days"] == derived["days"],
            f"{key} calendar",
        )
        for field in ("physical", "predicted"):
            for name in OBS:
                close(original[field][name], derived[field][name], f"{key}/{field}/{name}")
        for name in OBS:
            close(original["error"][name], derived["difference"][name], f"{key}/error/{name}")
        for name in ZERO:
            require(original["zero"][name] == derived["zero"][name], f"{key}/zero/{name}")
        require(
            original["zero"]["difference"] == derived["zero"]["predicted"] - derived["zero"]["physical"],
            f"{key}/zero/difference",
        )
    return annual


def period(annual):
    """Aggregate annual totals, never sum yearly end-of-year stocks."""
    require(bool(annual), "empty period")
    years = [r["first_year"] for r in annual]
    require(years == list(range(years[0], years[-1] + 1)), "nonconsecutive period")
    reference = {k: float(sum(r["physical"][k] for r in annual)) for k in FLUX}
    predicted = {k: float(sum(r["predicted"][k] for r in annual)) for k in FLUX}
    reference.update({k: float(annual[-1]["physical"][k]) for k in STOCK})
    predicted.update({k: float(annual[-1]["predicted"][k]) for k in STOCK})
    relative_bias = {k: relative(predicted[k], reference[k]) for k in OBS}
    annual_pct = {k: [relative(r["predicted"][k], r["physical"][k]) for r in annual] for k in OBS}
    zeros = {k: sum(r["zero"][k] for r in annual) for k in ZERO}
    zeros["true_zero"] = zeros["physical"] - zeros["missed_zero"]
    zeros["true_nonzero"] = zeros["denominator"] - zeros["physical"] - zeros["false_zero"]
    return dict(
        first_year=years[0],
        last_year=years[-1],
        days=len(annual) * 365,
        physical=reference,
        predicted=predicted,
        difference={k: predicted[k] - reference[k] for k in OBS},
        relative_percent=relative_bias,
        annual_relative_distribution={k: distribution(annual_pct[k]) for k in OBS},
        trend={
            k: dict(
                percent_points_per_year=slope(years, annual_pct[k]),
                absolute_error_per_year=slope(years, [r["predicted"][k] - r["physical"][k] for r in annual]),
                negative_physical_years=sum(r["physical"][k] < 0 for r in annual),
                zero_physical_years=sum(r["physical"][k] == 0 for r in annual),
            )
            for k in OBS
        },
        zero=zeros,
    )


def windows(annual, training):
    start, end = annual[0]["first_year"], annual[-1]["last_year"]
    specifications = {**WINDOWS, "last6": (end - 5, end), "full": (start, end)}
    result = {}
    for name, (first, last) in specifications.items():
        if first < start or last > end:
            result[name] = dict(available=False, requested=[first, last], available_years=[start, end])
            continue
        item = period(annual[first - start : last - start + 1])
        through = training["known_through_year"]
        item["training_exposure"] = (
            "unknown"
            if not training["complete"]
            else "within_training_horizon"
            if last <= through
            else "after_training_horizon"
            if first > through
            else "overlaps_training_horizon"
        )
        result[name] = dict(available=True, **item)
    return result


def command_option(command, option):
    if option not in command:
        return None
    i = command.index(option)
    require(i + 1 < len(command) and command.count(option) == 1, f"invalid {option}")
    return command[i + 1]


def exposure(folder):
    """Follow recorded initialization ancestry; unknown links never imply holdout."""
    chain, seen = [], set()
    current = Path(folder)
    complete = True
    while True:
        canonical = str(current.resolve())
        require(canonical not in seen, "training ancestry cycle")
        seen.add(canonical)
        raw = (current / "run.json").read_bytes()
        report = json.loads(raw)
        days = report.get("days")
        require(isinstance(days, int) and days > 0 and days % 365 == 0, "training calendar")
        chain.append(
            dict(
                path=canonical,
                report=long_panel.file_sha(current / "run.json"),
                days=days,
                kind=report.get("kind"),
                starting=report.get("starting"),
            )
        )
        prior = report.get("starting")
        if not prior:
            break
        parent = command_option(report["command"], "--fit")
        if parent is None or not (Path(parent) / "run.json").is_file():
            complete = False
            break
        require(long_panel.file_sha(Path(parent) / "run.json") == prior["report"], "training ancestor SHA")
        parent_record = json.loads((Path(parent) / "run.json").read_bytes())
        parent_checkpoint = parent_record["checkpoints"][str(prior["step"])]
        require(
            parent_checkpoint["sha"] == prior["weights"] and parent_record["network"] == prior["network"],
            "training ancestor checkpoint",
        )
        require(
            long_panel.file_sha(Path(parent) / parent_checkpoint["file"]) == prior["weights"],
            "training ancestor weights SHA",
        )
        current = Path(parent)
    through = long_panel.START_YEAR - 1 + max(x["days"] for x in chain) // 365
    return dict(complete=complete, known_through_year=through, chain=chain)


def source_report(folder, physical_folder):
    """Validate completed train-only assessment and its immutable provenance."""
    folder, physical_folder = Path(folder), Path(physical_folder)
    receipt = json.loads((folder / "complete.json").read_bytes())
    require(receipt["group"] == "train", "training-only completion")
    raw = (folder / "run.json").read_bytes()
    report = json.loads(raw)
    require(receipt["run"] == long_panel.file_sha(folder / "run.json"), "completion SHA")
    require(
        report["fixed_sites"] == list(long_panel.SITES) and set(report["sites"]) == set(long_panel.SITES), "fixed sites"
    )
    require(report["method"] == long_panel.file_sha(Path(long_shared.__file__)), "long evaluator source SHA")
    require(
        report["physical_manifest"] == long_panel.file_sha(physical_folder / "manifest.json"), "physical manifest SHA"
    )
    require(
        Path(command_option(report["command"], "--physical")).resolve() == physical_folder.resolve(), "physical path"
    )
    require(report["candidate"]["physics"] == long_panel.PHYSICS, "physics tree")
    statuses = {s: report["sites"][s]["status"] for s in long_panel.SITES}
    require(
        report["summary"]
        == dict(
            planned=len(long_panel.SITES),
            physical_admitted=sum(x != "physical_failed" for x in statuses.values()),
            successful=sum(x == "ok" for x in statuses.values()),
            statuses=statuses,
        ),
        "assessment denominator",
    )
    fit_path, training_path = Path(report["fit"]), Path(report["training"])
    training_receipt = json.loads((training_path / "complete.json").read_bytes())
    require(training_receipt["group"] == "train", "training-only candidate provenance")
    _, ck, key, _, train_digest = long_shared.fixed_training_candidate(fit_path, training_path)
    require(key == report["candidate"] and train_digest == report["training_report"], "candidate source provenance")
    meta = json.loads((fit_path / "run.json").read_bytes())
    checkpoint = meta["checkpoints"][str(ck["step"])]
    require(long_panel.file_sha(fit_path / checkpoint["file"]) == ck["weights"], "weight file SHA")
    training = exposure(fit_path)
    for site in long_panel.SITES:
        row = report["sites"][site]
        require(json.loads((folder / f"{site}.json").read_bytes()) == row, f"site report mismatch: {site}")
        years, physical_status = long_shared.fixed_physics(physical_folder, site)
        require(row["physical"] == physical_status, f"physical status mismatch: {site}")
        if years is None:
            require(row["status"] == "physical_failed", f"physical failure lost: {site}")
        else:
            require(row["status"] != "physical_failed" and row["years"] == years, f"physical horizon: {site}")
    return report, dict(
        path=str(folder.resolve()),
        report_sha256=long_panel.file_sha(folder / "run.json"),
        physical_manifest=report["physical_manifest"],
        method=report["method"],
        candidate=key,
        training_assessment=train_digest,
        training_exposure=training,
    )


def physical_data(folder, site, years, expected):
    weather, case, control, _ = long_panel.output_paths(folder, site, years)
    del weather
    require(long_panel.file_sha(case / "case.json") == expected["case"]["case"], "case SHA")
    path = control / "daily.npz"
    require(long_panel.file_sha(path) == expected["physical_daily"], "physical daily SHA")
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate physical fields")
        return dict(obs=z["obs"], clock=z["clock"])


def site_result(row, annual, training):
    if row["status"] != "ok":
        return dict(status=row["status"], reason=row.get("reason"), physical=row["physical"], years=row.get("years"))
    require(row["prefix"]["pass_all"] and row["prefix"]["gate_pass"], "prefix audit")
    return dict(
        status="ok",
        physical_daily=row["physical_daily"],
        case=row["case"]["case"],
        years=row["years"],
        annual=[
            dict(
                year=x["first_year"],
                physical=x["physical"],
                predicted=x["predicted"],
                relative_percent={k: relative(x["predicted"][k], x["physical"][k]) for k in OBS},
                zero=x["zero"],
            )
            for x in annual
        ],
        windows=windows(annual, training),
    )


def aggregate(site_rows, sites, window):
    available = [s for s in sites if site_rows[s]["status"] == "ok" and site_rows[s]["windows"][window]["available"]]
    data = [site_rows[s]["windows"][window] for s in available]
    by_variable = {}
    for name in OBS:
        by_variable[name] = dict(
            cumulative_or_endpoint_percent=distribution([x["relative_percent"][name] for x in data]),
            site_equal_mean_annual_percent=distribution(
                [x["annual_relative_distribution"][name]["mean"] for x in data]
            ),
            trend_percent_points_per_year=distribution(
                [x["trend"][name]["percent_points_per_year"]["per_year"] for x in data]
            ),
            annual_percent_distribution=distribution(
                [
                    a["relative_percent"][name]
                    for s in available
                    for a in site_rows[s]["annual"]
                    if site_rows[s]["windows"][window]["first_year"]
                    <= a["year"]
                    <= site_rows[s]["windows"][window]["last_year"]
                ]
            ),
        )
    zeros = {k: sum(x["zero"][k] for x in data) for k in (*ZERO, "true_zero", "true_nonzero")}
    excluded = {}
    for site in long_panel.SITES:
        if site in available:
            continue
        row = site_rows[site]
        if row["status"] != "ok":
            excluded[site] = row["status"]
        elif site not in sites:
            excluded[site] = "outside_comparison_cohort"
        else:
            excluded[site] = "window_unavailable"
    return dict(
        planned=len(long_panel.SITES),
        cohort=len(sites),
        available=len(available),
        sites=available,
        excluded=excluded,
        variables=by_variable,
        zero=zeros,
    )


def analyze(candidates, physical_folder):
    reports, provenance = {}, {}
    for name, folder in candidates.items():
        reports[name], provenance[name] = source_report(folder, physical_folder)
    first = next(iter(reports.values()))
    for name, report in reports.items():
        require(
            report["physical_manifest"] == first["physical_manifest"] and report["method"] == first["method"],
            f"unmatched source {name}",
        )
    result = dict(fixed_sites=list(long_panel.SITES), candidates={}, windows=list(WINDOWS) + ["last6", "full"])
    for name, report in reports.items():
        result["candidates"][name] = dict(provenance=provenance[name], sites={})
    for site in long_panel.SITES:
        rows = {name: report["sites"][site] for name, report in reports.items()}
        admitted = [r for r in rows.values() if r["status"] == "ok"]
        if admitted:
            ref = admitted[0]
            for row in admitted[1:]:
                require(
                    row["physical_daily"] == ref["physical_daily"]
                    and row["case"] == ref["case"]
                    and row["years"] == ref["years"],
                    f"unmatched physical identity: {site}",
                )
            physical = physical_data(physical_folder, site, ref["years"], ref)
        for name, row in rows.items():
            annual = validate_annual(row, physical) if row["status"] == "ok" else None
            result["candidates"][name]["sites"][site] = site_result(row, annual, provenance[name]["training_exposure"])
    common = [
        s for s in long_panel.SITES if all(result["candidates"][n]["sites"][s]["status"] == "ok" for n in reports)
    ]
    result["common_sites"] = common
    for candidate in result["candidates"].values():
        sites = candidate["sites"]
        candidate["available"] = {w: aggregate(sites, list(long_panel.SITES), w) for w in result["windows"]}
        candidate["common"] = {w: aggregate(sites, common, w) for w in result["windows"]}
    for name, report in reports.items():
        folder = Path(candidates[name])
        require(long_panel.file_sha(folder / "run.json") == provenance[name]["report_sha256"], "assessment changed")
        require(
            long_panel.file_sha(Path(report["training"]) / "run.json") == report["training_report"], "training changed"
        )
        require(
            long_panel.file_sha(Path(report["fit"]) / "run.json") == report["candidate"]["fit"]["report"], "fit changed"
        )
        fit = Path(report["fit"])
        fit_record = json.loads((fit / "run.json").read_bytes())
        ck = report["candidate"]["fit"]
        require(
            long_panel.file_sha(fit / fit_record["checkpoints"][str(ck["step"])]["file"]) == ck["weights"],
            "weights changed",
        )
        require(exposure(fit) == provenance[name]["training_exposure"], "training ancestor changed")
        for site in long_panel.SITES:
            require(json.loads((folder / f"{site}.json").read_bytes()) == report["sites"][site], "site report changed")
        require(long_panel.file_sha(Path(long_shared.__file__)) == report["method"], "method changed")
    require(
        long_panel.file_sha(Path(physical_folder) / "manifest.json") == first["physical_manifest"], "manifest changed"
    )
    for site in long_panel.SITES:
        usable = [r["sites"][site] for r in reports.values() if r["sites"][site]["status"] == "ok"]
        if not usable:
            continue
        row = usable[0]
        _, _, control, _ = long_panel.output_paths(Path(physical_folder), site, row["years"])
        require(long_panel.file_sha(control / "daily.npz") == row["physical_daily"], "physical data changed")
    return result


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=FOLDER")
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(16, 17), default=17)
    return parser.parse_args()


def main():
    args = options()
    psutil.Process().cpu_affinity([args.cpu])
    start, work = perf_counter(), process_time()
    import jax_orchidee

    method = long_panel.file_sha(Path(__file__))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    candidates = {}
    for item in args.candidate:
        name, separator, path = item.partition("=")
        require(
            separator and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) and name not in candidates and path,
            "candidate NAME=FOLDER",
        )
        candidates[name] = Path(path)
    result = analyze(candidates, args.physical)
    require(long_panel.file_sha(Path(__file__)) == method, "analysis source changed")
    result.update(
        cpu=args.cpu,
        method_sha256=method,
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        numpy=np.__version__,
        platform=platform.platform(),
        git=commit,
        environment={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        analysis_cpu_s=process_time() - work,
        analysis_wall_s=perf_counter() - start,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    long_panel.save_json(args.output / "run.json", result)
    long_panel.save_json(
        args.output / "complete.json", dict(run=long_panel.file_sha(args.output / "run.json"), group="train")
    )
    print("fixed", len(long_panel.SITES), "common", len(result["common_sites"]), result["common_sites"], flush=True)


if __name__ == "__main__":
    main()
