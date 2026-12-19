"""Read and compare complete annual native return receipts with archived compact targets."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .compact_audit import npz, read_json, sha
from .compact_score import metrics
from .delivery_capture import verify
from .fit_horizon import write
from .native_return import CASES, FIELDS, OBS, PARAMS, compare_daily, reference_year, sources

MONTH_LENGTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def observations(daily):
    """Same 26 values per no-leap year as daily_inverse.observe."""
    verify(daily.shape[1:] == (6,) and len(daily) > 0 and len(daily) % 365 == 0, "calendar")
    a = daily.reshape(-1, 365, 6)
    flux = np.stack((a[:, :, 0], a[:, :, 4] + a[:, :, 5]), axis=2)
    monthly = np.add.reduceat(flux, np.r_[0, MONTH_LENGTHS.cumsum()[:-1]], axis=1) / MONTH_LENGTHS[None, :, None]
    return np.c_[monthly[:, :, 0], monthly[:, :, 1], a[:, -1, 2:4]].ravel()


def score(candidate, truth, clean, sigma):
    n_fit = min(len(candidate), 1095)
    n_obs = n_fit // 365 * 26
    r = (observations(candidate[:n_fit]) - clean[:n_obs]) / sigma[:n_obs]
    return dict(
        calibration_days=n_fit,
        calibration_objective=float(r @ r / 2),
        calibration_rms_in_sigma=float(np.sqrt(np.mean(r**2))),
        calibration=metrics(truth[:n_fit], candidate[:n_fit]),
        later=metrics(truth[n_fit:], candidate[n_fit:]) if len(candidate) > n_fit else None,
    )


def compact_fields(data):
    return np.column_stack(
        (
            data["obs"],
            data["carbon.live_carbon"],
            np.zeros(len(data["obs"])),
            data["carbon.death"],
            data["carbon.turnover"],
        )
    )


def run(args):
    output = args.output
    source, bundle, manifest, fit, fitted, deck, params = sources(args.root, args.site)
    inverse = source / "compact_20261219/daily/inverse/joint/Y3-s17-v2" / args.site
    targets = source / "compact_20261219/daily/long" / args.site
    labels = read_json(targets / "run.json", fitted["reference"]["report"])
    baseline = npz(targets / "base.npz", labels["arms"]["base"]["sha"])
    truth = npz(targets / (fitted["arm"] + ".npz"), fitted["reference"]["daily"])
    replay = npz(inverse / (CASES[args.site] + ".npz"), fitted["archive"])
    for item in (baseline, truth, replay):
        np.testing.assert_array_equal(item["clock"], replay["clock"])
    clean, sigma = np.array(fitted["observations"]), np.array(fitted["sigma"])
    np.testing.assert_allclose(observations(truth["obs"][:1095]), clean, rtol=0, atol=1e-12)
    original = read_json(args.run / "run.json")
    verify(
        original["manifest"] == manifest
        and original["inverse"] == sha(inverse / "run.json")
        and original["inverse_archive"] == fitted["archive"]
        and original["contract"]["bundle"] == sha(bundle / "manifest.json")
        and original["case"] == CASES[args.site],
        "return lineage",
    )
    np.testing.assert_array_equal(original["contract"]["params"], params)
    start_year = manifest["start"]["year"]
    start_clock = manifest["start"]["initial_clock"]
    previous = manifest["start"]["checkpoint_sha256"]
    previous_state = None
    base_previous = previous
    base_state = None
    raw_rows, baseline_rows, annual = [], [], []
    for key, expected in original["years"].items():
        year = int(key)
        offset = len(raw_rows) * 365
        verify(year == start_year + len(raw_rows), "consecutive return years")
        folder = args.run / key
        receipt = read_json(folder / "year.json", expected)
        verify(
            receipt["year"] == year
            and receipt["days"] == 365
            and receipt["previous_sha256"] == previous
            and receipt["initial_clock"] == start_clock + offset * 48
            and receipt["last_clock"] == receipt["initial_clock"] + 365 * 48,
            "native restart chain",
        )
        if previous_state is not None:
            verify(receipt["start_state"] == previous_state, "native restart digest chain")
        previous, previous_state = receipt["restart_sha256"], receipt["last_state"]
        verify(
            sha(folder / "final.pkl") == previous
            and sha(folder / "days.jsonl") == receipt["daily_sha256"]
            and (folder / "used_run.def").read_bytes() == deck,
            "native files",
        )
        for name in ("before_first_day", "after_first_day", "later_parameters"):
            np.testing.assert_array_equal([receipt[name][k] for k in PARAMS], params)
            verify(receipt[name]["ARJV"] == original["contract"]["arjv"], "ARJV")
        rows = [json.loads(x) for x in (folder / "days.jsonl").read_text(encoding="utf8").splitlines()]
        np.testing.assert_array_equal([r["clock"] for r in rows], replay["clock"][offset : offset + 365])
        np.testing.assert_array_equal([r["day"] for r in rows], np.arange(1, 366))
        native = np.array([[r[k] for k in FIELDS] for r in rows])
        ctrl_receipt, ctrl, ctrl_path = reference_year(source, args.site, year)
        verify(ctrl_receipt["previous_sha256"] == base_previous, "baseline predecessor")
        if base_state is not None:
            verify(ctrl_receipt["start_state"] == base_state, "baseline predecessor state")
        else:
            verify(receipt["start_state"] == ctrl_receipt["start_state"], "common start")
        base_previous, base_state = ctrl_receipt["restart_sha256"], ctrl_receipt["last_state"]
        verify(sha(ctrl_path / "final.pkl") == base_previous, "baseline restart file")
        for k in ("co2", "forcing_sha256", "first_forcing", "arjv"):
            verify(receipt[k] == ctrl_receipt[k], ("same input", k))
        raw_rows.append(native)
        baseline_rows.append(ctrl)
        annual.append(
            dict(
                year=year,
                candidate=compare_daily(
                    replay["obs"][offset : offset + 365], native[:, :6], year, receipt["initial_clock"]
                ),
                baseline=compare_daily(
                    compact_fields(baseline)[offset : offset + 365], ctrl, year, receipt["initial_clock"]
                ),
                return_receipt=expected,
                baseline_receipt=sha(ctrl_path / "year.json"),
            )
        )
    verify(raw_rows, "no completed annual receipt")
    actual = np.concatenate(raw_rows)
    native_base = np.concatenate(baseline_rows)
    n = len(actual)
    verify(n <= 2190 and (args.partial or original["complete"] and n == 2190), "incomplete run")
    comparison = compare_daily(replay["obs"][:n], actual[:, :6], start_year, start_clock)
    report = dict(
        command=sys.argv,
        python=sys.executable,
        numpy=np.__version__,
        audit_source=sha(Path(__file__)),
        runner_source=original["scripts"]["native_return"],
        run_sha256=sha(args.run / "run.json"),
        days=n,
        first_year=start_year,
        source_fit=sha(inverse / "run.json"),
        compact_replay=fitted["archive"],
        clean_target=fitted["reference"],
        baseline_target=labels["arms"]["base"]["sha"],
        params=params.tolist(),
        arjv=original["contract"]["arjv"],
        compact_native_return=comparison,
        compact_native_baseline=compare_daily(compact_fields(baseline)[:n], native_base, start_year, start_clock),
        annual=annual,
        scores={
            "native_return": score(actual[:, :6], truth["obs"][:n], clean, sigma),
            "native_baseline": score(native_base[:, :6], truth["obs"][:n], clean, sigma),
            "compact_return": score(replay["obs"][:n], truth["obs"][:n], clean, sigma),
            "compact_baseline": score(baseline["obs"][:n], truth["obs"][:n], clean, sigma),
        },
        original_compact_scores=dict(baseline=fitted["baseline_physical"], fitted=fitted["fitted_physical"]),
    )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "daily.npz"
    np.savez_compressed(
        path,
        clock=replay["clock"][:n],
        native_return=actual,
        native_baseline=native_base,
        compact_return=replay["obs"][:n],
        compact_baseline=compact_fields(baseline)[:n],
        clean_target=compact_fields(truth)[:n],
    )
    report["daily"] = sha(path)
    report["columns"] = dict(native=FIELDS, compact_return=OBS, compact_full=FIELDS)
    write(output / "report.json", report)
    print(
        args.site,
        n,
        comparison["pass_gate"],
        comparison["first_above_atol"],
        report["scores"]["native_baseline"]["calibration_objective"],
        report["scores"]["native_return"]["calibration_objective"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--site", choices=CASES, required=True)
    parser.add_argument("--partial", action="store_true")
    run(parser.parse_args())
