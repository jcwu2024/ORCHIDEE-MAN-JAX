"""Recheck frozen spatial forecasts and export site-level evidence without fitting."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import compact_package as package
from . import daily_assess, shared_assess, shared_data, shared_score
from .compact_run import OBS
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_water import scripts


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def authorized(group, freeze, names):
    if group != "test":
        verify(freeze is None, "freeze only for test")
        return {}
    verify(freeze is not None, "test requires freeze")
    plan = json.loads(freeze.read_bytes())
    verify(
        plan["selection"] == shared_data.SELECTION and plan["protocol"] == shared_assess.protocol(), "test plan changed"
    )
    registered, keys = plan["names"], plan["authorized"]
    verify(len(registered) == len(keys) and len(set(registered)) == len(registered), "invalid name mapping")
    verify(len({json.dumps(k, sort_keys=True) for k in keys}) == len(keys), "duplicate fingerprints")
    mapping = dict(zip(registered, keys, strict=True))
    for name in names:
        verify(
            name in mapping and plan["validation"][name]["candidate"] == mapping[name], "unauthorized candidate name"
        )
        shared_assess.guard(group, mapping[name], freeze)
    return mapping


def read_arrays(path, expected, clock):
    verify(digest(path) == expected, f"file hash: {path}")
    with np.load(path, allow_pickle=False) as z:
        verify(len(z.files) == len(set(z.files)) and {"obs", "clock"} <= set(z.files), "array members")
        obs, actual_clock = z["obs"], z["clock"]
    verify(obs.shape == (2190, 6) and np.isfinite(obs).all(), "observations")
    np.testing.assert_array_equal(actual_clock, clock)
    return obs


def report(folder, group, name, auth):
    complete = json.loads((folder / "complete.json").read_bytes())
    verify(complete["group"] == group, "report partition")
    raw = (folder / "run.json").read_bytes()
    verify(complete["run"] == sha(raw), "report hash")
    r = json.loads(raw)
    k = r["candidate"]
    if group == "test":
        verify(k == auth[name], "candidate fingerprint does not match authorized name")
    verify(k["protocol"] == shared_assess.protocol() and k["source"] == scripts(tuple(k["source"])), "evaluator source")
    verify(k["physics"] == r["physics"] and list(r["obs"]) == list(OBS), "candidate physics or variables")
    verify(r["roster"]["group"] == group and r["roster"]["selection"] == shared_data.SELECTION, "report cohort")
    verify([row["site"] for row in r["roster"]["rows"]] == list(r["sites"]), "report site order")
    verify(close(r["summary"], shared_score.summary(r["sites"])), "report summary")
    return r, sha(raw)


def physical_metadata(panel, row, physics):
    site = row["site"]
    case_file = panel / "cases" / site / "case.json"
    label_file = panel / "labels" / site / "run.json"
    case_raw, label_raw = case_file.read_bytes(), label_file.read_bytes()
    verify(sha(case_raw) == row["case"] and sha(label_raw) == row["report"], "physical provenance")
    case, label = json.loads(case_raw), json.loads(label_raw)
    origin, bundle = label["origin"], case["bundle"]
    verify(case["format"] == label["format"] == 1 and label["days"] == 2190, "physical format")
    verify(origin["mode"] == "control" and origin["case"] == row["case"], "physical origin")
    verify(all(origin[k] == case[k] for k in ("initial", "weather", "bundle")), "physical case mismatch")
    verify(
        bundle["site_code"] == site
        and bundle["physics"] == physics
        and bundle["panel_selection"] == shared_data.SELECTION,
        "physical bundle",
    )
    verify(
        label["source"] == scripts(package.SOURCES + ("compact_run",))
        and label["script"] == scripts(("daily_labels",)),
        "physical source",
    )
    verify(list(label["arms"]) == list(row["arms"]), "physical arm plan")
    start = bundle["start"]
    verify(start["year"] == 1963, "source calendar")
    clock = start["initial_clock"] + 48 * np.arange(1, 2191)
    return label, np.asarray(start["parameter_readback"]), clock


def arm_row(name, site, arm, entry, diag, score, formal=True):
    row = dict(candidate=name, site=site, arm=arm, status=entry["status"], reason=entry.get("reason", ""))
    if diag is None:
        return row
    all_period = diag["periods"]["all"]
    for key in ("physical_zeros", "predicted_zeros", "missed_zeros", "false_zeros"):
        row[key] = all_period[key]
    row["true_zeros"] = all_period["physical_zeros"] - all_period["missed_zeros"]
    row["closure_max_abs"] = max(abs(v) for v in entry["closure"].values())
    row["samples_cpu_s"] = sum(x["cpu_s"] for x in entry["samples"])
    row["samples_wall_s"] = sum(x["wall_s"] for x in entry["samples"])
    for var in OBS:
        m = all_period["metrics"][var]
        for key in ("physical", "predicted", "difference", "percent"):
            row[f"{var}_{key}"] = m[key]
        if score:
            row[f"{var}_trajectory"] = score["trajectory"][arm][var]
            if arm != "base" and arm in score.get("response", {}):
                row[f"{var}_response"] = score["response"][arm][var]
                for key, value in score["signals"][arm][var].items():
                    row[f"{var}_direction_{key}"] = value
    if score and formal:
        row.update(A=score["A"], D=score["D"], many_zero_days=score["many_zero_days"])
    return row


def run(args):
    source = digest(Path(__file__))
    start_cpu, start_wall = process_time(), perf_counter()
    psutil.Process().cpu_affinity([args.cpu])
    pairs = [x.split("=", 1) for x in args.candidate]
    verify(all(len(x) == 2 and all(x) for x in pairs), "candidate must be NAME=directory")
    names = [x[0] for x in pairs]
    verify(len(set(names)) == len(names), "duplicate candidate name")
    auth = authorized(args.group, args.freeze, names)
    folders = {name: Path(path) for name, path in pairs}
    reports, hashes = {}, {}
    for name, folder in folders.items():
        reports[name], hashes[name] = report(folder, args.group, name, auth)
        verify(reports[name]["freeze"] == (digest(args.freeze) if args.freeze else None), "report freeze mismatch")
    first = reports[names[0]]
    verify(
        all(r["roster"] == first["roster"] and r["physics"] == first["physics"] for r in reports.values()),
        "candidate cohort mismatch",
    )
    cohort = shared_data.roster(args.panel, args.group, first["roster"]["prefix"])
    verify(cohort == first["roster"], "physical cohort changed")
    training = {}
    for r in reports.values():
        folder = Path(r["fit_path"])
        fit_meta = json.loads((folder / "run.json").read_bytes())
        prefix = fit_meta["roster"]["prefix"]
        if prefix not in training:
            training[prefix] = (
                cohort
                if args.group == "train" and prefix == cohort["prefix"]
                else shared_data.roster(args.panel, "train", prefix)
            )
        ck = r["candidate"]["fit"]
        verify(shared_assess.provenance(folder, ck["step"], training[prefix]) == ck, "training provenance")
        item = fit_meta["checkpoints"][str(ck["step"])]
        verify(digest(folder / item["file"]) == ck["weights"], "checkpoint hash")
    rows, scores = [], {name: {} for name in names}
    for r in cohort["rows"]:
        site = r["site"]
        if r["status"] != "admitted":
            for name in names:
                entry = reports[name]["sites"][site]
                verify(
                    entry["status"] == "physical_" + r["status"] and entry["reason"] == r["reason"], "physical status"
                )
                rows.append(arm_row(name, site, "", entry, None, None))
            continue
        label, params, clock = physical_metadata(args.panel, r, first["physics"])
        physical, predicted = {}, {name: {} for name in names}
        diags = {name: {} for name in names}
        for arm, expected in r["arms"].items():
            actual = params * np.asarray(ARMS[arm])
            np.testing.assert_array_equal(label["arms"][arm]["parameters"], actual)
            verify(label["arms"][arm]["sha"] == expected, "physical arm digest")
            physical[arm] = read_arrays(args.panel / "labels" / site / (arm + ".npz"), expected, clock)
            for name in names:
                entry = reports[name]["sites"][site]["arms"][arm]
                if entry["status"] != "ok":
                    continue
                np.testing.assert_array_equal(entry["parameters"], actual)
                folder = folders[name] / site
                pred = read_arrays(folder / (arm + ".npz"), entry["daily"], clock)
                verify(digest(folder / (arm + "-end.npz")) == entry["final"], "forecast end digest")
                diag = daily_assess.scores(physical[arm], pred, (1095,))
                verify(close(diag, entry["diagnostics"]), "forecast diagnostics mismatch")
                predicted[name][arm], diags[name][arm] = pred, diag
        for name in names:
            entry = reports[name]["sites"][site]
            verify(list(entry["arms"]) == list(r["arms"]), "forecast arm plan")
            complete = len(predicted[name]) == len(r["arms"])
            verify(entry["status"] == ("ok" if complete else "model_failed"), "forecast status")
            score = shared_score.score(physical, predicted[name]) if complete else None
            if complete:
                verify(close(score, entry["score"]), "spatial score mismatch")
                scores[name][site] = score
            # Partial-site arm metrics remain useful, but their A/D are not
            # the predeclared full-arm statistics and must never be reported.
            partial = None
            if not complete and "base" in predicted[name]:
                subset = {arm: physical[arm] for arm in predicted[name]}
                if len(subset) > 1:
                    partial = shared_score.score(subset, predicted[name])
                else:
                    base = shared_score.periods(physical["base"])
                    pred = shared_score.periods(predicted[name]["base"])
                    scales = np.maximum([shared_score.rms(v) for v in base], shared_score.FLOOR)
                    partial = dict(
                        trajectory={
                            "base": {
                                var: float(shared_score.rms(pred[j] - base[j]) / scales[j]) for j, var in enumerate(OBS)
                            }
                        }
                    )
            elif not complete and predicted[name]:
                base = shared_score.periods(physical["base"])
                scales = np.maximum([shared_score.rms(v) for v in base], shared_score.FLOOR)
                partial = dict(trajectory={})
                for arm, values in predicted[name].items():
                    reference, pred = shared_score.periods(physical[arm]), shared_score.periods(values)
                    partial["trajectory"][arm] = {
                        var: float(shared_score.rms(pred[j] - reference[j]) / scales[j]) for j, var in enumerate(OBS)
                    }
            for arm in r["arms"]:
                rows.append(
                    arm_row(name, site, arm, entry["arms"][arm], diags[name].get(arm), score or partial, complete)
                )
    common = set.intersection(*(set(x) for x in scores.values()))
    result = dict(
        format=1,
        group=args.group,
        selection=shared_data.SELECTION,
        planned=len(cohort["rows"]),
        candidate_reports=hashes,
        candidate_fingerprints={n: reports[n]["candidate"] for n in names},
        freeze_sha256=digest(args.freeze) if args.freeze else None,
        candidate_summary={n: shared_score.summary(reports[n]["sites"]) for n in names},
        common_sites=[r["site"] for r in cohort["rows"] if r["site"] in common],
        common={
            n: shared_score.summary({s: dict(status="ok", score=scores[n][s]) for s in scores[n] if s in common})
            for n in names
        },
        stored_cost={n: {k: reports[n].get(k) for k in ("cpu_s", "wall_s", "peak_mib")} for n in names},
        max_abs_closure={
            n: max((r["closure_max_abs"] for r in rows if r["candidate"] == n and "closure_max_abs" in r), default=None)
            for n in names
        },
        cpu_s=process_time() - start_cpu,
        wall_s=perf_counter() - start_wall,
        peak_mib=psutil.Process().memory_info().peak_wset / 2**20,
    )
    verify(source == digest(Path(__file__)), "evidence reader changed")
    result.update(source=source, python=sys.executable, numpy=np.__version__, command=sys.argv, cpu=args.cpu)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (args.output / "sites.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    receipt = dict(
        group=args.group, summary=digest(args.output / "summary.json"), sites=digest(args.output / "sites.csv")
    )
    (args.output / "complete.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(
        json.dumps(
            dict(planned=result["planned"], common=len(common), cpu_s=result["cpu_s"], peak_mib=result["peak_mib"])
        )
    )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", action="append", required=True, help="NAME=directory; repeat for each candidate")
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--group", choices=("train", "validation", "test"), required=True)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cpu", type=int, default=22)
    return p.parse_args()


if __name__ == "__main__":
    run(options())
