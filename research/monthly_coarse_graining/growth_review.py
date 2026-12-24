"""Read sealed D3 and D4 outputs, audit the denominators and publish equal-station comparisons."""

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import growth_eval as ge
from . import growth_score as score
from . import growth_timing as timing
from . import large_run as d3
from .delivery_capture import sha, verify

ANNUAL_PIN = "a0067ce2be211258dfeb9e9cfc3939cc1a6321249c41e09321ad48934ed765a7"
SOURCES = (*ge.SOURCES, "growth_score", "growth_timing", "growth_review")
MODES = ge.ev.score.MODES
D3 = "d3"
FINAL = "complete"


def table(path, rows):
    verify(len(rows), "empty table: " + path.name)
    keys = tuple(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, keys, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(rows=len(rows), sha256=sha(path.read_bytes()))


def inventory(root):
    """Get pins only. The reader separately checks origin, models, trajectories and scores."""
    result = dict(d3=ge.plan.D3, fit={}, train={}, cross={})
    for label in ge.LABELS:
        if label in ge.NEW:
            model = label.removesuffix("-18")
            result["fit"][label] = ge.run.sealed(root, model, "fit", ge.cont.SOURCES)[2]
            result["train"][label] = ge.run.sealed(root, label, "train-eval", ge.SOURCES)[2]
        result["cross"][label] = ge.run.sealed(root, label, "cross", ge.SOURCES)[2]
    return result


def histories(root, labels, roster, manifest, pins, tables):
    """Independently rebuild each pass, including interrupted five-arm cycles at pass nine."""
    actual = []
    fits = {}
    for arch in ge.OLD:
        old = manifest["models"]["P3-" + arch]["training"]["joint"]
        folder, r, pin = ge.ev.fit.stage_record(root, "P3", arch, "joint", old["report"])
        verify(pin == old["final"]["report"] and r["last"]["network"] == old["final"]["weights"], "frozen weights")
        history = ge.ck.history(folder, ge.cont.OFFSET, old["history"])
        ge.train.validate(history, roster, "joint")
        fits[arch] = old["final"]
        for item in ge.train.curve(history, 78, "joint"):
            tables["training_curve"].append(dict(model=arch, **item))
        if arch not in ge.plan.MODELS or arch + "-18" not in labels:
            continue
        label = arch + "-18"
        digest = pins["fit"][label]
        path, r, _ = ge.run.sealed(root, arch, "fit", ge.cont.SOURCES, digest)
        _, _, data, stamp = ge.end_weights(root, label, digest)
        verify(data == roster, "D4 roster")
        fits[label] = stamp
        trained = ge.ck.history(path, ge.cont.OFFSET, r["last"]["history"])
        ge.check_extension(trained, data)
        for item in ge.train.curve(trained, 78, "joint"):
            item["cycle"] += ge.plan.PASSES
            tables["training_curve"].append(dict(model=arch, **item))
        actual.append([(v["key"], v["days"]) for v in trained])
        tables["continued"].append(dict(
            model=arch, parameters=r["parameters"], report=digest, weights=stamp["weights"], adam=stamp["adam"],
            prior_weights=old["final"]["weights"], prior_step=old["final"]["step"], global_step=r["global_step"],
            updates=r["completed"], years=r["trained_years"], peak_mib=r["peak_mib"], wall_s=r["wall_s"], cpu_s=r["cpu_s"],
            max_daily_closure=max(z["summary"][7] for z in trained), schedule=stamp["schedule"],
            read_s=sum(z["read"]["wall_s"] for z in trained), compute_s=sum(z["compute"]["wall_s"] for z in trained),
            long_median_s=float(np.median([z["wall_s"] for z in trained if z["days"] == 35 * 365])),
            short_median_s=float(np.median([z["wall_s"] for z in trained if z["days"] == 6 * 365])),
        ))
    if actual:
        verify(len(actual) == 2 and actual[0] == actual[1], "different actual continuation schedules")
    return fits


def training(root, label, fit, roster, manifest, pins):
    if label in ge.NEW:
        folder, r, pin = ge.run.sealed(root, label, "train-eval", ge.SOURCES, pins["train"][label])
    else:
        digest = manifest["models"]["P3-" + label]["evaluation"]["report"]
        folder, r, pin = d3.read(root, "P3", label, "eval", ge.ev.SOURCES, pin=digest)
    verify(
        r["fit"] == fit and r["evaluation"] == ge.ev.contract()
        and tuple(r["trained"]) == tuple(r["sites"]) == tuple(roster) and r["roster"] == roster
        and tuple(r["response_sites"]) == ge.ev.ref.SITES,
        "training evaluation agreement",
    )
    series = {s: ge.audit.read_site(folder / s, s, roster[s], r["sites"][s]) for s in roster}
    return series, pin


def development(root, label, fit, roster, refs, pins):
    folder, r, pin = ge.run.sealed(root, label, "cross", ge.SOURCES, pins["cross"][label])
    verify(
        r["fit"] == fit and r["evaluation"] == ge.ev.contract() and not r["response_sites"]
        and r["roster"] == roster and tuple(r["trained"]) == tuple(roster)
        and r["references"] == refs and tuple(r["sites"]) == tuple(refs)
        and r["physical_contract"] == ge.dev.contract() and r["physical_source"] == ge.dev.source_stamp(),
        "cross-site evaluation agreement",
    )
    output = {}
    for site, spec in refs.items():
        if spec["status"] != "ok":
            verify(r["sites"][site] is None and not (folder / site).exists(), "failed development reference was scored")
            output[site] = None
            continue
        output[site] = ge.read_cross(folder / site, site, spec, r["sites"][site])
        if label == ge.OLD[0]:
            case, z = ge.dev.load(root / ge.dev.OUT, site)
            np.testing.assert_array_equal(output[site]["target"], ge.core.annual(z["obs"]))
            np.testing.assert_array_equal(output[site]["params"], case.params)
            np.testing.assert_array_equal(output[site]["arjv"], case.site.arjv)
            del case, z
    return output, pin


def audit_targets(records, labels, sites):
    for s in sites:
        expected = records[labels[0]][s]
        for label in labels[1:]:
            row = records[label][s]
            verify((row is None) == (expected is None), "inconsistent reference eligibility")
            if row is None:
                continue
            for k in ("params", "arjv", "physical"):
                verify(row[k] == expected[k], "different reference " + s + " " + k)
            np.testing.assert_array_equal(row["target"], expected["target"])


def response_tables(records, tables):
    for model, data in records.items():
        for mode in MODES:
            sample = []
            for site in ge.ev.ref.SITES:
                info = data[site]["modes"][mode]
                r = info["response"]
                sample.append(r)
                row = dict(model=model, mode=mode, site=site)
                record = dict(
                    **row, status="ok" if r else "failed",
                    rejected=",".join(k for k in ge.ev.ref.ARMS if info["calls"][k]["status"] != "ok"),
                )
                if r:
                    score_row = r["score"]
                    record.update(A=score_row["A"], D=score_row["D"])
                    for item in r["choices"]:
                        tables["choices"].append(dict(**row, **item))
                    for item in r["terms"]:
                        tables["response_terms"].append(dict(**row, **item))
                    for arm, signals in score_row["signals"].items():
                        for name, values in signals.items():
                            err = abs(values["predicted"] - values["physical"])
                            tables["signals"].append(dict(
                                **row, arm=arm, variable=name, **values, delta_abs_error=err,
                                magnitude_ratio=abs(values["predicted"] / values["physical"]) if values["informative"] else None,
                            ))
                tables["response_stations"].append(record)
            for method in ("own", "shared"):
                counts = ge.ev.score.choice_counts(sample, method)
                for target in ("nominal", "changed"):
                    row = {k: counts[k] for k in ("attempted", "complete", "informative", "same_sign", "A", "D")}
                    group = counts[target]
                    row.update({k: group[k] for k in ("n", "ties", "correct", "wrong")})
                    for portion in ("fit", "future"):
                        row.update({portion + "_" + k: v for k, v in group[portion].items()})
                    tables["response"].append(dict(model=model, mode=mode, method=method, target=target, **row))


def series_tables(records, labels, sites, group, mode, refs, tables):
    """Keep the physical failures in the roster even when no model call is possible."""
    rows, pairs = {}, {}
    for label in labels:
        rows[label], pairs[label] = {}, {}
        for site in sites:
            src = records[label][site]
            common = dict(group=group, mode=mode, model=label, site=site)
            if src is None:
                spec = refs[site]
                verify(spec["status"] == "failed", "unexplained missing reference")
                tables["coverage"].append(dict(
                    **common, status="reference_failed", phase=spec["phase"], reason=spec["reason"],
                    last_physical_clock=spec["last_integrated_clock"],
                ))
                continue
            call = src["modes"][mode]["calls"]["full"]
            why = {k: call.get(k) for k in (
                "status", "phase", "reason", "first_failure_clock", "first_invalid_carbon_clock",
                "first_invalid_carbon_gpp", "carbon_valid_prefix_days", "last_clock", "negative_days",
            )}
            tables["coverage"].append(dict(
                **common, **why, entrance_gap=src["entrance_max_abs"],
                closure=max(call["closure"].values()) if call["status"] == "ok" else None,
                hot_call_s=call["call"]["wall_s"] if call["call"] else None,
            ))
            x, water = src["series"][mode]
            if x is None:
                verify(call["status"] == "failed", "missing accepted trajectory")
                continue
            y = src["target"]
            item = score.metrics(x, y, water)
            prior = src["modes"][mode].get("outcome")
            if prior is not None:
                for period, vals in prior.items():
                    for name in set(vals).intersection(item[period]):
                        np.testing.assert_allclose(item[period][name], vals[name], rtol=1e-12, atol=1e-10)
            rows[label][site] = item
            pairs[label][site] = x, y
            for period, vals in item.items():
                tables["site_scores"].append(dict(**common, period=period, **vals))
    return rows, pairs


def summarize(records, labels, group, sites, refs, legacy, tables):
    source = records[labels[0]]
    count = sum(source[s] is not None for s in sites)
    for mode in MODES:
        data, arrays = series_tables(records, labels, sites, group, mode, refs, tables)
        all_sites = score.selected(data, labels, sites)
        for model in labels:
            mine = score.selected(data, [model], sites)
            panels = dict(own=mine, common=all_sites)
            if group == "long" and model == "m96":
                panels["original_four"] = tuple(legacy[mode])
            for panel, population in panels.items():
                info = dict(group=group, mode=mode, panel=panel, model=model)
                verify(set(population) <= set(mine), "missing common-site measurement")
                proof = dict(total=len(sites), reference=count, failed=count - len(mine), ok=len(mine), n=len(population))
                for period in score.WINDOWS:
                    tables["averages"].append(dict(
                        **info, **proof, period=period, **score.summary(data[model], population, period),
                    ))
                if panel == "own":
                    continue
                tables["membership"].extend(dict(**info, site=s) for s in population)
                tables["annual"].extend(dict(**info, **r) for r in score.trajectory(arrays[model], population))
                diagnostics, counts = timing.diagnose_panel(arrays[model], population, info)
                tables["timing"].extend(diagnostics)
                tables["drift"].extend(counts)
        for before, after in score.PAIRS:
            if not {before, after} <= set(labels):
                continue
            ident = dict(group=group, mode=mode, before=before, after=after)
            coverage = score.cover(source, sites, data[before], data[after])
            own = score.selected(data, [before, after], sites)
            verify(len(own) == coverage["paired"], "pair count")
            for panel, population in (("paired", own), ("common", all_sites)):
                for period in score.WINDOWS:
                    for metric in score.OBJECTIVES:
                        result = score.paired(data[before], data[after], population, period, metric, coverage["lost"])
                        tables["comparisons"].append(dict(
                            **ident, panel=panel, **coverage, period=period, metric=metric, **result,
                        ))


def run(root, folder, pins=None):
    import jax_orchidee

    start = perf_counter(), process_time()
    verify(Path(jax_orchidee.__file__).resolve().parents[1] == ge.plan.HERE.parents[1], "checkout")
    if pins is not None:
        verify(pins == inventory(root), "changed D4 receipts")
    labels = ge.OLD if pins is None else ge.LABELS
    manifest = ge.plan.manifest()
    source = d3.scripts(SOURCES)
    annual = json.loads(ge.store.origin.verified(ge.plan.HERE / "LARGE_ANNUAL_MANIFEST.json", ANNUAL_PIN))
    roster = ge.ev.data.Dataset(root, "P3", manifest["release"]).roster
    groups = {k: tuple(s for s, v in roster.items() if v["last"] == y) for k, y in (("long", 1995), ("short", 1966))}
    verify(
        tuple(annual["eligible"]) == groups["long"] and len(groups["long"]) == 74 and len(groups["short"]) == 4
        and annual["source"] == ge.plan.D3 and set(roster).isdisjoint(ge.dev.ORDER),
        "training-side population",
    )
    legacy = annual["common"]
    tables = defaultdict(list)
    fits = histories(root, labels, roster, manifest, pins, tables)
    records, reports = {}, {}
    for label in labels:
        series, digest = training(root, label, fits[label], roster, manifest, pins)
        records[label], reports[label] = series, digest
        print("verified", label, len(series), digest, flush=True)
    audit_targets(records, labels, roster)
    response_tables(records, tables)
    for name, sites in groups.items():
        summarize(records, labels, name, sites, {}, legacy, tables)
    dev = None
    if pins is not None:
        dev = ge.dev_roster(root)
        records = {k: development(root, k, fits[k], roster, dev, pins)[0] for k in labels}
        audit_targets(records, labels, ge.dev.ORDER)
        summarize(records, labels, "dev", ge.dev.ORDER, dev, legacy, tables)
    verify(source == d3.scripts(SOURCES), "review source changed")
    verify(
        all(r["n"] == (66 if r["mode"] == "strict" else 74) for r in tables["drift"] if r["panel"] == "original_four"),
        "D3 comparison population",
    )
    folder.mkdir(parents=True, exist_ok=False)
    files = {name: table(folder / (name + ".tsv"), rows) for name, rows in tables.items()}
    r = dict(
        phase=D3 if pins is None else FINAL, git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        module=jax_orchidee.__file__, executable=sys.executable, argv=sys.argv, sources=source, contract=ge.run.contract(root),
        annual=ANNUAL_PIN, training_evaluations=reports, extension=pins, endpoints=fits, development=dev,
        selection=groups, files=files, **ge.store.elapsed(start),
    )
    return ge.store.seal(folder, r)


if __name__ == "__main__":
    import psutil

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--d3", action="store_true", help="original endpoints only, without reading the D4 experiments")
    mode.add_argument("--pins", type=Path, help="locked D4 continuation, development and training-site receipts")
    args = p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    print("report", run(args.root, args.output, json.loads(args.pins.read_bytes()) if args.pins else None), flush=True)
