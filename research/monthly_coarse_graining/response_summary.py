"""Recheck the first response-pair study. Only training and development files are in scope."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import (
    checked_fit,
    long_analyze,
    pilot_review,
    projection_review,
    shared_assess,
    shared_data,
    shared_score,
    signed_audit,
    spatial_evidence,
)
from . import (
    response_pair as study,
)
from . import (
    response_review as training,
)
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

MODEL = "checked_control"
GROUPS = ("train", "validation")
SOURCES = tuple(
    dict.fromkeys(study.SOURCES + signed_audit.SOURCES + pilot_review.SOURCES + ("response_review", "response_summary"))
)


def metrics(score):
    """Mean over the same six normalized channel errors for the base arm alone."""
    base = score["trajectory"]["base"]
    verify(set(base) == set(study.OBS), "complete base channels")
    return dict(A=score["A"], D=score["D"], A0=float(np.mean(list(base.values()))))


def subset(rows):
    scores = {s: row["score"] for s, row in rows.items() if row["status"] == "ok"}
    data = {s: metrics(score) for s, score in scores.items()}
    fields = {}
    for k in ("A", "D", "A0"):
        fields[k] = projection_review.statistics({s: values[k] for s, values in data.items()})
    return dict(sites=data, metrics=fields, directions=shared_score.summarize(scores)["directions"] if scores else {})


def difference(values, left, right):
    """Negative differences favor the additional response term. Leave out one site at a time."""
    sites = sorted(set(values[left]) & set(values[right]))
    data = {s: float(values[right][s] - values[left][s]) for s in sites}
    omit = {}
    if len(sites) > 1:
        omit = {s: float(np.mean([d for other, d in data.items() if s != other])) for s in sites}
    return dict(
        statistics=projection_review.statistics(data),
        by_site=data,
        leave_out=omit,
        improved=sum(x < 0 for x in data.values()),
        worsened=sum(x > 0 for x in data.values()),
        ties=sum(x == 0 for x in data.values()),
    )


def compare(reports):
    """Keep the full, three-model and direct two-model denominators separate."""
    zero, delta = study.MODES
    base = reports[zero]
    valid = {}
    for name, report in reports.items():
        verify(report["roster"] == base["roster"] and set(report["sites"]) == set(base["sites"]), "matched roster")
        valid[name] = {s for s, r in report["sites"].items() if r["status"] == "ok"}
    common = sorted(valid[zero] & valid[delta])
    all_models = sorted(set.intersection(*valid.values()))
    available = {k: subset(v["sites"]) for k, v in reports.items()}

    def select(sites, names):
        return {k: subset({s: reports[k]["sites"][s] for s in sites}) for k in names}

    both = select(common, (zero, delta))
    contrasts = {}
    for k in ("A", "D", "A0"):
        values = {n: {s: both[n]["sites"][s][k] for s in common} for n in (zero, delta)}
        contrasts[k] = difference(values, zero, delta)
    by_channel = {}
    for channel in study.OBS:
        changes = {}
        for key in ("response", "trajectory", "base"):

            def channel_metric(score, key=key, channel=channel):
                if key == "base":
                    return score["trajectory"]["base"][channel]
                return float(np.mean([arm[channel] for arm in score[key].values()]))

            x = {n: {s: channel_metric(reports[n]["sites"][s]["score"]) for s in common} for n in (zero, delta)}
            changes[key] = dict(values=x, change=difference(x, zero, delta))
        flips = []
        for s in common:
            a, b = [reports[n]["sites"][s]["score"]["signals"] for n in (zero, delta)]
            verify(a.keys() == b.keys(), "same parameter shifts")
            for arm in a:
                i, j = a[arm][channel], b[arm][channel]
                verify(all(i[key] == j[key] for key in ("physical", "threshold", "informative")), "physical signals")
                if i["informative"] and i["same_direction"] != j["same_direction"]:
                    flips.append(
                        dict(
                            site=s,
                            arm=arm,
                            corrected=j["same_direction"],
                            physical=i["physical"],
                            before=i["predicted"],
                            after=j["predicted"],
                        )
                    )
        by_channel[channel] = dict(**changes, informative_flips=flips)
    conditions = dict(
        complete_preserved=bool(common) and valid[zero].issubset(valid[delta]),
        D_decreased=bool(common) and contrasts["D"]["statistics"]["mean"] < 0,
        majority=contrasts["D"]["improved"] > len(common) / 2,
        A_preserved=bool(common) and contrasts["A"]["statistics"]["mean"] <= 0,
        A0_preserved=bool(common) and contrasts["A0"]["statistics"]["mean"] <= 0,
    )
    return dict(
        scheduled=len(base["sites"]),
        available=available,
        common_all=select(all_models, reports),
        common_pair=both,
        paired_sites=common,
        loss_of_sites=sorted(valid[zero] - valid[delta]),
        contrast=contrasts,
        by_channel=by_channel,
        conditions=conditions,
    )


def run_info(folder):
    raw = (folder / "run.json").read_bytes()
    digest = sha(raw)
    verify(json.loads((folder / "complete.json").read_bytes())["run"] == digest, "unverified assessment")
    return json.loads(raw), digest


def execution(sites):
    rows = [x for r in sites.values() for x in r.get("arms", {}).values()]
    ok = [x for x in rows if x["status"] == "ok"]
    # Time spent in compiled simulations only. Cold compilation, reading, checking and writing are charged separately.
    seconds = [e["timing"]["cpu_s"] if "timing" in e else sum(t["cpu_s"] for t in e["samples"]) for e in ok]
    closure = {k: max((r["closure"][k] for r in ok), default=None) for k in ("live_gC", "npp_gC")}
    if ok:
        verify(max(closure.values()) < 1e-8, "daily carbon tolerance")
    return dict(
        success=len(ok),
        attempted=len(rows),
        max_closure=closure,
        total_cpu_s=sum(seconds),
        cpu_s_per_six_year_run=float(np.mean(seconds)) if seconds else None,
        median_six_year_cpu_s=float(np.median(seconds)) if seconds else None,
        failed=[
            dict(site=s, arm=a, reason=x["reason"])
            for s, row in sites.items()
            for a, x in row.get("arms", {}).items()
            if x["status"] == "failed"
        ],
    )


def assessment(panel, folder, name, candidate, pilot):
    """Restore scores from unmodified strict and signed arrays at the frozen final checkpoint."""
    strict, signed = {}, {}
    signed_path = folder / "signed_audit" / name
    report, digest = run_info(signed_path)
    source = scripts(signed_audit.SOURCES)
    verify(
        report["strict_candidate"] == candidate
        and report["signed_candidate"]
        == shared_assess.fingerprint("signed_rooted", candidate["fit"], study.PHYSICS, source)
        and report["source"] == source
        and report["tolerance"] == signed_audit.ATOL
        and report["physics"] == study.PHYSICS
        and set(report["groups"]) == set(GROUPS)
        and report["preflight"]["preflight"] == checked_fit.PHYSICAL_DRAW
        and report["preflight"]["draw"] == spatial_evidence.digest(pilot / "process_control" / "draw.npz"),
        "signed training and development assessment",
    )
    for group in GROUPS:
        path = folder / group / name
        original = projection_review.evaluate(panel, path, group, candidate)
        raw, raw_sha = run_info(path)
        alt = report["groups"][group]
        verify(
            raw_sha == original["report_sha256"] == alt["strict_report"]
            and original["roster"] == alt["roster"]
            and alt["strict_summary"] == original["summary"]
            and alt["comparison"] == signed_audit.comparison_summary(alt["sites"]),
            "audit linkage and complete arm comparisons",
        )
        rows = {
            entry["site"]: projection_review.evaluate_site(
                panel, signed_path / group, entry, alt["sites"][entry["site"]], study.PHYSICS, group
            )
            for entry in alt["roster"]["rows"]
        }
        verify(
            spatial_evidence.close(shared_score.summary(rows), alt["summary"])
            and spatial_evidence.close(projection_review.summarize_base(rows), alt["base_summary"]),
            "signed score readback",
        )
        original["execution"] = execution(raw["sites"])
        strict[group] = original
        signed[group] = dict(
            report_sha256=digest,
            roster=alt["roster"],
            sites=rows,
            summary=alt["summary"],
            base_summary=alt["base_summary"],
            comparison=alt["comparison"],
            execution=execution(alt["sites"]),
        )
    return strict, signed, {k: report[k] for k in training.COST}


def collect_long(folders, physical, train):
    records = long_analyze.analyze(folders, physical)
    stats = {}
    for name, row in records["candidates"].items():
        verify(
            row["provenance"]["candidate"] == train[name]["candidate"]
            and row["provenance"]["training_assessment"] == train[name]["report_sha256"],
            "long training linkage",
        )
        raw, digest = run_info(folders[name])
        row["absolute_percent"] = pilot_review.long_scores(row["sites"])
        row["cost"] = {k: raw[k] for k in training.COST}
        row["report_sha256"] = digest
        stats[name] = {
            s: r["windows"]["second24"]["relative_percent"]
            for s, r in row["sites"].items()
            if r["status"] == "ok" and r["windows"]["second24"]["available"]
        }
    records["second24_changes"] = {}
    for k in study.OBS:
        x = {n: {s: abs(v[k]) for s, v in stats[n].items() if v[k] is not None} for n in study.MODES}
        records["second24_changes"][k] = difference(x, *study.MODES)
    return records


def save(out, report):
    out.mkdir(exist_ok=False, parents=True)
    with (out / "paired.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["backend", "group", "site", "metric", "pair_zero", "pair_delta", "difference", "mean_without_site"]
        )
        for backend, sets in report["comparison"].items():
            for group, rec in sets.items():
                for k, stat in rec["contrast"].items():
                    for site in rec["paired_sites"]:
                        before, after = (rec["common_pair"][n]["sites"][site][k] for n in study.MODES)
                        writer.writerow(
                            [backend, group, site, k, before, after, stat["by_site"][site], stat["leave_out"].get(site)]
                        )
    write(out / "run.json", report)
    write(
        out / "complete.json",
        dict(run=sha((out / "run.json").read_bytes()), paired=sha((out / "paired.csv").read_bytes())),
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    import jax_orchidee

    source = scripts(SOURCES)
    roster = shared_data.roster(args.panel, "train")
    keys, records = training.audit(args.study, roster, args.shared / "cohort" / "roots_pre", args.pilot)
    baseline = args.pilot / "cohort" / MODEL
    key, records["historical"] = pilot_review.checked_fit(MODEL, baseline, roster, records["starting"], args.pilot)
    keys = {MODEL: key, **keys}
    strict, signed = ({g: {} for g in GROUPS} for _ in range(2))
    costs, folders = {}, {}
    for name, candidate in keys.items():
        folder = args.pilot if name == MODEL else args.study
        a, b, costs[name] = assessment(args.panel, folder, name, candidate, args.pilot)
        for group in GROUPS:
            strict[group][name], signed[group][name] = a[group], b[group]
        folders[name] = folder / "long_assess" / name
        print("read back", name, a["validation"]["summary"]["status"], flush=True)
    comparison = {k: {g: compare(r[g]) for g in GROUPS} for k, r in (("strict", strict), ("signed", signed))}
    long = collect_long(folders, args.shared / "long_panel", strict["train"])
    verify(scripts(SOURCES) == source, "review source changed")
    report = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        cpu=proc.cpu_affinity(),
        physics=study.PHYSICS,
        plan=sha(study.PLAN.read_bytes()),
        source=source,
        training=records,
        strict=strict,
        signed=signed,
        signed_cost=costs,
        comparison=comparison,
        long=long,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    save(args.output, report)
    print("validation", comparison["strict"]["validation"]["conditions"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "panel", "pilot", "shared", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=12)
    run(cli.parse_args())
