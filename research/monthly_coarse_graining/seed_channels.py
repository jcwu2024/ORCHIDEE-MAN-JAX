"""Decompose the *existing* development decisions by observation. No reweighting, forecast or fit."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time

import numpy as np

from . import (
    compact_package,
    daily_inverse,
    seed_assess,
    seed_compare,
    seed_fit,
    seed_summary,
    spatial_evidence,
    training_replay,
    window_analysis,
)
from . import response_choices as choice
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .scale_summary import export
from .weak_directions import complete_report

SOURCES = (*seed_summary.SOURCES, "seed_channels")
CHANNELS = {"GPP": slice(0, 12), "Ra": slice(12, 24), "AGB": slice(24, 25), "BGB": slice(25, 26)}
FIELDS = ("physical_change", "response_term", "baseline_term", "own_change")
GRID = tuple(product(seed_compare.FAMILIES, seed_compare.TASKS, seed_summary.SEEDS))


def contributions(physical, hybrid, target, competitor):
    """Cost of a competitor MINUS the cost of the true option under each forecast, in four parts."""
    verify(
        set(physical) == set(hybrid) == set(choice.ARMS)
        and target != competitor
        and {target, competitor} <= set(choice.ARMS),
        "invalid options",
    )
    verify(
        all(x.shape == (78,) and np.isfinite(x).all() for a in (physical, hybrid) for x in a.values()),
        "observation vector",
    )
    y = physical[target]
    sigma = daily_inverse.normalize(y)
    verify((sigma > 0).all() and np.isfinite(sigma).all(), "invalid observation weights")
    bias = (hybrid["base"] - physical["base"]) / sigma
    p = (physical[competitor] - y) / sigma
    a = (hybrid[competitor] - y) / sigma
    b = (hybrid[target] - y) / sigma
    # Subtract the original prediction offset from BOTH options for the common-residual comparison.
    direct = (a * a - b * b) / 2
    common = ((a - bias) ** 2 - (b - bias) ** 2) / 2
    terms = np.stack([p * p / 2, common - p * p / 2, bias * (a - b), direct]).reshape(4, 3, 26)
    np.testing.assert_allclose(terms[:3].sum(axis=0), terms[3], atol=1e-8, rtol=1e-10)
    return {k: dict(zip(FIELDS, map(float, terms[:, :, s].sum(axis=(1, 2))), strict=True)) for k, s in CHANNELS.items()}


def decision(physical, hybrid, target, original, checks):
    """Cross-check both choices and all channel sums against the sealed repeated-seed tables."""
    chosen, terms = choice.separate(physical, hybrid, target)
    verify(all(chosen[k] == original[k] for k in chosen), "unexpected configuration choice")
    for arm, row in terms.items():
        np.testing.assert_allclose([float(checks[arm][k]) for k in row], list(row.values()), atol=1e-8, rtol=1e-10)
    picked = chosen["own"]
    record = dict(**chosen, wrong=picked not in (target, "tie"), future_worse=None)
    record.update({k: None for k in CHANNELS})
    if picked != "tie":
        record["future_worse"] = float(original["own_future_delta"]) > choice.TOL
    detail = []
    for rival in choice.ARMS:
        if rival == target:
            continue
        values = contributions(physical, hybrid, target, rival)
        np.testing.assert_allclose(
            [sum(v[k] for v in values.values()) for k in FIELDS],
            [terms[rival][k] - terms[target][k] for k in FIELDS],
            atol=1e-8,
            rtol=1e-10,
        )
        detail.extend(dict(competitor=rival, channel=k, selected=picked, **v) for k, v in values.items())
        if picked == rival:
            margin = [v["own_change"] for v in values.values()]
            verify(sum(margin) < 0, "selected competitor must beat the true option")
            weights = np.maximum(-np.asarray(margin), 0)
            record.update(dict(zip(CHANNELS, map(float, weights / weights.sum()), strict=True)))
    return record, detail


def by_site(rows):
    """Average shares within mistakes; missing forecasts and tied choices never count as correct."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in ("task", "backend", "site", "target"))].append(row)
    for (task, backend, site, target), cases in sorted(buckets.items()):
        verify(
            len(cases) == len({(r["family"], r["seed"]) for r in cases}) == 12, "incomplete or duplicated station panel"
        )
        valid = [r for r in cases if r["status"] == "ok"]
        wrong = [r for r in valid if r["wrong"]]
        n = len(valid)
        counts = {k: sum(r["own"] == k for r in valid) for k in (*choice.ARMS, "tie")}
        correct = counts[target]
        verify(correct + counts["tie"] + len(wrong) == n, "selection denominator")
        yield dict(
            task=task,
            backend=backend,
            site=site,
            target=target,
            planned=len(cases),
            complete=n,
            correct=correct,
            wrong=len(wrong),
            **counts,
            future_worse=sum(r["future_worse"] is True for r in valid),
            restored_by_common=sum(r["shared"] == target for r in wrong) if target != "base" else None,
            lost_with_common=sum(r["own"] == target and r["shared"] != target for r in valid)
            if target != "base"
            else None,
            **{k + "_share": fmean(r[k] for r in wrong) if wrong else None for k in CHANNELS},
        )


def indexed(folder, seal, table, extra):
    path = folder / (table + ".tsv")
    verify(sha(path) == seal[table], "changed " + table)
    keys = ("family", "task", "seed", "backend", "site", *extra)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    data = {tuple(r[k] for k in keys): r for r in rows}
    verify(len(rows) == len(data), "duplicate " + table)
    return data


def collect(root, ident):
    folder = root / seed_fit.BASE / "summary"
    meta, digest = complete_report(folder)
    verify(
        meta["runtime"] == ident
        and meta["scope"] == "all"
        and meta["source"] == scripts(seed_summary.SOURCES)
        and meta["protocol"] == seed_assess.protocol_digest()
        and sha(choice.PLAN) == choice.PROTOCOL,
        "sealed full seed comparison required",
    )
    seal = training_replay.read(folder / "complete.json")
    status = indexed(folder, seal, "status", ())
    choices = indexed(folder, seal, "choices", ("target",))
    terms = indexed(folder, seal, "terms", ("target", "step"))
    roster, labels = seed_summary.targets(root, ident)
    rows, detail = [], []
    for family, task, seed in GRID:
        path = seed_summary.locations(root, family, task, seed)["validation"]
        report, report_sha = complete_report(path)
        verify(
            report_sha == meta["proof"][str(path)]
            and report["roster"] == roster
            and tuple(report["arms"]) == choice.ARMS
            and set(report["sites"]) == {s["site"] for s in roster["rows"]},
            "development provenance",
        )
        for site, entry in report["sites"].items():
            for backend in window_analysis.BACKENDS:
                key = family, task, str(seed), backend, site
                candidate = entry[backend]
                state = candidate["status"]
                verify(status.pop(key)["status"] == state, "forecast status")
                if site not in labels:
                    verify(state.startswith("physical_"), "unknown physical failure")
                    continue
                info = dict(family=family, task=task, seed=seed, backend=backend, site=site, status=state)
                if state != "ok":
                    verify(state == "model_failed", "unknown model failure")
                    rows.extend(dict(**info, target=target) for target in choice.ARMS)
                    continue
                _, proof, windows = labels[site]
                verify(spatial_evidence.close(proof, entry["reference"]), "different reference")
                hybrid = {}
                for arm in choice.ARMS:
                    archive = compact_package.read_npz(
                        path / site / backend / (arm + ".npz"), candidate["arms"][arm]["daily"]
                    )
                    hybrid[arm] = np.asarray(daily_inverse.observe(archive["obs"][:1095]))
                for target in choice.ARMS:
                    selected = choices.pop((*key, target))
                    saved = {arm: terms.pop((*key, target, arm)) for arm in choice.ARMS}
                    item, parts = decision(windows[0], hybrid, target, selected, saved)
                    rows.append(dict(**info, target=target, **item))
                    detail.extend(dict(**info, target=target, **r) for r in parts)
    verify(
        not (status or choices or terms)
        and len(rows) == 24 * 2 * 7 * 3
        and len(detail) == 8 * sum(r["status"] == "ok" for r in rows),
        "incomplete decisions",
    )
    sites = list(by_site(rows))
    verify(len(sites) == 2 * 2 * 7 * 3 and sha(folder / "run.json") == digest, "changed seed evidence")
    return dict(sites=sites, contributions=detail), digest


def run(args):
    t, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    data, proof = collect(args.root, ident)
    verify(scripts(SOURCES) == source, "source drift")
    hashes = export(args.output, data)
    report = dict(
        **identity(args),
        source=source,
        runtime=ident,
        seed_report=proof,
        counts={k: len(v) for k, v in data.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", report)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(report["counts"], report["cpu_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
