"""Read back B19b paired day totals and apportion forecast improvement across morning inputs."""

import argparse
import csv
import os
from itertools import permutations, product
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time

if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    cli = parser.parse_args()
    psutil.Process().cpu_affinity([cli.cpu])
    for var in ("PJRT_NPROC", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "JAX_ENABLE_X64"):
        os.environ[var] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"


# ruff: noqa: E402
import numpy as np

from . import bridge_drift_probe as q
from .bridge_report import save
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = (*q.SOURCES, "bridge_drift_report", "bridge_report")
SIGNALS = ("mc", "roots", "supply")
PRIMARY = ("level", "response")
METRICS = (*PRIMARY, "zero_response", "bias", "storage_mae", "storage_bias", "root_miss", *q.DAILY[7:])


def contribution(values):
    """Mean error reductions along all 3! paths from free to day, with no positivity constraint."""
    v = np.asarray(values, dtype=np.float64)
    verify(v.shape == (8,) and np.isfinite(v).all(), "complete factorial values")
    share = np.zeros(3)
    for order in permutations(range(3)):
        i = 0
        for j in order:
            new = i | (1 << j)
            share[j] += (v[i] - v[new]) / 6
            i = new
    verify(abs(share.sum() - (v[0] - v[7])) < 1e-12, "B19b telescoping")
    return share


def measure(values, cut, base):
    a = values[cut].T
    z = dict(zip(q.DAILY, a, strict=True))
    n = int(z["lit_steps"].sum())
    verify(
        n > 0
        and (z["lit_steps"] >= 0).all()
        and (z["lit_steps"] <= 48).all()
        and np.isin(z["root_miss"], [0, 1]).all()
        and (z["u_dark_abs"] <= z["u_abs"] + 1e-12).all()
        and (z["u_negative"] <= z["u_abs"] + 1e-12).all(),
        "daily bounds",
    )
    if base:
        verify(not z["response_abs"].any() and not z["zero_abs"].any(), "B19b base")
    return dict(
        days=a.shape[1],
        lit=n,
        level=float(z["h_abs"].sum() / n),
        bias=float(z["h_error"].sum() / n),
        response=None if base else float(z["response_abs"].sum() / n),
        zero_response=None if base else float(z["zero_abs"].sum() / n),
        storage_mae=float(np.mean(abs(z["store_error"]))),
        storage_bias=float(np.mean(z["store_error"])),
        root_miss=float(np.mean(z["root_miss"])),
        **{k: float(z[k].mean()) for k in q.DAILY[7:]},
    )


def station(arm_rows):
    verify(tuple(arm_rows) == q.b.ARMS and len({v["lit"] for v in arm_rows.values()}) == 1, "B19b five-arm support")
    return {
        k: fmean(item[k] for a, item in arm_rows.items() if a != "base" or k not in ("response", "zero_response"))
        for k in METRICS
    }


def old_scores(root):
    folder = root / q.b.BASE / "report"
    source = read_json(folder / "run.json", q.REFERENCE)
    path = folder / "BRIDGE_FLUX_EVAL_SITES.tsv"
    verify(sha(path) == source["files"]["sites"]["sha"], "B19b original scores")
    with path.open(encoding="utf8") as f:
        old = {
            (int(r["seed"]), r["site"], r["condition"], r["window"]): r
            for r in csv.DictReader(f, delimiter="\t")
            if r["mode"] == "coupled" and r["variable"] == "h"
        }
    verify(len(old) == 2 * 58 * 2 * len(q.e.WINDOWS), "B19b reference count")
    return old


def inspect(folder, run, site, seed, prior, full=True):
    ticket = read_json(folder / site / "site.json", run["receipts"][site])
    verify(ticket["site"] == site and tuple(ticket["arms"]) == q.b.ARMS, "B19b station receipt")
    controls = []
    table = {}
    for arm, item in ticket["arms"].items():
        base = arm == "base"
        packet = item["packet"]
        path = folder / site / (arm + ".npz")
        verify(
            packet == dict(file=path.name, sha=sha(path), bytes=path.stat().st_size)
            and tuple(item["attempts"]) == q.CASES,
            "B19b changed daily archive",
        )
        with np.load(path, allow_pickle=False) as data:
            verify(tuple(data.files) == q.CASES, "B19b intervention keys")
            known = None
            for name in q.CASES:
                attempt = item["attempts"][name]
                v = data[name]
                verify(
                    v.shape == (q.e.DAYS, len(q.DAILY)) and v.dtype == np.float64 and np.isfinite(v).all(),
                    "B19b daily dimensions",
                )
                ix = [
                    q.DAILY.index(k)
                    for k in ("lit_steps", "zero_abs", "true_u_abs", "true_u_dark_abs", "true_u_negative")
                ]
                if known is None:
                    known = v[:, ix]
                np.testing.assert_array_equal(known, v[:, ix])
                if name == "dark_off":
                    verify(not v[:, q.DAILY.index("u_dark_abs")].any(), "B19b unlit gate")
                if name in ("day", "free"):
                    control = attempt["control"]
                    verify(
                        set(control["errors"]) == {"roots", "h", "mc", "daily_u", "end_us", "memory_end"}
                        and control["discrete"] is True
                        and control["max_abs"] == max(control["errors"].values()) <= q.TOL,
                        "B19b endpoint control",
                    )
                    controls.append(
                        dict(
                            seed=seed,
                            site=site,
                            arm=arm,
                            condition=name,
                            **control["errors"],
                            max_abs=control["max_abs"],
                            discrete=True,
                        )
                    )
                else:
                    verify(not attempt["control"], "B19b intervention identity")
                for window, cut in q.e.WINDOWS.items():
                    table.setdefault((name, window), {})[arm] = measure(v, cut, base)
    scores = []
    arms = []
    for (name, window), items in table.items():
        keys = dict(seed=seed, site=site, condition=name, window=window)
        m = station(items)
        if name in ("free", "day"):
            ref = prior[seed, site, name, window]
            for metric in (*PRIMARY, "zero_response"):
                verify(abs(m[metric] - float(ref[metric])) <= q.TOL, ("B19b original score", keys, metric))
        scores.append(dict(**keys, **m))
        if full:
            arms.extend(dict(**keys, arm=k, **a) for k, a in items.items())
    return scores, arms, controls


def tables(rows, sites, seeds=q.b.SEEDS):
    pool = {(r["seed"], r["window"], r["site"], r["condition"]): r for r in rows}
    grid = set(product(seeds, q.e.WINDOWS, sites, q.CASES))
    verify(len(pool) == len(rows) == len(grid) and set(pool) == grid, "complete B19b comparisons")
    effects = []
    means = []
    shares = []
    pairs = []
    need = len(sites) // 2 + 1
    for seed, w in product(seeds, q.e.WINDOWS):
        for s, metric in product(sites, PRIMARY):
            values = [pool[seed, w, s, k][metric] for k in q.CASES[:8]]
            weights = contribution(values)
            effects.append(
                dict(
                    seed=seed,
                    window=w,
                    site=s,
                    metric=metric,
                    free=values[0],
                    day=values[7],
                    change=values[0] - values[7],
                    **dict(zip(SIGNALS, weights.tolist(), strict=True)),
                )
            )
        for metric in PRIMARY:
            group = [r for r in effects if (r["seed"], r["window"], r["metric"]) == (seed, w, metric)]
            shares.append(
                dict(
                    seed=seed,
                    window=w,
                    metric=metric,
                    sites=len(group),
                    **{k: fmean(r[k] for r in group) for k in ("free", "day", "change", *SIGNALS)},
                    **{k + "_positive": sum(r[k] > 0 for r in group) for k in SIGNALS},
                )
            )
        for case in q.CASES:
            group = [pool[seed, w, s, case] for s in sites]
            means.append(
                dict(
                    seed=seed,
                    window=w,
                    condition=case,
                    sites=len(sites),
                    **{k: fmean(r[k] for r in group) for k in METRICS},
                )
            )
            for metric in PRIMARY:
                for ref in ("free", "zero") if metric == "response" else ("free",):
                    if case == "free" and ref == "free":
                        continue
                    before = [pool[seed, w, s, "free"][metric if ref == "free" else "zero_response"] for s in sites]
                    after = [r[metric] for r in group]
                    changes = np.asarray(before) - np.asarray(after)
                    wins = int((changes > 0).sum())
                    pairs.append(
                        dict(
                            seed=seed,
                            window=w,
                            condition=case,
                            metric=metric,
                            reference=ref,
                            sites=len(sites),
                            before=fmean(before),
                            after=fmean(after),
                            reduction=fmean(changes),
                            median=float(np.median(changes)),
                            better=wins,
                            worse=int((changes < 0).sum()),
                            same=int((changes == 0).sum()),
                            passed=fmean(after) < fmean(before) and wins >= need,
                        )
                    )
    outcome = []
    for name in q.CASES[1:]:
        subset = [r for r in pairs if r["window"] == "late" and r["condition"] == name]
        gates = [r for r in subset if r["reference"] == "free"]
        zero = [r for r in subset if r["reference"] == "zero"]
        verify(len(gates) == len(seeds) * 2 and len(zero) == len(seeds), "B19b late gates")
        outcome.append(
            dict(
                condition=name,
                seeds=len(seeds),
                sites=len(sites),
                stable_vs_free=all(r["passed"] for r in gates),
                beats_zero=all(r["passed"] for r in zero),
            )
        )
    return dict(sites=rows, means=means, pairs=pairs, effects=effects, shares=shares, gates=outcome)


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    q.old.parent.trace.batch_parents.check_runtime(args, ids)
    root, folder = args.root, args.output
    verify(
        folder.resolve() == (root / q.BASE / "report").resolve()
        and not folder.exists()
        and sha(q.PLAN) == q.PROTOCOL
        and all(os.getenv(k) == v for k, v in q.ENV.items()),
        "B19b report entry",
    )
    record = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=q.PROTOCOL,
        environment=q.ENV,
        original=q.REFERENCE,
        jobs={},
        files={},
    )
    prior = old_scores(root)
    scores, arms, controls = [], [], []
    sites = None
    for seed in q.b.SEEDS:
        proof, (_, soil, _, _, job, _) = q.source(root, ident, seed)
        verify(sites is None or sites == soil["sites"], "B19b identical roster")
        sites = soil["sites"]
        for pilot in (True, False):
            path = q.arrival(root, seed, pilot)
            chosen = [q.e.PILOT_SITE] if pilot else sites
            r, digest = q.sealed(path, seed, pilot, proof, ident, chosen)
            name = ("pilot" if pilot else "probe") + "/" + str(seed)
            record["jobs"][name] = dict(
                report=digest, **{k: r[k] for k in ("cpu_s", "wall_s", "peak_private_mib", "peak_mib")}
            )
            if not pilot:
                verify(record["jobs"]["pilot/" + str(seed)]["report"] == r["prior"], "B19b pilot provenance")
            for site in chosen:
                ticket = read_json(path / site / "site.json", r["receipts"][site])
                verify(ticket["original"] == job["receipts"][site], "B19b upstream site")
                rows, entries, checks = inspect(path, r, site, seed, prior, full=not pilot)
                if pilot:
                    pilot_rows = rows
                else:
                    if site == q.e.PILOT_SITE:
                        for u, v in zip(rows, pilot_rows, strict=True):
                            verify(
                                all(u[k] == v[k] for k in ("seed", "site", "condition", "window")), "B19b pilot pairing"
                            )
                            np.testing.assert_allclose(
                                [u[k] for k in METRICS], [v[k] for k in METRICS], atol=q.TOL, rtol=0
                            )
                    scores.extend(rows)
                    arms.extend(entries)
                    controls.extend(checks)
    output = tables(scores, sites)
    verify(len(arms) == 17400 and len(controls) == 1160, "B19b complete readback")
    output.update(arms=arms, controls=controls)
    folder.mkdir(parents=True)
    for k, rows in output.items():
        record["files"][k] = save(folder / ("BRIDGE_DRIFT_PROBE_" + k.upper() + ".tsv"), rows)
    verify(
        record["source"] == scripts(SOURCES) and sha(q.PLAN) == q.PROTOCOL and proc.cpu_affinity() == [args.cpu],
        "B19b unchanged report source",
    )
    record.update(
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        sites=sites,
        max_abs=max(r["max_abs"] for r in controls),
    )
    write(folder / "run.json", record)
    write(folder / "complete.json", dict(run=sha(folder / "run.json")))
    print(record["max_abs"], record["cpu_s"], sha(folder / "run.json"), flush=True)


if __name__ == "__main__":
    run(cli)
