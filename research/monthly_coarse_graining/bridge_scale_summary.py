"""C1: reduce one frozen evaluation once and preserve all sites, years and failed attempts."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_report as report
from . import bridge_scale_dev_eval as cross
from . import bridge_scale_development as dev
from . import bridge_scale_readback as read
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

scale, annual = read.scale, read.annual
OBS, YEARS = annual.OBS, annual.YEARS
BACKENDS = read.LONG.BACKENDS
KINDS = ("validation", "original", "extra", "dev48")
WINDOWS = {
    "first6": (1963, 1968),
    "next18": (1969, 1986),
    "past24": (1963, 1986),
    "future24": (1987, 2010),
    "all48": (1963, 2010),
}
SIZES = {"original": 26, "extra": 16, "dev48": 8}
SOURCES = (
    "bridge_scale_summary",
    "bridge_scale_eval",
    "bridge_scale_readback",
    "bridge_scale_dev_eval",
    "bridge_scale_development",
    "bridge_annual",
    "bridge_report",
    "seed_summary",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=scale.SEEDS, required=True)
    parser.add_argument("--name", choices=tuple(scale.MODELS), required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    return parser.parse_args()


def folder(root, name, seed, kind):
    verify(kind in KINDS and seed in scale.SEEDS and name in scale.MODELS, "C1 registered review")
    return Path(root) / scale.BASE / "review" / name / str(seed) / kind


def group_for(kind, site, role, n):
    """Groups depend on the frozen design, never on error or strict-entry success."""
    if kind == "dev48":
        verify(site in cross.SITES and role == "development" and n == 0, "development must be outside training")
        return "dev7" if site != cross.OLD_FAILURE else "dev_229"
    if kind == "extra":
        verify(n in (6, 24) and role in ("added", "unavailable", "other_control"), "new climate order")
        return {"added": "expanded", "unavailable": "unavailable", "other_control": "control_only"}[role]
    if site in read.LONG.MAIN:
        verify(n == 24 and role == "main", "C1 original long record")
        return "old8"
    if site in (read.LONG.OLD_FAILURE, read.LONG.EXTRA):
        verify(n == 6, "ordinary six-year exception")
        return "old_083" if site == read.LONG.OLD_FAILURE else "old_249"
    if role == "added":
        verify(n == 24, "B15 long record")
        return "b15_12"
    verify(role == "transfer" and n == 6, "four short sites remain short")
    return "short4"


def values(row, reference):
    periods = row["periods"]["annual"]
    verify(
        [(r["first_year"], r["last_year"], r["days"]) for r in periods] == [(y, y, 365) for y in YEARS],
        "C1 continuous calendar",
    )
    ref, pred = (
        np.asarray([[r[key][v] for v in OBS] for r in periods], np.float64) for key in ("physical", "predicted")
    )
    verify(
        ref.shape == pred.shape == (48, 6) and np.isfinite(pred).all() and np.isfinite(ref).all(),
        "C1 complete annual arrays",
    )
    np.testing.assert_allclose(reference, ref, atol=1e-8, rtol=0)
    return pred


def site_records(key, ref, pred):
    """Absolute error, signed temporal displacement, and end error answer distinct questions."""
    error = pred - ref
    for window, (a, b) in WINDOWS.items():
        period = slice(a - 1963, b - 1962)
        for i, var in enumerate(OBS):
            d = error[period, i]
            yield dict(
                **key,
                variable=var,
                window=window,
                unit=annual.UNITS[var],
                n_years=len(d),
                physical_mean=float(ref[period, i].mean()),
                predicted_mean=float(pred[period, i].mean()),
                mae=float(abs(d).mean()),
                rmse=float(np.sqrt(np.mean(d * d))),
                bias=float(d.mean()),
                abs_bias=float(abs(d.mean())),
                above=int(np.sum(d > 0)),
                below=int(np.sum(d < 0)),
                end_error=float(d[-1]),
                end_abs=float(abs(d[-1])),
                physical_end=float(ref[period, i][-1]),
            )


def message(row, entry):
    proof = entry.get("physical", {})
    reason = (
        row.get("reason")
        or row.get("prior_reason")
        or entry.get("reason")
        or proof.get("reason")
        or proof.get("fallback_reason")
        or proof.get("primary_reason")
        or ""
    )
    return str(reason).strip().splitlines()[-1].replace("\t", " ")[:450] if str(reason).strip() else ""


def long_tables(name, seed, kind, entries, evidence):
    verify(evidence["rehash"] and len(entries) == SIZES[kind], "C1 independent trajectory review required")
    attempts, by_year, periods = [], [], []
    trained = evidence["training_windows"]
    verify(len(trained) == 58, "C1 training membership")
    for site, entry in entries.items():
        n = trained.get(site, 0)
        group = group_for(kind, site, entry["role"], n)
        ref = None
        if "physical_annual" in entry:
            ref = np.asarray(entry["physical_annual"], np.float64)
            verify(ref.shape == (48, 6) and np.isfinite(ref).all(), "C1 independent annual reference")
        for backend in BACKENDS:
            row = entry.get("backends", {}).get(backend, entry)
            status = row["status"]
            prefix = row.get("prefix", {})
            key = dict(model=name, seed=seed, kind=kind, group=group, site=site, train_years=n, backend=backend)
            attempts.append(
                dict(
                    **key,
                    physical=ref is not None,
                    status=status,
                    raw_status=row["raw_status"],
                    readback=row.get("readback", entry["readback"]),
                    reason=message(row, entry) if status != "ok" else "",
                    prefix=prefix.get("status"),
                    prefix_abs=prefix.get("max_abs"),
                    live_abs=row.get("closure", {}).get("live_gC"),
                    npp_abs=row.get("closure", {}).get("npp_gC"),
                    negative_days=len(row.get("negative", [])) if status == "ok" else None,
                    daily=row.get("daily"),
                    final=row.get("final"),
                    wall_s=row.get("wall_s"),
                    cpu_s=row.get("cpu_s"),
                )
            )
            if status != "ok":
                verify("periods" not in row, "failed model must have no annual score")
                continue
            verify(
                ref is not None
                and row["readback"] == "verified"
                and row["raw_status"] == "ok"
                and row["last_clock"] == read.LONG.END_CLOCK
                and max(row["closure"].values()) < 1e-8,
                "C1 scored trajectory must have verified physical reference and carbon closure",
            )
            pred = values(row, ref)
            periods.extend(site_records(key, ref, pred))
            for j, year in enumerate(YEARS):
                by_year.append(
                    dict(
                        **key,
                        year=year,
                        **{
                            f"{part}_{v}": float(x[j, i])
                            for part, x in (("ref", ref), ("model", pred))
                            for i, v in enumerate(OBS)
                        },
                    )
                )
    n_ok = sum(r["status"] == "ok" for r in attempts)
    verify(
        len(attempts) == 2 * SIZES[kind]
        and n_ok == sum(evidence["counts"].values())
        and len(periods) == len(WINDOWS) * len(OBS) * n_ok
        and len(by_year) == 48 * n_ok,
        "C1 original denominator",
    )
    return dict(attempts=attempts, periods=periods, annual=by_year)


def collect(args, ident):
    root, name, seed, kind = args.root, args.name, args.seed, args.kind
    if kind == "validation":
        record, proof = read.validation(root, name, seed, ident)
        return dev.tables(root, name, seed, ident, record, proof), proof
    if kind == "dev48":
        entries, proof = cross.long_entries(root, name, seed, ident)
    else:
        entries, proof = read.long_entries(root, name, seed, ident, kind)
    return long_tables(name, seed, kind, entries, proof), proof


def run(args):
    started = process_time(), perf_counter()
    dest = args.output
    verify(
        args.root.resolve() == scale.ROOT.resolve()
        and not dest.exists()
        and dest.resolve() == folder(args.root, args.name, args.seed, args.kind).resolve(),
        "fresh scale summary",
    )
    proc, ident = runtime(args)
    ids = identity(args)
    source = scripts(SOURCES)
    tables, proof = collect(args, ident)
    verify(source == scripts(SOURCES) and proc.cpu_affinity() == [args.cpu], "source or CPU changed")
    read.check_proofs(proof)
    dest.mkdir(parents=True, exist_ok=False)
    files = {}
    for label, rows in tables.items():
        if rows:
            files[label] = report.save(dest / (label + ".tsv"), rows)
    bad = [
        r
        for r in tables.get("attempts", [])
        if r["status"] not in ("ok", "failed", "physical_failed", "physical_unavailable")
    ]
    info = dict(
        **ids,
        protocol=scale.protocol_digest(),
        dev_protocol=cross.protocol_digest(),
        source=source,
        runtime=ident,
        name=args.name,
        seed=args.seed,
        kind=args.kind,
        proof=proof,
        files=files,
        technical=bad,
        cpu_s=process_time() - started[0],
        wall_s=perf_counter() - started[1],
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(dest / "run.json", info)
    write(dest / "complete.json", dict(run=sha(dest / "run.json"), tables=len(files)))
    print(
        args.name,
        args.seed,
        args.kind,
        {k: len(v) for k, v in tables.items()},
        "technical",
        len(bad),
        round(info["cpu_s"], 2),
        round(info["peak_private_mib"], 2),
        flush=True,
    )
    if bad:
        print(bad[0], flush=True)


def load(root, name, seed, kind, source=None):
    path = folder(root, name, seed, kind)
    seal = read_json(path / "complete.json")
    record = read_json(path / "run.json", seal["run"])
    proof = record["proof"]
    verify(
        record["source"] == (scripts(SOURCES) if source is None else source)
        and record["protocol"] == scale.protocol_digest()
        and record["dev_protocol"] == cross.protocol_digest()
        and record["name"] == proof["name"] == name
        and record["seed"] == proof["seed"] == seed
        and record["kind"] == proof["kind"] == kind
        and proof["rehash"]
        and len(record["files"]) == seal["tables"],
        "registered independent summary",
    )
    read.check_proofs(proof)
    if kind == "dev48":
        teacher = proof["references"]["teacher"]
        parent = Path(teacher["path"])
        verify(
            sha(parent / "reference.json") == teacher["report"]
            and sha(parent / "reference-complete.json") == teacher["seal"],
            "C1 development reference",
        )
    rows = {}
    for label, v in record["files"].items():
        t = path / (label + ".tsv")
        verify(sha(t) == v["sha"], "C1 summary changed")
        with t.open(encoding="utf8", newline="") as f:
            rows[label] = list(csv.DictReader(f, delimiter="\t"))
        verify(len(rows[label]) == v["count"], "C1 table length")
    return rows, record, seal["run"]


if __name__ == "__main__":
    os.environ.update(scale.ENV)
    run(options())
