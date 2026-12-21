"""B8 end-of-day consistency diagnostic using the native mineral soil functions."""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import bridge_soil_archive as archive
from . import bridge_soil_source as source
from . import bridge_swap as b
from . import bridge_trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

MODES = ("carry", "masked")
SEEDS = (43, 71)
CONDITIONS = ("day", "water", "root", "free")
WINDOWS = {"early": slice(0, 1460), "late": slice(1460, 2190)}
WILT, SATURATION, GATE = 0.057, 0.41, 1e-8
SHAPE_ATOL = 1e-12
ROOT_ATOL = 1e-10
RESOURCE_BYTES = 1.2 * 2**30
SOURCES = tuple(dict.fromkeys(archive.SOURCES + source.SOURCES + ("bridge_soil_consistency",)))


class Grid(NamedTuple):
    dz: object
    dh: object
    zz: object


def physical_end(mc, roots, true_roots, grid):
    """Keep actual end roots for the supply diagnostic; separately test their fixed point."""
    import jax.numpy as jnp

    from . import compact_water

    static = source.diagnostics(mc, roots, grid)
    # A source end-root vector must be a fixed point of the same last-step
    # dynamic rule, provided that the archived end water is source-admissible.
    # These are algebraic diagnostic calls, not a new HYDROL advance.
    own = compact_water.moisture_diagnostics(grid, mc, roots, jnp.asarray(False))[0].roots
    physical = compact_water.moisture_diagnostics(grid, mc, true_roots, jnp.asarray(False))[0].roots
    return dict(
        h=static["humrel"],
        growth=static["growth"],
        profile=static["shumdiag"],
        us=static["us"],
        own_roots=own,
        true_roots=physical,
    )


def moisture_shape(mc):
    """Strict and tolerance-aware source forms, without clipping an operand or a hard gate."""
    positive = (mc > 0).all(axis=1)
    saturated = (mc <= SATURATION).all(axis=1)
    saturated_tol = (mc <= SATURATION + SHAPE_ATOL).all(axis=1)
    below = mc < WILT
    dry = below.all(axis=1)
    mixed = below.any(axis=1) & ~dry
    spread = np.ptp(mc, axis=1)
    normal = (~below).all(axis=1)
    normal_tol = (mc >= WILT - SHAPE_ATOL).all(axis=1)
    return dict(
        normal=normal,
        mixed=mixed,
        dry=dry,
        dry_nonuniform=dry & (spread > SHAPE_ATOL),
        dry_nonuniform_exact=dry & (spread > 0),
        nonpositive=~positive,
        above_sat=~saturated,
        source_shape=positive & saturated & (normal | (dry & (spread == 0))),
        source_shape_tol=positive & saturated_tol & (normal_tol | (dry & (spread <= SHAPE_ATOL))),
    )


def end_checks(reference, actual):
    """Continuous errors and unmodified exact dry/full/C3 support comparisons."""
    results = {k: b.compare(v, actual[k]) for k, v in reference.items()}
    gates = {}
    for name, x, y, op in (
        ("h_zero", reference["h"], actual["h"], "positive"),
        ("h_full", reference["h"], actual["h"], "full"),
        ("h_C3", reference["h"], actual["h"], "gate"),
        ("growth_zero", reference["growth"], actual["growth"], "positive"),
        ("growth_full", reference["growth"], actual["growth"], "full"),
        ("profile_zero", reference["profile"], actual["profile"], "positive"),
        ("profile_full", reference["profile"], actual["profile"], "full"),
        ("root_support", reference["own_roots"], actual["own_roots"], "positive"),
    ):
        threshold = 1 if op == "full" else GATE if op == "gate" else 0
        a, v = (x == threshold, y == threshold) if op == "full" else (x > threshold, y > threshold)
        miss = a != v
        gates[name] = dict(
            count=int(a.size),
            mismatch=int(miss.sum()),
            max_delta=float(np.max(abs(x[miss] - y[miss]), initial=0)),
            max_threshold_distance=float(
                max(np.max(abs(x[miss] - threshold), initial=0), np.max(abs(y[miss] - threshold), initial=0))
            ),
        )
    return results, gates


def mean(x, select=None):
    value = x if select is None else x[select]
    return float(np.mean(value)) if len(value) else None


def measures(mc, roots, h, truth, true_roots, actual, lit):
    sh = moisture_shape(mc)
    inferred = actual["h"]
    error = inferred - h
    h_wet, inferred_wet, truth_wet = h > GATE, inferred > GATE, truth > GATE
    own = actual["own_roots"]
    ref = actual["true_roots"]
    dropped = (roots > 0) & (own == 0)
    true_dropped = (true_roots > 0) & (ref == 0)
    tv = 0.5 * np.abs(own - roots).sum(axis=1)
    compatible = sh["source_shape_tol"]
    result = dict(
        days=len(h),
        light_days=int(lit.sum()),
        compatible_days=int(compatible.sum()),
        internal_bias=mean(error),
        internal_mae=mean(abs(error)),
        internal_rmse=float(np.sqrt(np.mean(error**2))),
        internal_gate_switch=mean(h_wet != inferred_wet),
        internal_zero_switch=mean((h > 0) != (inferred > 0)),
        direct_wet_reconstructed_dry=mean(h_wet & ~inferred_wet),
        direct_dry_reconstructed_wet=mean(~h_wet & inferred_wet),
        direct_teacher_mae=mean(abs(h - truth)),
        reconstructed_teacher_mae=mean(abs(inferred - truth)),
        direct_teacher_gate_switch=mean(h_wet != truth_wet),
        reconstructed_teacher_gate_switch=mean(inferred_wet != truth_wet),
        root_support_impossible=mean(dropped.any(axis=1)),
        root_layers_removed=mean(dropped.sum(axis=1)),
        root_fixedpoint_tv=mean(tv),
        root_fixedpoint_mismatch=mean(tv > ROOT_ATOL),
        teacher_root_support_impossible=mean(true_dropped.any(axis=1)),
        all_supported_dry=mean(inferred == 0),
        internal_mae_compatible=mean(abs(error), compatible),
        internal_mae_incompatible=mean(abs(error), ~compatible),
        internal_mae_light=mean(abs(error), lit),
        internal_gate_switch_light=mean(h_wet != inferred_wet, lit),
        direct_teacher_mae_light=mean(abs(h - truth), lit),
        reconstructed_teacher_mae_light=mean(abs(inferred - truth), lit),
    )
    result.update({k: mean(v) for k, v in sh.items()})
    return result


def verified_archive(folder):
    r, digest = archive.sealed(folder)
    maps = archive.arrays(folder, r)
    for value in maps.values():
        archive.close_mapping(value)
    return r, digest


def targets(folder, record, index, *, teacher=False):
    """Read only the required site-end slices; close each map to bound resident pages."""
    result = {}
    needed = dict(mc=(index,), roots=(index,), h=(index, slice(None), slice(None), -1), swdown=(index,))
    if teacher:
        needed.update(
            growth=(index, slice(None), slice(None), -1), profile=(index, slice(None), slice(None), -1, slice(None))
        )
    for key, idx in needed.items():
        proof = record["files"][key]
        mapped = np.load(folder / proof["file"], mmap_mode="r", allow_pickle=False)
        try:
            verify(
                list(mapped.shape) == proof["shape"] and mapped.dtype == np.float64 and not mapped.flags.writeable, key
            )
            result[key] = np.array(mapped[idx], copy=True)
        finally:
            archive.close_mapping(mapped)
    sw = result.pop("swdown")
    result["lit"] = np.r_[sw[1:, 0] > GATE, False]
    return result


def make_grid(case):
    return Grid(*(np.asarray(getattr(case.site.water, k)) for k in Grid._fields))


def grid_dict(grid):
    return {k: v.tolist() for k, v in zip(Grid._fields, grid, strict=True)}


def from_grid(row):
    return Grid(*(np.asarray(row[k], dtype=np.float64) for k in Grid._fields))


def save_tsv(path, rows):
    verify(rows, "empty table")
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(count=len(rows), sha=sha(path))


def teacher(args, record, digest, proc, ident, ids, kernel, start, cpu):
    import jax

    dataset = bridge_trace.inputs(args.root, ident)
    verify(dataset.evidence == record["selection"] and sorted(dataset.rows) == record["sites"], "teacher grid source")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, grids, results = [], {}, {}
    for i, site in enumerate(record["sites"]):
        case = dataset.case(site, 6)
        _, _, _, source_row = dataset.paths[site, 6]
        src = record["receipts"][site]
        verify(
            src["case"] == source_row["case"]
            and src["report"] == source_row["report"]
            and src["reference"] == source_row["arms"],
            "archive provenance",
        )
        grid = make_grid(case)
        grids[site] = grid_dict(grid)
        z = targets(args.archive, record, i, teacher=True)
        results[site] = {}
        for a, arm in enumerate(archive.ARMS):
            roots = z["roots"][a]
            actual = jax.device_get(kernel(z["mc"][a], roots, roots, grid))
            ref = dict(h=z["h"][a], growth=z["growth"][a], profile=z["profile"][a], own_roots=roots)
            checks, gates = end_checks(ref, {k: actual[k] for k in ref})
            results[site][arm] = dict(checks=checks, gates=gates)
            for window, cut in WINDOWS.items():
                rows.append(
                    dict(
                        site=site,
                        arm=arm,
                        window=window,
                        **measures(
                            z["mc"][a, cut],
                            roots[cut],
                            ref["h"][cut],
                            ref["h"][cut],
                            roots[cut],
                            {k: v[cut] for k, v in actual.items()},
                            z["lit"][cut],
                        ),
                    )
                )
        if i % 10 == 9 or i == 57:
            print("teacher", i + 1, site, round(process_time() - cpu, 2), flush=True)
        verify(proc.memory_info().peak_wset < RESOURCE_BYTES, "resource budget")
    report = dict(
        **ids,
        runtime=ident,
        protocol=archive.PROTOCOL,
        source=scripts(SOURCES),
        archive=digest,
        grids=grids,
        results=results,
        table=save_tsv(args.output / "entries.tsv", rows),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", report)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), sites=len(results), arms=290))
    return report


def read_teacher(folder, digest, ident):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        seal["sites"] == 58
        and seal["arms"] == 290
        and r["archive"] == digest
        and r["source"] == scripts(SOURCES)
        and r["runtime"] == ident
        and r["protocol"] == archive.PROTOCOL
        and sha(folder / "entries.tsv") == r["table"]["sha"],
        "teacher control",
    )
    return r, seal["run"]


def eval_jobs(args, identity, digest, record):
    from . import bridge_soil_eval as ev
    from . import bridge_soil_fit as fit

    jobs = {}
    for mode in MODES:
        for seed in SEEDS:
            folder = args.input / mode / str(seed)
            r, s = ev.sealed(folder)
            meta, fit_sha = fit.sealed(args.root / archive.BASE / "fit" / mode / str(seed), mode, seed)
            verify(
                r["mode"] == mode
                and r["seed"] == seed
                and not r["pilot"]
                and r["archive"] == digest
                and r["sites"] == record["sites"]
                and r["runtime"] == identity
                and r["checkpoint"] == dict(report=fit_sha, **meta["epochs"][-1]["checkpoint"])
                and meta["archive"] == digest
                and tuple(r["conditions"]) == CONDITIONS,
                "eval identity",
            )
            jobs[mode, seed] = (folder, r, s)
    return jobs


def packet(folder, receipt):
    path = folder / receipt["file"]
    verify(path.stat().st_size == receipt["bytes"] and sha(path) == receipt["sha"], "sealed packet")
    with np.load(path, allow_pickle=False) as saved:
        verify(
            set(saved.files) == {"h", "mc", "roots", "growth", "profile", "profile_zero", "profile_switch"},
            "packet schema",
        )
        out = {k: np.asarray(saved[k]) for k in ("mc", "roots", "h")}
    verify(
        out["mc"].shape == out["roots"].shape == (2190, 11)
        and out["h"].shape == (2190, 48)
        and all(v.dtype == np.float64 and np.isfinite(v).all() for v in out.values()),
        "packet arrays",
    )
    np.testing.assert_array_equal(out["roots"][:, 0], 0)
    np.testing.assert_allclose(out["roots"].sum(axis=1), 1, atol=ROOT_ATOL, rtol=0)
    verify(np.all(out["roots"] >= 0), "nonnegative roots")
    out["h"] = out["h"][:, -1]
    return out


def summarize(entries):
    by_site = defaultdict(list)
    for r in entries:
        key = tuple(r[k] for k in ("mode", "seed", "condition", "window", "site"))
        by_site[key].append(r)
    site_rows = []
    dimensions = ("mode", "seed", "condition", "window", "site")
    for key, rows in by_site.items():
        if len(rows) != len(archive.ARMS) or {r["arm"] for r in rows} != set(archive.ARMS):
            continue
        metrics = [k for k in rows[0] if k not in (*dimensions, "arm")]
        values = {
            k: float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows) else None for k in metrics
        }
        site_rows.append(dict(zip(dimensions, key, strict=True), **values))
    by_seed = defaultdict(list)
    for r in site_rows:
        key = tuple(r[k] for k in dimensions[:-1])
        by_seed[key].append(r)
    summary = []
    for key, rows in by_seed.items():
        metrics = [k for k in rows[0] if k not in dimensions]
        data = {}
        for k in metrics:
            v = [r[k] for r in rows if r[k] is not None]
            data[k] = float(np.mean(v)) if v else None
            if k in ("internal_mae_light", "internal_mae_compatible", "internal_mae_incompatible"):
                data[k + "_sites"] = len(v)
        summary.append(dict(zip(dimensions[:-1], key, strict=True), sites=len(rows), **data))
    return site_rows, summary


def formal(args, record, digest, proc, ident, ids, kernel, start, cpu):
    import jax

    from . import bridge_soil_eval as ev

    t, teacher_sha = read_teacher(args.teacher, digest, ident)
    jobs = eval_jobs(args, ident, digest, record)
    args.output.mkdir(parents=True, exist_ok=False)
    attempts, entries = [], []
    for i, site in enumerate(record["sites"]):
        z = targets(args.archive, record, i)
        grid = from_grid(t["grids"][site])
        source_row = record["receipts"][site]
        for (mode, seed), (folder, r, _) in jobs.items():
            ticket = read_json(folder / site / "site.json", r["receipts"][site])
            verify(
                ticket["site"] == site
                and ticket["case"] == source_row["case"]
                and ticket["teacher"] == source_row["report"]
                and ticket["reference"] == source_row["reference"]
                and tuple(ticket["conditions"]) == CONDITIONS,
                "site provenance",
            )
            for condition in CONDITIONS:
                arms = ticket["conditions"][condition]
                verify(tuple(arms) == archive.ARMS, "arm order")
                for a, arm in enumerate(archive.ARMS):
                    attempt = arms[arm]
                    label = dict(mode=mode, seed=seed, condition=condition, site=site, arm=arm)
                    attempts.append(dict(**label, status=attempt["status"], reason=attempt.get("reason", "")))
                    if attempt["status"] == "failed":
                        continue
                    verify(attempt["status"] == "ok", "attempt status")
                    p = packet(folder / site, attempt["raw"])
                    actual = jax.device_get(kernel(p["mc"], p["roots"], z["roots"][a], grid))
                    for window, cut in WINDOWS.items():
                        entries.append(
                            dict(
                                **label,
                                window=window,
                                **measures(
                                    p["mc"][cut],
                                    p["roots"][cut],
                                    p["h"][cut],
                                    z["h"][a, cut],
                                    z["roots"][a, cut],
                                    {k: v[cut] for k, v in actual.items()},
                                    z["lit"][cut],
                                ),
                            )
                        )
        if i % 10 == 9 or i == 57:
            print("eval", i + 1, site, round(process_time() - cpu, 2), flush=True)
        verify(proc.memory_info().peak_wset < RESOURCE_BYTES, "resource budget")
    verify(len(attempts) == 58 * 5 * 4 * 4, "all evaluation attempts")
    for (mode, seed), (_, r, _) in jobs.items():
        rows = [a for a in attempts if a["mode"] == mode and a["seed"] == seed]
        verify(
            sum(v["status"] == "ok" for v in rows) == r["successes"]
            and sum(v["status"] == "failed" for v in rows) == r["failures"],
            "attempt denominator",
        )
    sites, summary = summarize(entries)
    receipts = {
        k: save_tsv(args.output / (k + ".tsv"), v)
        for k, v in (("attempts", attempts), ("entries", entries), ("sites", sites), ("summary", summary))
    }
    report = dict(
        **ids,
        runtime=ident,
        protocol=archive.PROTOCOL,
        source=scripts(tuple(dict.fromkeys(SOURCES + ev.source_files()))),
        archive=digest,
        teacher=teacher_sha,
        jobs={f"{m}/{s}": r[2] for (m, s), r in jobs.items()},
        files=receipts,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", report)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), attempts=len(attempts)))
    return report


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    bridge_trace.batch_parents.check_runtime(args, ids)
    verify(args.cpu == 18 and all(os.getenv(k) == v for k, v in archive.ENV.items()), "CPU18 runtime")
    import jax

    r, digest = verified_archive(args.archive)
    verify(
        r["runtime"] == ident
        and args.output.resolve().is_relative_to((args.root / archive.BASE / "consistency").resolve()),
        "archive and output",
    )
    kernel = jax.jit(jax.vmap(physical_end, in_axes=(0, 0, 0, None)))
    if args.mode == "teacher":
        result = teacher(args, r, digest, proc, ident, ids, kernel, start, cpu)
    else:
        verify(args.teacher is not None and args.input is not None, "sealed teacher and evaluation required")
        result = formal(args, r, digest, proc, ident, ids, kernel, start, cpu)
    print(args.mode, result["cpu_s"], result["peak_mib"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("teacher", "input"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--mode", choices=("teacher", "eval"), required=True)
    parser.add_argument("--cpu", type=int, default=18)
    run(parser.parse_args())
