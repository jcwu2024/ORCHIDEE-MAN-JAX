"""Post-hoc B9 free-rollout errors by root history, season and supply regime."""

import argparse
import csv
import os
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "input", "report", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_soil_roll_report as report
from . import bridge_trace
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

e = report.old
b8 = report.b8
require = b8.require
YEAR = 365
FULL = 1 - e.GATE
WINDOWS = {k: v for k, v in e.WINDOWS.items() if k != "full"}
ROOT = ("same", "missing", "extra", "mixed")
REGIME = ("closed", "limited", "full")
PAIR = ("both_match", "base_miss", "arm_miss", "both_miss")
TEACHER_PAIR = (*REGIME, "different")
QUARTER = ("day001_091", "day092_182", "day183_273", "day274_365")
ONSET = ("before", "first", "after", "never")
PERIODS = (
    ("before30", -30, 0),
    ("event", 0, 1),
    ("after01_07", 1, 8),
    ("after08_30", 8, 31),
    ("after31_end", 31, YEAR),
)


def root_entry(reset, end):
    require(len(end) % YEAR == 0, "full source years")
    support = np.vstack((reset, end[:-1])) > 0
    support[::YEAR] = reset > 0
    require(not ((end > 0) & ~support).any(), "within-year root support reappearance")
    return support


def root_categories(actual, predicted):
    missing = (actual & ~predicted).any(axis=-1)
    extra = (~actual & predicted).any(axis=-1)
    return missing.astype(np.int8) + 2 * extra


def regime(h):
    # Same hard closed gate as B8b. Near-one tolerance handles the sum of roots.
    return (h > e.GATE).astype(np.int8) + (h >= FULL)


def onset(mismatch):
    year = mismatch.reshape(-1, YEAR)
    first = np.where(year.any(axis=1), year.argmax(axis=1), YEAR)
    day = np.arange(YEAR)[None]
    value = np.where(
        first[:, None] == YEAR, 3, np.where(day < first[:, None], 0, np.where(day == first[:, None], 1, 2))
    )
    return value.ravel()


def first_losses(support):
    absent = ~support.reshape(-1, YEAR, support.shape[-1])
    return np.where(absent.any(axis=1), absent.argmax(axis=1), YEAR)


def names(*parts):
    return tuple("/".join(p) for p in product(*parts))


def partition(key, metric, dimension, labels, category, error, light):
    """Each group contributes error_sum / all-lit-count, even when empty."""
    category = np.broadcast_to(category, error.shape)
    out = []
    for window, cut in WINDOWS.items():
        mask = light[cut]
        x = category[cut][mask]
        y = error[cut][mask]
        n = y.size
        count = np.bincount(x, minlength=len(labels))
        total = np.bincount(x, weights=abs(y), minlength=len(labels))
        signed = np.bincount(x, weights=y, minlength=len(labels))
        require(len(count) == len(labels) and count.sum() == n, "partition denominators")
        require(np.isclose(total.sum(), abs(y).sum(), rtol=1e-12, atol=1e-10), "partition error sum")
        for i, label in enumerate(labels):
            out.append(
                dict(
                    **key,
                    metric=metric,
                    window=window,
                    dimension=dimension,
                    category=label,
                    count=int(count[i]),
                    total=n,
                    share=float(count[i] / n),
                    contribution=float(total[i] / n),
                    conditional_mae=float(total[i] / count[i]) if count[i] else None,
                    conditional_bias=float(signed[i] / count[i]) if count[i] else None,
                )
            )
    return out


def pair_category(base_bad, arm_bad):
    return base_bad.astype(np.int8) + 2 * arm_bad


def level_partitions(key, h, pred, root, end_mismatch, quarter, light):
    a, b = regime(h), regime(pred)
    error = pred - h
    rows = []
    for dimension, labels, category in (
        ("root_entry", ROOT, root[:, None]),
        ("water_regime", names(REGIME, REGIME), 3 * a + b),
        ("root_teacher_water", names(ROOT, REGIME), 3 * root[:, None] + a),
        ("year_quarter", QUARTER, quarter[:, None]),
        ("first_root_disagreement", ONSET, onset(end_mismatch)[:, None]),
    ):
        rows.extend(partition(key, "level", dimension, labels, category, error, light))
    return rows


def response_partitions(key, h, pred, base_h, base_pred, root, base_root, end_mismatch, base_mismatch, quarter, light):
    a, b = regime(h), regime(pred)
    a0, b0 = regime(base_h), regime(base_pred)
    teacher_pair = np.where(a0 == a, a, 3)
    water_match = pair_category(a0 != b0, a != b)
    roots_match = pair_category(base_root != 0, root != 0)
    error = (pred - base_pred) - (h - base_h)
    rows = []
    for dimension, labels, category in (
        ("root_pair", PAIR, roots_match[:, None]),
        ("water_pair", names(TEACHER_PAIR, PAIR), 4 * teacher_pair + water_match),
        ("root_water_pair", names(PAIR, PAIR), 4 * roots_match[:, None] + water_match),
        ("year_quarter", QUARTER, quarter[:, None]),
        ("first_root_disagreement", ONSET, onset(end_mismatch | base_mismatch)[:, None]),
    ):
        rows.extend(partition(key, "response", dimension, labels, category, error, light))
    return rows


def layers_and_events(key, reset, actual, predicted, a_enter, b_enter, error, light):
    a_loss = first_losses(actual > 0)
    b_loss = first_losses(predicted > 0)
    daily_n = light.sum(axis=1).reshape(-1, YEAR)
    daily_error = (abs(error) * light).sum(axis=1).reshape(-1, YEAR)
    layers, events = [], []
    for window, cut in WINDOWS.items():
        start, stop = cut.start // YEAR, cut.stop // YEAR
        for i in np.flatnonzero(reset > 0):
            a = a_loss[start:stop, i]
            b = b_loss[start:stop, i]
            ac, bc = a_enter[cut, i], b_enter[cut, i]
            both = (a < YEAR) & (b < YEAR)
            missing, extra = ac & ~bc, bc & ~ac
            layers.append(
                dict(
                    **key,
                    window=window,
                    layer=int(i + 1),
                    count=len(ac),
                    years=len(a),
                    missing=float(missing.mean()),
                    extra=float(extra.mean()),
                    mismatch=float((ac != bc).mean()),
                    teacher_first_loss=float((a < YEAR).mean()),
                    predicted_first_loss=float((b < YEAR).mean()),
                    earlier=float((b < a).mean()),
                    later=float((b > a).mean()),
                    both_same=float((both & (a == b)).mean()),
                    neither=float(((a == YEAR) & (b == YEAR)).mean()),
                    predicted_only=float(((a == YEAR) & (b < YEAR)).mean()),
                    teacher_only=float(((a < YEAR) & (b == YEAR)).mean()),
                    both_observed=int(both.sum()),
                    teacher_day=float((a[a < YEAR] + 1).mean()) if (a < YEAR).any() else None,
                    predicted_day=float((b[b < YEAR] + 1).mean()) if (b < YEAR).any() else None,
                    timing_bias=float((b[both] - a[both]).mean()) if both.any() else None,
                    timing_mae=float(abs(b[both] - a[both]).mean()) if both.any() else None,
                )
            )
            for direction, mask in (("pred_earlier", b < a), ("teacher_earlier", a < b)):
                selected = np.flatnonzero(mask)
                for period, lo, hi in PERIODS:
                    n = 0
                    total = 0.0
                    nonempty = 0
                    for y in selected:
                        day = min(a[y], b[y])
                        segment = slice(max(day + lo, 0), min(day + hi, YEAR))
                        count = int(daily_n[start + y, segment].sum())
                        n += count
                        total += float(daily_error[start + y, segment].sum())
                        nonempty += bool(count)
                    events.append(
                        dict(
                            **key,
                            window=window,
                            layer=int(i + 1),
                            direction=direction,
                            period=period,
                            events=len(selected),
                            defined_events=nonempty,
                            count=n,
                            conditional_mae=total / n if n else None,
                        )
                    )
    return layers, events


def summarize(rows, dimensions, measures, totals):
    """Equal arm means within station, then equal station means per statistic."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[d] for d in dimensions)].append(r)
    result = []
    for k, part in groups.items():
        out = dict(zip(dimensions, k, strict=True))
        out.update(sites=len({r["site"] for r in part}), rows=len(part))
        out.update({n: sum(r[n] for r in part) for n in totals})
        for field in measures:
            by_site = defaultdict(list)
            for r in part:
                if r[field] is not None:
                    by_site[r["site"]].append(r[field])
            out[field] = mean(mean(v) for v in by_site.values()) if by_site else None
            out[field + "_sites"] = len(by_site)
            out[field + "_rows"] = sum(map(len, by_site.values()))
        result.append(out)
    return result


def reference(folder, digest, code):
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    require(r["archive"] == digest and r["source"] == code and r["gate"]["teacher_replay"], "B9 report provenance")
    entries = {}
    for metric, filename, value in (("level", "level_entries", "mae"), ("response", "response_entries", "error_abs")):
        file = folder / (filename + ".tsv")
        b8.audit.checked(file, r["files"][filename]["sha"])
        with file.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row["condition"] == "free" and row["period"] == "lit" and row.get("variable", "h") == "h":
                    k = (row["mode"], int(row["seed"]), row["site"], row["arm"], metric, row["window"])
                    require(k not in entries, "duplicate primary")
                    entries[k] = (int(row["count"]), float(row[value]))
    require(len(entries) == 58 * 6 * 9 * 3, "reference entries")
    return entries, r, seal["run"]


def check_primary(key, metric, error, light, expected):
    rows = []
    for window, cut in e.WINDOWS.items():
        k = (key["mode"], key["seed"], key["site"], key["arm"], metric, window)
        count, old_value = expected[k]
        actual = abs(error[cut][light[cut]]).mean()
        require(
            count == light[cut].sum() and np.isclose(actual, old_value, atol=1e-13, rtol=1e-11), ("primary readback", k)
        )
        rows.append(
            dict(
                **key,
                metric=metric,
                window=window,
                count=count,
                mae=float(actual),
                reference=old_value,
                abs_difference=float(abs(actual - old_value)),
            )
        )
    return rows


def run(args):
    cpu, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    bridge_trace.batch_parents.check_runtime(args, ids)
    old_sources = (*report.e.source_files(), "bridge_soil_report", "bridge_soil_roll_report")
    sources = (*old_sources, "bridge_soil_error")
    code = scripts(sources)
    require(all(os.getenv(k) == v for k, v in ENV.items()), "error diagnosis runtime")
    require(args.output.resolve().is_relative_to((args.root / report.fit.BASE).resolve()), "error output path")
    record, digest = report.e.archive.sealed(args.archive)
    mapped = report.e.archive.arrays(args.archive, record)
    for value in mapped.values():
        value._mmap.close()
    del mapped
    stamps = {k: (args.archive / v["file"]).stat().st_mtime_ns for k, v in record["files"].items()}
    prior, previous_record, previous_digest = reference(args.report, digest, scripts(old_sources))
    jobs = report.read_jobs(args, record, digest)
    require(
        all(previous_record["jobs"][f"{m}/{s}"]["report"] == j[2] for (m, s), j in jobs.items()),
        "B9 evaluation/report linkage",
    )
    partitions, layers, events, primary = [], [], [], []
    quarter = np.minimum((np.arange(e.DAYS) % YEAR) // 91, 3).astype(np.int8)
    for i, site in enumerate(record["sites"]):
        labels = e.read_site(args.archive, record, i)
        light = e.next_light(labels["swdown"])
        reset = labels["reset"]
        target = {arm: e.site_target(labels, j) for j, arm in enumerate(e.ARMS)}
        entry = {arm: root_entry(reset, t.roots) for arm, t in target.items()}
        source = record["receipts"][site]
        for (mode, seed), (folder, r, _) in jobs.items():
            ticket = read_json(folder / site / "site.json", r["receipts"][site])
            require(
                ticket["site"] == site
                and ticket["case"] == source["case"]
                and ticket["teacher"] == source["report"]
                and ticket["reference"] == source["reference"],
                "site provenance",
            )
            attempts = ticket["conditions"]["free"]
            require(tuple(attempts) == e.ARMS, "arm roster")
            preds, roots, misses = {}, {}, {}
            for arm, attempt in attempts.items():
                require(attempt["status"] == "ok", "sealed free failure")
                b8.validate_control(attempt["checks"])
                t = target[arm]
                packed = b8.checked_payload(folder / site, attempt["raw"], t)
                h, p = t.h, packed["h"]
                support = root_entry(reset, packed["roots"])
                roots[arm] = root_categories(entry[arm], support)
                misses[arm] = ((t.roots > 0) != (packed["roots"] > 0)).any(axis=1)
                preds[arm] = p
                key = dict(mode=mode, seed=seed, site=site, arm=arm)
                primary.extend(check_primary(key, "level", p - h, light, prior))
                partitions.extend(level_partitions(key, h, p, roots[arm], misses[arm], quarter, light))
                layer_rows, event_rows = layers_and_events(
                    key, reset, t.roots, packed["roots"], entry[arm], support, p - h, light
                )
                layers.extend(layer_rows)
                events.extend(event_rows)
                if arm != "base":
                    h0, p0 = target["base"].h, preds["base"]
                    primary.extend(check_primary(key, "response", (p - p0) - (h - h0), light, prior))
                    partitions.extend(
                        response_partitions(
                            key, h, p, h0, p0, roots[arm], roots["base"], misses[arm], misses["base"], quarter, light
                        )
                    )
        if i % 10 == 9 or i == 57:
            print(i + 1, site, round(process_time() - cpu, 2), flush=True)
    require(len(primary) == len(prior), "all primary checks")
    require(
        scripts(sources) == code
        and sha(args.report / "run.json") == previous_digest
        and sha(args.archive / "run.json") == digest
        and all((args.archive / record["files"][k]["file"]).stat().st_mtime_ns == stamp for k, stamp in stamps.items())
        and all(sha(folder / "run.json") == proof for folder, _, proof in jobs.values()),
        "input changed",
    )
    summaries = {
        "PARTITIONS": summarize(
            partitions,
            ("mode", "seed", "metric", "window", "dimension", "category"),
            ("share", "contribution", "conditional_mae", "conditional_bias"),
            ("count", "total"),
        ),
        "LAYERS": summarize(
            layers,
            ("mode", "seed", "window", "layer"),
            (
                "missing",
                "extra",
                "mismatch",
                "teacher_first_loss",
                "predicted_first_loss",
                "earlier",
                "later",
                "both_same",
                "neither",
                "predicted_only",
                "teacher_only",
                "teacher_day",
                "predicted_day",
                "timing_bias",
                "timing_mae",
            ),
            ("count", "years", "both_observed"),
        ),
        "EVENTS": summarize(
            events,
            ("mode", "seed", "window", "layer", "direction", "period"),
            ("conditional_mae",),
            ("count", "events", "defined_events"),
        ),
        "CHECK": summarize(
            primary, ("mode", "seed", "metric", "window"), ("mae", "reference", "abs_difference"), ("count",)
        ),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: b8.audit.save(args.output / ("BRIDGE_SOIL_ERROR_" + k + ".tsv"), v) for k, v in summaries.items()}
    for name, rows in (
        ("partition_entries", partitions),
        ("layer_entries", layers),
        ("event_entries", events),
        ("primary_checks", primary),
    ):
        files[name] = b8.audit.save(args.output / (name + ".tsv"), rows)
    r = dict(
        **ids,
        runtime=ident,
        source=code,
        archive=digest,
        reference=previous_digest,
        files=files,
        jobs={f"{m}/{s}": p for (m, s), (_, _, p) in jobs.items()},
        primary_max_abs=max(row["abs_difference"] for row in primary),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("complete", r["primary_max_abs"], r["cpu_s"], r["peak_mib"], flush=True)


if __name__ == "__main__":
    run(cli)
