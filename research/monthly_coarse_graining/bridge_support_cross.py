"""Cross entering root support and current-step wetness on sealed free rollouts."""

import argparse
import os
from collections import defaultdict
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
MODES = ("old", "paired")
SEEDS = (43, 71)
COMBINATIONS = ("TT", "NN", "TN", "NT")
ATOL = 1e-8
ROOT_ATOL = 1e-10


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_soil_archive as archive
from . import bridge_soil_eval as e
from . import bridge_soil_report as report
from . import bridge_soil_roll_eval as roll_eval
from . import bridge_soil_roll_fit as roll_fit
from . import bridge_trace as trace
from . import root_replay
from .compact_audit import read_json, sha
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

require = e.require
WINDOWS = {k: v for k, v in e.WINDOWS.items() if k != "full"}
SOURCES = tuple(
    dict.fromkeys((*e.source_files(), *roll_eval.source_files(), "bridge_soil_report", "bridge_support_cross"))
)


def enter_daily(reset, ends, annual):
    """Use each trajectory's own previous daily end; verify these seams after replay."""
    return jnp.where(annual[:, None], reset, jnp.concatenate((reset[None], ends[:-1]), axis=0))


def cross(reset, teacher_end, net_end, teacher_profile, net_profile, annual):
    """One pair of own root scans; cross only the current profile, never carry crossed roots."""
    step = jax.vmap(root_replay._step)
    teacher = enter_daily(reset, teacher_end, annual)
    neural = enter_daily(reset, net_end, annual)

    def advance(roots, profile):
        t, n = roots
        pt, pn = profile
        rt, (tt, gt) = step(t, pt)
        rn, (nn, gn) = step(n, pn)
        _, (tn, _) = step(t, pn)
        _, (nt, _) = step(n, pt)
        missing = ((t != 0) & (n == 0)).any(axis=1)
        extra = ((t == 0) & (n != 0)).any(axis=1)
        return (rt, rn), (tt, nn, tn, nt, gt, gn, missing, extra, 0.5 * jnp.abs(t - n).sum(axis=1))

    ends, values = jax.lax.scan(
        advance, (teacher, neural), (teacher_profile.swapaxes(0, 1), net_profile.swapaxes(0, 1))
    )
    return ends, tuple(v.swapaxes(0, 1) for v in values)


def compare(x, y, name, thresholds=(), atol=ATOL):
    require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), (name, "shape/finite"))
    error = float(np.abs(x - y).max(initial=0))
    require(error <= atol, (name, "continuous difference", error))
    for threshold in thresholds:
        require(np.array_equal(x > threshold, y > threshold), (name, "positive gate disagreement", threshold))
    return dict(elements=x.size, max_abs=error, gates=len(thresholds))


def packet_control(target, pred, raw):
    packed = e.packet(target, pred)
    checks = {}
    for k in packed:
        if k in ("profile_zero", "profile_switch"):
            np.testing.assert_array_equal(packed[k], raw[k])
            checks[k] = dict(elements=packed[k].size, max_abs=0.0, gates=1)
        else:
            gates = (0, e.GATE) if k == "h" else (0,) if k == "roots" else ()
            checks[k] = compare(packed[k], raw[k], k, gates)
    np.testing.assert_array_equal(packed["mc"] < e.day.WILT, raw["mc"] < e.day.WILT)
    checks["mc"]["gates"] += 1
    return checks


def own_control(target, pred, ends, values):
    tt, nn, tn, nt, gt, gn, missing, extra, _ = values
    checks = {}
    for label, y, x, gates in (
        ("TT_h", target.h, tt, (e.GATE,)),
        ("NN_h", pred.h, nn, (e.GATE,)),
        ("TT_roots", target.roots, ends[0], (0,)),
        ("NN_roots", pred.roots, ends[1], (0,)),
        ("TT_growth", target.growth, gt, (0,)),
        ("NN_growth", pred.growth, gn, (0,)),
    ):
        checks[label] = compare(y, x, label, gates, ROOT_ATOL)
    same = ~(missing | extra)
    # With identical entering support, normalization uses the same candidate;
    # on an all-dry candidate the resulting supply is zero for either weight vector.
    np.testing.assert_array_equal(nn[same], tn[same])
    np.testing.assert_array_equal(tt[same], nt[same])
    checks["same_support"] = dict(elements=2 * int(same.sum()), max_abs=0.0, gates=0)
    return checks


def measures(key, h, base, light, extra):
    """All per-arm rows have the B8 emitting-step mask; response uses its own base trajectory."""
    rows = []
    support_missing, support_extra, tv = extra
    for window, cut in WINDOWS.items():
        masks = {"all": np.ones_like(light[cut], bool), "lit": light[cut]}
        for period, mask in masks.items():
            n = int(mask.sum())
            require(n > 0, "empty B8 window")
            actual = h["TT"][cut][mask]
            for metric in ("level",) if base is None else ("level", "response"):
                reference = actual if metric == "level" else actual - base["TT"][cut][mask]
                for combo, y in h.items():
                    value = y[cut][mask]
                    if metric == "response":
                        value = value - base[combo][cut][mask]
                    err = value - reference
                    rows.append(
                        dict(
                            **key,
                            window=window,
                            period=period,
                            metric=metric,
                            combo=combo,
                            count=n,
                            mae=float(np.mean(abs(err))),
                            bias=float(np.mean(err)),
                            zero_response=float(np.mean(abs(reference))) if metric == "response" else None,
                            support_missing=float(support_missing[cut][mask].mean()),
                            support_extra=float(support_extra[cut][mask].mean()),
                            support_mismatch=float((support_missing | support_extra)[cut][mask].mean()),
                            entering_root_tv=float(tv[cut][mask].mean()),
                        )
                    )
    return rows


def load_inputs(root, ident, record, digest, seed):
    base = root / archive.BASE
    old_path = base / "eval" / "old" / str(seed)
    paired_path = base / "roll" / "eval" / "paired" / str(seed)
    old_report, old_receipt = e.sealed(old_path)
    paired_report, paired_receipt = roll_eval.sealed(paired_path)
    data = trace.inputs(root, ident)
    p_old, n_old, old_checkpoint = trace.weights(root, ident, data, "extended", seed)
    fit, fit_receipt = roll_fit.verified(root, "paired", seed)
    paired_checkpoint = dict(report=fit_receipt, **fit["epochs"][-1]["checkpoint"])
    require(tuple(sorted(data.rows)) == tuple(record["sites"]) and data.evidence == record["selection"], "old domain")
    require(fit["archive"] == digest and fit["runtime"] == ident, "paired fit domain")
    for mode, r, ck in (("old", old_report, old_checkpoint), ("paired", paired_report, paired_checkpoint)):
        require(
            r["mode"] == mode
            and r["seed"] == seed
            and not r["pilot"]
            and r["sites"] == record["sites"]
            and r["runtime"] == ident
            and r["archive"] == digest
            and r["checkpoint"] == ck,
            "sealed free prediction identity",
        )
    p_new = roll_fit.restore(root / roll_fit.BASE / "fit" / "paired" / str(seed), fit)
    models = {"old": jax.device_put((p_old, n_old)), "paired": jax.device_put((p_new, e.day.normalization(record)))}
    jobs = {"old": (old_path, old_report, old_receipt), "paired": (paired_path, paired_report, paired_receipt)}
    return data, models, jobs


def old_site_inputs(case, payload, source):
    require(case.origin["case"] == source["case"] and int(case.state.clock) == 35040, "old physical case")
    weather = np.asarray(e.net.atmosphere(case.days))
    qair = np.asarray(case.days.air.qair)
    annual = np.asarray(case.days.new_year)
    np.testing.assert_array_equal(weather, payload["weather"])
    np.testing.assert_array_equal(np.asarray(case.days.air.swdown), payload["swdown"])
    np.testing.assert_array_equal(annual, np.arange(e.DAYS) % 365 == 0)
    np.testing.assert_array_equal(np.asarray(case.days.end_clock), 35040 + 48 * np.arange(1, e.DAYS + 1))
    initial = e.State(payload["initial_mc"], payload["reset"], payload["initial_h"])
    np.testing.assert_array_equal(case.state.fast.soil.soil.mc, initial.mc)
    np.testing.assert_array_equal(case.site.initial_roots, initial.roots)
    np.testing.assert_array_equal(case.state.fast.humrel, initial.h)
    return jax.device_put((e.net.initial_vector(case.state), weather, qair, initial, annual))


def read_tickets(site, source, jobs):
    tickets = {}
    for mode, (path, r, _) in jobs.items():
        t = read_json(path / site / "site.json", r["receipts"][site])
        require(
            t["site"] == site
            and t["case"] == source["case"]
            and t["teacher"] == source["report"]
            and t["reference"] == source["reference"]
            and tuple(t["conditions"]["free"]) == e.ARMS,
            "site proof",
        )
        tickets[mode] = t["conditions"]["free"]
    return tickets


def run_seed(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    require(
        args.cpu in (12, 16) and args.seed in SEEDS and all(os.getenv(k) == v for k, v in ENV.items()), "local CPU lane"
    )
    base = args.root / archive.BASE
    require(args.output.resolve() == (base / "cross" / str(args.seed)).resolve(), "cross output")
    archive_path = base / "archive"
    record, digest = archive.sealed(archive_path)
    maps = archive.arrays(archive_path, record)
    for value in maps.values():
        archive.close_mapping(value)
    require(record["runtime"] == ident, "archive runtime")
    data, models, jobs = load_inputs(args.root, ident, record, digest, args.seed)
    builds = {}
    old = e.Kernel(e.old_rollout, "old", builds)
    new = e.Kernel(e.rollout, "paired", builds)
    encoder = e.Kernel(e.net.encode, "weather", builds)
    replay = e.Kernel(cross, "cross", builds)
    args.output.mkdir(parents=True, exist_ok=False)
    source = scripts(SOURCES)
    attempts, entries, controls = [], [], []
    for i, site in enumerate(record["sites"]):
        payload = e.read_site(archive_path, record, i)
        annual = np.arange(e.DAYS) % 365 == 0
        source_row = record["receipts"][site]
        dev = old_site_inputs(data.case(site, 6), payload, source_row)
        vector, weather, qair, initial_dev, year_dev = dev
        initial = e.State(payload["initial_mc"], payload["reset"], payload["initial_h"])
        light = e.next_light(payload["swdown"])
        code, _ = encoder(*models["paired"], jax.device_put(payload["weather"]))
        tickets = read_tickets(site, source_row, jobs)
        bases = {}
        for j, arm in enumerate(e.ARMS):
            target = e.site_target(payload, j)
            truth = e.previous(initial, target)
            plant = jax.device_put(payload["plant"][j])
            np.testing.assert_array_equal(payload["plant"][j, :, -1], annual)
            for mode in MODES:
                key = dict(mode=mode, seed=args.seed, site=site, arm=arm)
                ticket = tickets[mode][arm]
                attempts.append(dict(**key, status=ticket["status"], reason=ticket.get("reason", "")))
                if ticket["status"] != "ok":
                    require(ticket["status"] == "failed" and ticket["reason"], "sealed failure")
                    continue
                if mode == "old":
                    result, _ = old(
                        *models[mode],
                        e.OldSample(vector, weather, plant, qair),
                        initial_dev.roots,
                        initial_dev.h,
                        year_dev,
                    )
                    pred = jax.device_get(result)
                else:
                    p, norm = models[mode]
                    result, _ = new(
                        p,
                        code,
                        plant,
                        initial_dev,
                        jax.device_put(truth),
                        year_dev,
                        initial_dev.roots,
                        True,
                        False,
                        False,
                    )
                    pred, enter = jax.device_get(result)
                    for a, b in zip(
                        enter,
                        e.expected_entering(initial, truth, pred, annual, payload["reset"], False, False),
                        strict=True,
                    ):
                        np.testing.assert_array_equal(a, b)
                e.validate_pred(pred, e.DAYS, old=mode == "old")
                raw = report.checked_payload(jobs[mode][0] / site, ticket["raw"], target, old=mode == "old")
                checks = packet_control(target, pred, raw)
                ends, values = jax.device_get(
                    replay(payload["reset"], target.roots, pred.roots, target.profile, pred.profile, annual)[0]
                )
                checks.update(own_control(target, pred, ends, values))
                controls.extend(dict(**key, control=k, **v) for k, v in checks.items())
                h = dict(zip(COMBINATIONS, values[:4], strict=True))
                baseh = bases.get(mode)
                entries.extend(measures(key, h, baseh, light, values[6:]))
                if arm == "base":
                    bases[mode] = h
        if i % 5 == 4 or i == 57:
            print(args.seed, i + 1, site, round(process_time() - cpu, 2), flush=True)
        require(proc.memory_info().peak_wset < 2.5 * 2**30 and proc.cpu_affinity() == [args.cpu], "resource bound")
    require(len(attempts) == 58 * 5 * 2 and scripts(SOURCES) == source, "complete attempt/source")
    for path, r, receipt in jobs.values():
        require(sha(path / "run.json") == receipt, "changed original evidence")
    receipts = {
        k: trace_table(args.output / (k + ".tsv"), v)
        for k, v in (("attempts", attempts), ("entries", entries), ("checks", controls))
    }
    result = dict(
        **ids,
        runtime=ident,
        source=source,
        archive=digest,
        jobs={k: v[2] for k, v in jobs.items()},
        seed=args.seed,
        builds=builds,
        files=receipts,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), attempts=len(attempts)))
    print("complete", args.seed, result["cpu_s"], result["peak_mib"], flush=True)


def trace_table(path, rows):
    from . import bridge_read

    return bridge_read.save(path, rows)


def site_scores(entries, attempts):
    complete = defaultdict(set)
    for r in attempts:
        if r["status"] == "ok":
            complete[r["mode"], r["seed"], r["site"]].add(r["arm"])
    buckets = defaultdict(list)
    for r in entries:
        key = (r["mode"], r["seed"], r["site"])
        if complete[key] == set(e.ARMS):
            buckets[(*key, r["window"], r["period"], r["metric"], r["combo"])].append(r)
    result = []
    fields = ("mode", "seed", "site", "window", "period", "metric", "combo")
    for key, rows in buckets.items():
        arms = e.ARMS if key[-2] == "level" else e.ARMS[1:]
        require(len(rows) == len(arms) and {r["arm"] for r in rows} == set(arms), "complete station arms")
        result.append(
            dict(
                zip(fields, key, strict=True),
                arms=len(arms),
                steps=sum(r["count"] for r in rows),
                **{
                    k: mean(r[k] for r in rows) if rows[0][k] is not None else None
                    for k in (
                        "mae",
                        "bias",
                        "zero_response",
                        "support_missing",
                        "support_extra",
                        "support_mismatch",
                        "entering_root_tv",
                    )
                },
            )
        )
    return result


def summarize(sites):
    groups = defaultdict(dict)
    for row in sites:
        key = tuple(row[k] for k in ("mode", "seed", "window", "period", "metric"))
        groups[key].setdefault(row["site"], {})[row["combo"]] = row
    result = []
    for key, stations in groups.items():
        require(all(set(x) == set(COMBINATIONS) for x in stations.values()), "complete crossings")
        by_combo = {c: [rows[c]["mae"] for rows in stations.values()] for c in COMBINATIONS}
        nn, tn, nt = by_combo["NN"], by_combo["TN"], by_combo["NT"]
        root = [(n - t + u) / 2 for n, t, u in zip(nn, tn, nt, strict=True)]
        wet = [(n - u + t) / 2 for n, t, u in zip(nn, tn, nt, strict=True)]
        interaction = [n - t - u for n, t, u in zip(nn, tn, nt, strict=True)]
        result.append(
            dict(
                zip(("mode", "seed", "window", "period", "metric"), key, strict=True),
                sites=len(stations),
                **{c: mean(v) for c, v in by_combo.items()},
                TN_lower=sum(t < n for n, t in zip(nn, tn, strict=True)),
                NT_lower=sum(u < n for n, u in zip(nn, nt, strict=True)),
                TN_higher=sum(t > n for n, t in zip(nn, tn, strict=True)),
                NT_higher=sum(u > n for n, u in zip(nn, nt, strict=True)),
                support_mismatch=mean(rows["NN"]["support_mismatch"] for rows in stations.values()),
                root_shapley=mean(root),
                profile_shapley=mean(wet),
                interaction=mean(interaction),
                **zero_comparison(by_combo, stations, key[-1]),
            )
        )
    return result


def zero_comparison(by_combo, stations, metric):
    zero = [r["NN"]["zero_response"] for r in stations.values()] if metric == "response" else []
    out = dict(zero_response=mean(zero) if zero else None)
    for c in COMBINATIONS[1:]:
        out[c + "_below_zero"] = sum(a < b for a, b in zip(by_combo[c], zero, strict=True)) if zero else None
    return out


def verify_primary(base, sites, lane_reports):
    import csv

    references = {}
    receipts = {}
    for mode, folder, prefix in (
        ("old", base / "report", "BRIDGE_SOIL_EVAL"),
        ("paired", base / "roll" / "report", "BRIDGE_SOIL_ROLL_EVAL"),
    ):
        seal = read_json(folder / "complete.json")
        r = read_json(folder / "run.json", seal["run"])
        require(all(lane_reports[s]["archive"] == r["archive"] for s in SEEDS), "original score archive")
        for seed in SEEDS:
            require(r["jobs"][f"{mode}/{seed}"]["report"] == lane_reports[seed]["jobs"][mode], "original score prediction")
        file = folder / (prefix + "_SITES.tsv")
        proof = r["files"]["sites"]
        require(sha(file) == proof["sha"], "original score table changed")
        with file.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        require(len(rows) == proof["count"], "original score table denominator")
        for row in rows:
            if row["mode"] == mode and row["condition"] == "free" and row["window"] in WINDOWS:
                references[mode, int(row["seed"]), row["site"], row["window"]] = row
        receipts[mode] = seal["run"]
    maximum = 0.0
    checked = 0
    for row in sites:
        if row["combo"] != "NN" or row["period"] != "lit":
            continue
        ref = references[tuple(row[k] for k in ("mode", "seed", "site", "window"))]
        error = abs(row["mae"] - float(ref[row["metric"]]))
        maximum = max(maximum, error)
        checked += 1
        require(error <= ATOL, "NN primary score reproduction")
        if row["metric"] == "response":
            error = abs(row["zero_response"] - float(ref["zero_response"]))
            maximum = max(maximum, error)
            checked += 1
            require(error <= ATOL, "zero response reproduction")
    return dict(reports=receipts, max_abs=maximum, checks=checked)


def run_summary(args):
    import csv

    import psutil

    t, c = perf_counter(), process_time()
    proc = psutil.Process()
    base = args.root / archive.BASE / "cross"
    require(args.output.resolve() == (base / "summary").resolve(), "summary output")
    all_rows = defaultdict(list)
    receipts = {}
    lane_reports = {}
    for seed in SEEDS:
        path = base / str(seed)
        seal = read_json(path / "complete.json")
        record = read_json(path / "run.json", seal["run"])
        require(
            record["seed"] == seed and record["source"] == scripts(SOURCES) and seal["attempts"] == 580, "lane seal"
        )
        receipts[str(seed)] = seal["run"]
        lane_reports[seed] = record
        for k, v in record["files"].items():
            file = path / (k + ".tsv")
            require(sha(file) == v["sha"], "lane table changed")
            with file.open(encoding="utf8") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            require(len(rows) == v["count"], "lane rows")
            for row in rows:
                row["seed"] = int(row["seed"])
                for col in ("count", "elements", "gates"):
                    if col in row:
                        row[col] = int(row[col])
                for col in (
                    "mae",
                    "bias",
                    "zero_response",
                    "support_missing",
                    "support_extra",
                    "support_mismatch",
                    "entering_root_tv",
                    "max_abs",
                ):
                    if col in row:
                        row[col] = float(row[col]) if row[col] else None
            all_rows[k].extend(rows)
    sites = site_scores(all_rows["entries"], all_rows["attempts"])
    primary = verify_primary(args.root / archive.BASE, sites, lane_reports)
    summary = summarize(sites)
    require(len(all_rows["attempts"]) == 1160, "four prediction attempts")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: trace_table(args.output / (k + ".tsv"), v) for k, v in (("sites", sites), ("summary", summary))}
    result = dict(
        source=scripts(SOURCES),
        lanes=receipts,
        primary=primary,
        files=files,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print("summary", result["cpu_s"], flush=True)


if __name__ == "__main__":
    run_summary(cli) if cli.summary else run_seed(cli)
