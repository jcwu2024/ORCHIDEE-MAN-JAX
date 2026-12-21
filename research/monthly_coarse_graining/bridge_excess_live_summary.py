"""Rebuild six-year signed scores and compare B7b with both B3 and B6b using common sites."""

import argparse
from itertools import product
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time

import numpy as np

from . import bridge_excess_live as live
from . import bridge_floor_summary as prior
from . import bridge_report as audit
from .bridge_excess_live import cache, fit, floor, head, read, trace
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

FLOOR = "555bb33943e3bbaa36593b907eed70d41b6ecc3b872051223359d35f0d08db48"
MODES = ("old", "floor", "coupled")
SOURCES = live.SOURCES + ("bridge_floor_summary", "bridge_floor_addendum", "bridge_excess_live_summary")


def values(packet, valid):
    obs = packet["obs"]
    return dict(
        h=packet["humrel"][valid],
        q=1000 * packet["qsurf"][valid],
        GPP=obs[:, 0],
        Ra=obs[:, 4:].sum(1),
        AGB=obs[364::365, 2],
        BGB=obs[364::365, 3],
    )


def moments(truth, predicted, base):
    out = {}
    for field, x in truth.items():
        y = predicted[field]
        verify(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all() and x.size > 0, "invalid series")
        out[field + "_mae"] = float(np.abs(y - x).mean())
        out[field + "_bias"] = float((y - x).mean())
        if base:
            a, b = base
            delta, estimated = x - a[field], y - b[field]
            out[field + "_response_mae"] = float(np.abs(estimated - delta).mean())
            out[field + "_physical_abs"] = float(np.abs(delta).mean())
            out[field + "_predicted_abs"] = float(np.abs(estimated).mean())
    return out


def average_arms(rows):
    verify(len(rows) == 5, "incomplete arms")
    return {k: fmean(r[k] for r in rows if k in r) for k in rows[-1]}


def slot_index(slots, light):
    """Match the last two years of the head test exactly, moving from output to inlet."""
    days = np.arange(head.FIT_DAYS, head.N_DAYS)[:, None]
    ends = days * 48 + slots[head.FIT_DAYS :]
    keep = cache.light_after(light).ravel()[ends]
    return ends[keep], keep


def sampled(q, air, ends):
    return 1000 * (q.ravel()[ends + 1] - air.ravel()[ends])


def rebuild_site(seed, site, data, records, slots, frozen, rows):
    (old_path, old_run), (floor_path, floor_run), (new_path, new_run), (h_path, h_run) = records
    case, folder, row, ticket = floor.b3_site(data, site, old_path, old_run)
    air = np.asarray(case.days.air.qair)
    sw = np.asarray(case.days.air.swdown)
    valid = sw > 1e-8
    valid[0, 0] = False
    ends, keep = slot_index(slots, sw)
    entry = floor_run["results"][site]
    new = read_json(new_path / site / "site.json", new_run["receipts"][site])
    verify(
        entry["source"] == row
        and entry["status"] == "ok"
        and new["site"] == site
        and new["case"] == row["case"]
        and new["report"] == row["report"]
        and new["reference"] == row["arms"]
        and tuple(new["arms"]) == cache.ARMS,
        "site contract",
    )
    a = trace.package.read_npz(floor_path / f"{site}.npz", entry["npz_sha"])
    h = trace.package.read_npz(h_path / f"{site}.npz", h_run["receipts"][site])
    np.testing.assert_array_equal(a["qair"], air)
    np.testing.assert_array_equal(a["clock"], case.days.end_clock)
    verify(set(h) == set(cache.ARMS), "incomplete floor supply")
    levels = {m: [] for m in (*MODES, "fixed")}
    obs = {m: {} for m in MODES}
    bases, ref = {}, {}
    key = dict(seed=seed, site=site, cohort=audit.cohort(site))
    for i, arm in enumerate(cache.ARMS):
        attempt = new["arms"][arm]
        if attempt["status"] != "ok":
            verify(attempt["status"] == "failed" and attempt["reason"], "undocumented failure")
            rows["ATTEMPTS"].append(dict(**key, arm=arm, status="failed", reason=attempt["reason"]))
            continue
        actual, z = trace.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(z["obs"], a[f"physical.{arm}.obs"])
        ref[arm] = z["obs"]
        baseline = ticket["arms"][arm]
        for state in (baseline, attempt, entry["arms"][arm]):
            np.testing.assert_array_equal(state["params"], actual)
        verify(attempt["parent"] == baseline["sha"] == entry["arms"][arm]["B3"], "different forecast")
        old = read.load_forecast(old_path / site / (arm + ".npz"), baseline, case)
        y = read.load_forecast(new_path / site / (arm + ".npz"), attempt, case)
        check = floor.floor_check(y["qsurf"], y["column.qsurf"], air, case.state.fast.qsurf)
        verify(check == attempt["lower"] and not check["negative"], "live humidity")
        alt = dict(humrel=h[arm], qsurf=a[f"floor.{arm}.qsurf"], obs=a[f"floor.{arm}.obs"])
        np.testing.assert_array_equal(h[arm][0, 0], case.state.fast.humrel)
        verify(h[arm].shape == sw.shape and np.isfinite(h[arm]).all(), "supply shape")
        rows["ATTEMPTS"].append(
            dict(
                **key,
                arm=arm,
                status="ok",
                reason="",
                sha=attempt["sha"],
                max_carbon_residual=max(attempt["closure"].values()),
                below=check["negative"],
                negative_days=attempt["negative_days"],
                light_steps=int(valid.sum()),
                matched_sample=int(keep.sum()),
                old_cpu_s=baseline["timing"]["cpu_s"],
                floor_cpu_s=entry["arms"][arm]["timing"]["cpu_s"],
                live_cpu_s=attempt["timing"]["cpu_s"],
            )
        )
        if arm != "base" and not bases:
            continue
        truth = values(z, valid)
        truth["sampled_q"] = sampled(z["qsurf"], air, ends)
        for m, v in (("old", old), ("floor", alt), ("coupled", y), ("fixed", None)):
            if v is None:
                x = {"sampled_q": frozen[i][keep]}
                target = {"sampled_q": truth["sampled_q"]}
            else:
                obs[m][arm] = v["obs"]
                x = values(v, valid)
                x["sampled_q"] = sampled(v["qsurf"], air, ends)
                target = truth
            levels[m].append(moments(target, x, bases.get(m)))
            if arm == "base":
                bases[m] = target, x
    if len(ref) != 5:
        return
    for m in MODES:
        measured = floor.b.error_channels(ref, obs[m])["metrics"]
        expected = entry["floor_score"]["metrics"] if m == "floor" else new["scores"][m]
        verify(measured == expected, "recomputed carbon score")
        if m == "old":
            verify(measured == entry["baseline_score"]["metrics"], "floor baseline")
        independent = audit.raw_score(ref, obs[m])
        for k, value in zip(("A", "D"), independent, strict=True):
            audit.close(measured[k], value, "calendar reduction")
        fields = average_arms(levels[m])
        if m == "coupled":
            fields.update({"fixed_" + k: v for k, v in average_arms(levels["fixed"]).items()})
        rows["SITES"].append(dict(**key, mode=m, **measured, **fields))


def compare(rows, sites):
    values = {(r["seed"], r["site"], r["mode"]): r for r in rows}
    verify(len(values) == len(rows), "duplicate record")
    fields = [k for k in rows[0] if k not in ("seed", "site", "cohort", "mode") and not k.startswith("fixed_")]
    results = []
    for name in ("all58", "long8", "other50"):
        group = [s for s in sites if name == "all58" or audit.cohort(s) == name]
        for seeds in ((43,), (71,), head.SEEDS):
            common = [s for s in group if all((i, s, m) in values for i, m in product(seeds, MODES))]
            label = str(seeds[0]) if len(seeds) == 1 else "both"
            for field in fields:

                def matched(m, key):
                    return np.asarray([fmean(values[i, s, m][key] for i in seeds) for s in common])

                x = {m: matched(m, field) for m in MODES}
                record = dict(
                    cohort=name,
                    seed=label,
                    metric=field,
                    n=len(common),
                    expected=len(group),
                    missing=",".join(s for s in group if s not in common),
                )
                if common:
                    record.update({m: float(v.mean()) for m, v in x.items()})
                    for m in MODES[:2]:
                        delta = x["coupled"] - x[m]
                        record[m + "_change"] = float(delta.mean())
                        record[m + "_lower"] = int((delta < 0).sum())
                        record[m + "_higher"] = int((delta > 0).sum())
                    if field.startswith("sampled_q"):
                        record["fixed"] = float(matched("coupled", "fixed_" + field).mean())
                results.append(record)
    return results


def decision(pairs):
    selected = [r for r in pairs if r["cohort"] == "all58" and r["seed"] != "both" and r["metric"] in ("A", "D")]
    verify(
        {(r["seed"], r["metric"]) for r in selected} == set(product(("43", "71"), ("A", "D"))) and len(selected) == 4,
        "primary groups",
    )
    return all(r["n"] == r["expected"] == 58 and r["old_change"] < 0 and r["old_lower"] > 29 for r in selected)


def run(args):
    from . import bridge_floor_addendum as supply

    start, t = process_time(), perf_counter()
    process, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    source = scripts(SOURCES)
    data = trace.inputs(args.root, ident)
    base = args.root / cache.fit.BASE
    b6 = read_json(base / "floor/summary.json", FLOOR)
    slots = head.slots(data.rows)
    evidence = {}
    rows = dict(ATTEMPTS=[], SITES=[], CONTROLS=[])
    for seed in head.SEEDS:
        old = base / "trace/extended" / str(seed)
        history, d0 = read.trace_receipt(old, ident, data, "extended", seed, False)
        fdir = base / f"floor/seed{seed}"
        d1 = b6["inputs"][str(seed)]
        f = read_json(fdir / "run.json", d1)
        path = base / "excess/live" / str(seed)
        current, d2 = live.sealed(path, seed)
        hdir = base / "floor_supply" / str(seed)
        h, d3 = supply.sealed(hdir, seed)
        verify(
            current["trace"] == d0
            and h["floor"] == d1
            and current["checkpoint"] == history["checkpoint"] == f["checkpoint"] == h["checkpoint"]
            and current["runtime"] == ident
            and current["sites"] == history["sites"] == f["sites"]
            and current["head"] == live.candidate(args.root, seed, history["checkpoint"], data.rows)[1],
            "unmatched comparison",
        )
        fit_dir = base / "excess/fit" / str(seed)
        fixed, df = fit.sealed(fit_dir, seed)
        verify(df == live.RECEIPTS[seed], "changed head")
        frozen = trace.package.read_npz(fit_dir / "predictions.npz", fixed["predictions"]["sha"])["coupled"]
        evidence[str(seed)] = dict(old=d0, floor=d1, coupled=d2, supply=d3, fixed=df)
        rows["CONTROLS"].extend(prior.read_control(path, seed, data, old, history, current))
        for i, s in enumerate(current["sites"], 1):
            records = ((old, history), (fdir, f), (path, current), (hdir, h))
            rebuild_site(seed, s, data, records, slots[s], frozen[fixed["sites"].index(s)], rows)
            if i % 10 == 0:
                print(seed, i, round(process_time() - start, 2), flush=True)
        for mode, field, target in (
            ("old", "sampled_q_mae", "old_level_mae"),
            ("old", "sampled_q_response_mae", "old_response_mae"),
            ("coupled", "fixed_sampled_q_mae", "coupled_level_mae"),
            ("coupled", "fixed_sampled_q_response_mae", "coupled_response_mae"),
        ):
            matched = [r[field] for r in rows["SITES"] if r["seed"] == seed and r["mode"] == mode]
            if len(matched) == 58:
                audit.close(fmean(matched), fixed["gate"][target], "matched B7a sample")
    verify(len(rows["ATTEMPTS"]) == 580 and source == scripts(SOURCES), "incomplete run")
    rows["PAIRS"] = compare(rows["SITES"], sorted(data.rows))
    passed = decision(rows["PAIRS"])
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: audit.save(args.output / f"BRIDGE_EXCESS_B_{k}.tsv", v) for k, v in rows.items()}
    r = dict(
        **ids,
        runtime=ident,
        source=source,
        protocol=head.PROTOCOL,
        inputs=evidence,
        files=files,
        passed=passed,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - t,
        peak_mib=process.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(passed, r["cpu_s"], r["peak_mib"], files, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output", "cache"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())
