"""Seasonal conditional-water check of the paired margin-loss experiment.

The annual rollout starts once and consumes prescribed exchange at every step.
Only the two original development sites determine normalization. Water amounts
are mm, moisture/supply/limit are dimensionless, and switch counts are steps.
Potential-weighted limit error is an exposure proxy, not predicted evaporation.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from .delivery_capture import sha, verify
from .horizon_metrics import _steps, summarize

SEEDS = (17, 41, 83)
GROUPS = "CPR"
PERIODS = {"fit": (0, 84), "rewet": (84, 101), "later": (101, 365), "full": (0, 365)}


def _slice(tree, end):
    if isinstance(tree, dict):
        return {k: v[:end] for k, v in tree.items()}
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(_slice(v, end) for v in tree))
    return tree[:end]


def _arrays(f, labels, q, out):
    n = len(q)
    verify(n == 365 and np.shape(q) == (365, 48, 13), "expected one 365-day rollout")
    fields = (
        "final_mc",
        "roots",
        "inlet_us",
        "dz",
        "sink",
        "humrel",
        "swdown",
        "under",
        "limit",
        "limit_out",
        "potential",
        "transpir",
        "runoff",
        "drain",
    )
    a = {k: np.asarray(f[k]) for k in fields}
    a.update(
        q=np.asarray(q),
        proposal=np.asarray(labels.proposal),
        alpha_mask=np.asarray(labels.alpha_mask),
        b_mask=np.asarray(labels.b_mask),
        mc=np.asarray(out.soil.mc),
        roots_out=np.asarray(out.soil.roots),
        us=np.asarray(out.soil.us),
        sink_out=np.asarray(out.sink),
        under_out=np.asarray(out.under),
        runoff_out=np.asarray(out.runoff),
        drain_out=np.asarray(out.drain),
        limit_out_model=np.asarray(out.limit),
        feasible=np.asarray(out.feasible),
        balance=np.asarray(out.balance),
    )
    nodes = {"final_mc", "roots", "inlet_us", "dz", "sink", "mc", "roots_out", "us", "sink_out"}
    for key, value in a.items():
        expected = (n, 48, 11) if key in nodes else (n, 48, 13) if key in ("q", "proposal") else (n, 48)
        verify(value.shape == expected and np.isfinite(value).all(), f"invalid seasonal {key}")
    return a


def _period(a, s, lo, hi):
    ix = slice(lo, hi)
    roots = s["root_error"][ix, -1]
    indices = np.flatnonzero(roots)
    edges = np.flatnonzero(np.diff(np.r_[False, roots, False]))
    mc = s["mc_error"][ix]
    return dict(
        days=hi - lo,
        mc_rmse=float(np.sqrt(np.mean(mc**2))),
        mc_max=float(np.max(np.abs(mc))),
        h_mae=float(np.mean(np.abs(s["h_error"][ix]))),
        root_steps=int(s["root_error"][ix].sum()),
        root_days=int(roots.sum()),
        first_root_day=int(lo + indices[0] + 1) if indices.size else None,
        longest_root_run_days=int(np.max(edges[1::2] - edges[::2])) if edges.size else 0,
        light_steps=int(s["light"][ix].sum()),
        light_gate_steps=int((s["gate"][ix] & s["light"][ix]).sum()),
        gate_steps=int(s["gate"][ix].sum()),
        missed_light_supply_steps=int(s["missed"][ix].sum()),
        false_light_supply_steps=int(s["false"][ix].sum()),
        limit_mae=float(np.mean(np.abs(s["limit_error"][ix]))),
        entry_limit_mae=float(np.mean(np.abs(s["entry_limit_error"][ix]))),
        potential_limit_exposure_mm=float(s["exposure"][ix].sum()),
        max_balance_mm=float(np.max(np.abs(a["balance"][ix]))),
        infeasible_steps=int((~a["feasible"][ix].astype(bool)).sum()),
        under_steps=int(a["under_out"][ix].astype(bool).sum()),
        under_errors=int((a["under_out"][ix] != a["under"][ix]).sum()),
        end_storage_gap_mm=float(s["storage_gap"][hi - 1, -1]),
        unmet_demand_mm=float(s["unmet"][ix].sum()),
        signed_take_gap_mm=float(s["take_gap"][ix].sum()),
        signed_runoff_gap_mm=float(s["runoff_gap"][ix].sum()),
        signed_drain_gap_mm=float(s["drain_gap"][ix].sum()),
    )


def seasonal(f, labels, q, out):
    """Report continuous seasonal periods and verify the original 101-day metrics."""
    a = _arrays(f, labels, q, out)
    s = _steps(a)
    periods = {name: _period(a, s, *bounds) for name, bounds in PERIODS.items()}
    reference = summarize(_slice(f, 101), _slice(labels, 101), q[:101], _slice(out, 101))
    candidate = {
        "full": _period(a, s, 0, 101),
        "early": _period(a, s, 0, 7),
        "dry": _period(a, s, 7, 84),
        "rewet": periods["rewet"],
        "fit": periods["fit"],
    }
    for period, expected in reference.items():
        verify(candidate[period].keys() == expected.keys(), f"prefix metrics keys {period}")
        for name, value in expected.items():
            actual = candidate[period][name]
            if value is None:
                verify(actual is None, f"prefix {period} {name}")
            else:
                verify(np.isclose(actual, value, rtol=1e-12, atol=1e-12), f"prefix {period} {name}")
    return periods


def validate_fit(folder, inputs, physics):
    """Verify the frozen training schedule, starts, trace, source and weights."""
    from .fit_water import scripts

    path = folder / "run.json"
    raw = path.read_bytes()
    info = json.loads(raw)
    snapshot = (folder / "schedule.json").read_bytes()
    verify(sha(snapshot) == info["schedule_snapshot"], "schedule snapshot")
    schedule = json.loads(snapshot)
    verify(
        info["arm"] == "feedback"
        and info["seeds"] == list(SEEDS)
        and info["fit_days"] == [84, 7]
        and info["block_days"] == 7
        and info["updates"] == 360
        and info["rate"] == 5e-4,
        "training schedule",
    )
    verify(
        info["inputs"] == inputs == schedule["inputs"] and info["physics"] == physics == schedule["physics"],
        "training input or physics identity",
    )
    verify(
        info["scripts"] == scripts(tuple(info["scripts"]))
        and schedule["scripts"] == scripts(tuple(schedule["scripts"])),
        "training source fingerprints",
    )
    verify(info["contrasts"] == {"C": [0.0, 0.0], "P": [1.0, 0.0], "R": [0.0, 1.0]}, "contrast schedule")
    verify(
        set(info["starts"]) == {f"feedback_{s}" for s in SEEDS}
        and set(info["trials"]) == {f"feedback_{s}_{g}" for s in SEEDS for g in GROUPS},
        "incomplete training",
    )
    verify(
        info["columns"]
        == [
            "loss",
            "gradient_norm",
            "original",
            "flux",
            "cumulative",
            "state",
            "balance_mm",
            "infeasible",
            "post",
            "raw",
            "wall_s",
            "cpu_s",
        ],
        "trace columns",
    )
    for i, seed in enumerate(SEEDS):
        prefix = f"feedback_{seed}"
        start = info["starts"][prefix]
        verify(
            start["order"] == GROUPS[i:] + GROUPS[:i]
            and start["checkpoint"] == schedule["starts"][prefix]["checkpoint"],
            "common start",
        )
        verify(sha((Path(info["fit"]) / (prefix + "_start.npz")).read_bytes()) == start["checkpoint"], "start digest")
        first = []
        for group in GROUPS:
            key = f"{prefix}_{group}"
            trial = info["trials"][key]
            verify(trial["seed"] == seed and trial["group"] == group, f"trial identity {key}")
            if trial["failed_at"]:
                continue
            trace = folder / f"{key}_trace.npy"
            verify(
                sha(trace.read_bytes()) == trial["trace"]
                and sha((folder / f"{key}.npz").read_bytes()) == trial["final"],
                f"trial fingerprints {key}",
            )
            x = np.load(trace, allow_pickle=False)
            verify(
                x.shape == (360, 12)
                and np.isfinite(x).all()
                and trial["updates"] == 360
                and np.array_equal(x[0, :10], trial["first"])
                and np.array_equal(x[-1, :10], trial["last"])
                and np.all(np.diff(x[:, -2:], axis=0) >= 0)
                and np.max(x[:, 6]) < 1e-8
                and np.all(x[:, 7] == 0),
                f"trace values {key}",
            )
            first.append(x[0, 2:10])
        if len(first) == 3:
            for values in first[1:]:
                np.testing.assert_array_equal(first[0], values)
    return info, sha(raw)


def profile_comparison(folder, info, profile):
    """Compare all 360 original-loss checks and 13 final parameter leaves."""
    from .active_profile import compare_arrays, read_arrays

    meta = json.loads((profile / "run.json").read_bytes())
    key = "feedback_17_C"
    trial = info["trials"][key]
    verify(
        not trial["failed_at"]
        and len(meta["rows"]) == 360
        and meta["chain"]
        and meta["arm"] == "feedback"
        and meta["weights_sha"] == info["starts"]["feedback_17"]["checkpoint"]
        and meta["inputs"] == info["inputs"]
        and meta["physics"] == info["physics"]
        and meta["flags"]["PJRT_NPROC"] == "1",
        "independent profile identity",
    )
    verify(
        all(meta[k] == info[k] for k in ("git", "python", "platform", "jax", "numpy", "optax", "precision", "backend"))
        and all(meta["flags"][k] == value for k, value in info["environment"].items())
        and not meta["remat"],
        "independent profile environment",
    )
    verify(sha((profile / "result.npz").read_bytes()) == meta["result"], "profile result digest")
    trace = np.load(folder / f"{key}_trace.npy", allow_pickle=False)[:, [0, 1, 3, 4, 5, 6, 7]]
    other = np.asarray([row["stats"] for row in meta["rows"]])
    verify(trace.shape == other.shape == (360, 7), "profile trace shape")
    with np.load(folder / f"{key}.npz", allow_pickle=False) as z:
        params = [z[f"arr_{i}"] for i in range(13)]
    profile_arrays = read_arrays(profile / "result.npz")[:13]
    return dict(
        trace=compare_arrays([other], [trace]),
        weights=compare_arrays(profile_arrays, params),
        profile_manifest=sha((profile / "run.json").read_bytes()),
        profile_result=meta["result"],
    )


def _free_virtual_kib():
    raw = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"], text=True
    )
    return int(raw.strip())


def _memory(proc):
    if proc.memory_info().peak_wset >= 1536 * 2**20 or _free_virtual_kib() <= 6000000:
        raise MemoryError("1.5 GiB process cap or 6000000 KiB free virtual memory limit")


def paired(result):
    """P-C and R-C per seed; medians require all three present values."""
    rows = []
    for group in ("P", "R"):
        for site, periods in (("109", PERIODS), ("359", {"full": (0, 7)})):
            for period in periods:
                seed_rows = []
                for seed in SEEDS:
                    base, alt = f"feedback_{seed}_C", f"feedback_{seed}_{group}"
                    x = result["trials"].get(base, {}).get(site, {}).get(period)
                    y = result["trials"].get(alt, {}).get(site, {}).get(period)
                    failure = any(
                        k == base
                        or k == alt
                        or k.startswith(base + "_" + site + "_")
                        or k.startswith(alt + "_" + site + "_")
                        for k in result["failures"]
                    )
                    row = dict(
                        group=f"{group}-C",
                        site=site,
                        period=period,
                        seed=seed,
                        status="missing" if x is None or y is None else "failure" if failure else "scored",
                    )
                    if x is not None and y is not None:
                        row.update(
                            {
                                k: y[k] - x[k] if y[k] is not None and x[k] is not None else None
                                for k in x
                                if k != "days"
                            }
                        )
                    rows.append(row)
                    seed_rows.append(row)
                fields = {k for row in seed_rows for k in row} - {"group", "site", "period", "seed", "status"}
                median = dict(
                    group=f"{group}-C",
                    site=site,
                    period=period,
                    seed="median",
                    status="scored" if all(r["status"] == "scored" for r in seed_rows) else "incomplete_or_failed",
                )
                for field in fields:
                    values = [row.get(field) for row in seed_rows]
                    median[field] = statistics.median(values) if all(v is not None for v in values) else None
                rows.append(median)
    return rows


def _csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    verify(_free_virtual_kib() > 6000000, "FreeVirtualMemory must exceed 6000000 KiB")
    os.environ["PJRT_NPROC"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    from .paired_cost import pin

    proc = pin(14)
    import jax

    from .annual_horizon import prepared, verify_year
    from .decoder_learning import load_site
    from .fit_water import identity, restore
    from .horizon_water import prepare
    from .water_decoder import rollout

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [14], "CPU x64")
    args.cpu = 14
    started = perf_counter()
    meta = identity(args)
    records = [load_site(args.source, site) for site in ("109", "359")]
    info, fit_sha = validate_fit(args.fit, [r[3] for r in records], meta["physics"])
    profile = profile_comparison(args.fit, info, args.profile)
    _, norm, dz, _ = prepare(records)
    f, annual_meta = verify_year(args.annual, args.source)
    annual, audit = prepared(f)
    _memory(proc)
    forward = jax.jit(lambda *x: rollout(*x, paper_ledger=True))
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        identity=meta,
        conditional="prescribed exchange; not coupled water-energy-carbon",
        fit_sha256=fit_sha,
        schedule_sha256=info["schedule_snapshot"],
        annual=annual_meta,
        annual_audit=audit,
        profile_comparison=profile,
        trials={},
        failures={},
    )
    rows = []
    for seed in SEEDS:
        for group in GROUPS:
            key = f"feedback_{seed}_{group}"
            trial = info["trials"][key]
            if trial["failed_at"]:
                result["failures"][key] = {"training": trial["failed_at"]}
                rows.append(dict(trial=key, site="", period="", status="training_failure"))
                continue
            try:
                params, saved = restore(args.fit / f"{key}.npz", trial["final"], seed, True, norm.network)
                jax.tree.map(np.testing.assert_array_equal, saved, norm.network)
                trial_result = {}
                for site, record in (("109", annual), ("359", records[1])):
                    _memory(proc)
                    sample, fields, labels = record[:3]
                    initial = jax.tree.map(lambda x: x[0], sample.dawn)
                    end, (q, out) = jax.device_get(forward(params, norm.network, dz, initial, sample.days))
                    verify(all(np.isfinite(x).all() for x in jax.tree.leaves((end, q, out))), "nonfinite rollout")
                    periods = seasonal(fields, labels, q, out) if site == "109" else summarize(fields, labels, q, out)
                    trial_result[site] = periods
                    for period, values in periods.items():
                        failure = values["infeasible_steps"] > 0 or values["max_balance_mm"] >= 1e-8
                        rows.append(
                            dict(
                                trial=key,
                                site=site,
                                period=period,
                                status="ledger_failure" if failure else "scored",
                                **values,
                            )
                        )
                        if failure:
                            result["failures"][f"{key}_{site}_{period}"] = values
                    _memory(proc)
                result["trials"][key] = trial_result
            except MemoryError:
                raise
            except Exception as exc:
                result["failures"][key] = {"scoring": f"{type(exc).__name__}: {exc}"}
                rows.append(dict(trial=key, site="", period="", status="scoring_failure"))
            result["wall_s"] = perf_counter() - started
            result["peak_mib"] = proc.memory_info().peak_wset / 2**20
            (args.output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            print(key, "done", flush=True)
    _csv(args.output / "trials.csv", rows)
    _csv(args.output / "paired.csv", paired(result))
    verify(not result["failures"], "failures retained in report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "fit", "annual", "profile", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
