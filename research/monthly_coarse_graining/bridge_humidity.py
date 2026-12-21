"""Read sealed training-domain trajectories without rerunning the models (B6a)."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_process_summary as summary
from . import bridge_read as read
from . import bridge_report as audit
from . import bridge_trace as trace
from . import bridge_train as fit
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_HUMIDITY_PROTOCOL.md")
PROTOCOL = "3447660fcc1c7766a57a502a64d3badb989672d971322e0bb1a9e307e070fc00"
SOURCES = summary.SOURCES + ("bridge_humidity",)
ATOL = 1e-12  # kg/kg, only for physical consistency and event counts
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
LEVELS = ("at_floor", "below", "raise_mean", "bias", "mae", "projected_bias", "projected_mae")
MOMENTS = ("physical", "predicted", "error", "physical_abs", "predicted_abs", "error_abs")


def inlet_bound(qair):
    """Step k air sets a bound for the value entering step k+1, even across years."""
    air = np.asarray(qair)
    verify(np.isfinite(air).all() and np.all(air >= 0), "invalid atmospheric humidity")
    bound = trace.inlet(0.0, air)
    valid = np.ones_like(air, dtype=bool)
    valid[0, 0] = False
    np.testing.assert_array_equal(bound[valid], air.ravel()[:-1])
    return bound, valid


def quantify(key, physical, predicted, bound, valid, light, supplied):
    verify(
        all(x.shape == bound.shape for x in (physical, predicted, valid, light, supplied))
        and np.isfinite(predicted).all()
        and np.all(physical >= bound - ATOL),
        "unmatched or invalid humidity",
    )
    projected = np.where(valid, np.maximum(predicted, bound), predicted)
    raised = (projected - predicted) * 1000
    error = (predicted - physical) * 1000
    after = (projected - physical) * 1000
    np.testing.assert_allclose(abs(error) - abs(after), raised, atol=2100 * ATOL, rtol=0)
    same = abs(physical - bound) <= ATOL
    below = predicted < bound - ATOL
    results = []
    for group, group_mask in (("all", valid), ("lit", valid & light), ("lit_supplied", valid & light & supplied)):
        for status, mask in (("all", group_mask), ("at", group_mask & same), ("above", group_mask & ~same)):
            n = int(mask.sum())
            fields = (same, below, raised, error, abs(error), after, abs(after))
            values = {k: float(x[mask].mean()) if n else None for k, x in zip(LEVELS, fields, strict=True)}
            if n:
                verify(
                    abs(values["mae"] - values["projected_mae"] - values["raise_mean"]) < 2100 * ATOL,
                    "inconsistent projection",
                )
            results.append(dict(**key, period=group, floor=status, steps=n, **values))
    return projected, results


def multiscale(key, field, truth, simulated, mask):
    """Each valid step retains its original weight, including in short months."""
    n = len(truth)
    verify(
        truth.shape == simulated.shape == mask.shape
        and n % 365 == 0
        and n > 0
        and truth.ndim in (1, 2)
        and (truth.ndim == 1 or truth.shape[1] == 48)
        and mask.dtype == bool
        and mask.any()
        and np.isfinite(truth).all()
        and np.isfinite(simulated).all(),
        "invalid time axis",
    )
    count = int(mask.sum())
    sums = np.stack((truth, simulated, simulated - truth), axis=-1)
    sums[~mask] = 0.0
    rows = []
    previous = None
    signed = None

    def record(name, pieces, present):
        nonlocal previous, signed
        totals = pieces.reshape(-1, 3)
        center = totals.sum(axis=0) / count
        amplitude = np.abs(totals).sum(axis=0) / count
        if signed is None:
            signed = center
        else:
            np.testing.assert_allclose(center, signed, atol=2e-12, rtol=1e-11)
            verify(np.all(amplitude <= previous + 2e-12 * (1.0 + previous)), "absolute amplitude increased")
        previous = amplitude
        moments = dict(zip(MOMENTS, map(float, np.r_[center, amplitude]), strict=True))
        rows.append(dict(**key, variable=field, window=name, steps=count, windows=present, **moments))

    if truth.ndim == 2:
        record("step", sums, count)
        sums, mask = sums.sum(axis=1), mask.any(axis=1)
    record("day", sums, int(mask.sum()))
    for period, lengths in (("month", MONTH_DAYS * (n // 365)), ("year", (365,) * (n // 365)), ("period", (n,))):
        start = np.r_[0, np.cumsum(lengths)[:-1]]
        record(period, np.add.reduceat(sums, start, axis=0), int(np.logical_or.reduceat(mask, start).sum()))
    return rows


def read_sources(root, labels, proof, data, ident):
    result = {}
    for mode, seed in product((summary.BASELINE, *labels), audit.SEEDS):
        sub = "trace" if mode == summary.BASELINE else "process"
        folder = root / fit.BASE / sub / mode / str(seed)
        r = audit.read_json(folder / "run.json", proof[f"{mode}/{seed}"])
        verify(r["selection"] == data.evidence and r["runtime"] == ident, "input contract")
        result[mode, seed] = folder, r
    return result


def process_site(site, data, sources, metrics, levels, changes):
    case = data.case(site)
    _, _, folder, row = data.paths[site, 6]
    air = np.asarray(case.days.air.qair)
    light = np.asarray(case.days.air.swdown) > audit.GATE
    bound, valid = inlet_bound(air)
    tickets, baseline = {}, {}
    for k, (location, r) in sources.items():
        gate = audit.read_json(location / site / "site.json", r["receipts"][site])
        verify(
            gate["case"] == row["case"] and gate["report"] == row["report"] and gate["reference"] == row["arms"],
            "changed site",
        )
        tickets[k] = gate["arms"]
    gap = 0.0
    for arm in audit.ARMS:
        params, z = read.shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(z["qsurf"][0, 0], case.state.fast.qsurf)
        np.testing.assert_array_equal(z["qsurf"][1:, 0], z["next_qsurf"][:-1])
        ends = np.column_stack((z["qsurf"][:, 1:], z["next_qsurf"]))
        gap = max(gap, float((air - ends).max()))
        verify(gap <= ATOL, ("physical humidity below forcing", site, arm, gap))
        for (mode, seed), (location, _) in sources.items():
            k = mode, seed, site, arm
            entry = tickets[mode, seed][arm]
            verify(entry["status"] == "ok", "incomplete site in common group")
            np.testing.assert_array_equal(entry["params"], params)
            y = read.load_forecast(location / site / (arm + ".npz"), entry, case)
            key = dict(site=site, mode=mode, seed=seed, arm=arm, cohort=audit.cohort(site))
            q, rows = quantify(key, z["qsurf"], y["qsurf"], bound, valid, light, z["humrel"] > audit.GATE)
            levels.extend(rows)
            for name, f in (("q_mae", np.abs), ("q_bias", np.asarray)):
                audit.close(metrics[0][k][name], float(f((y["qsurf"] - z["qsurf"])[light] * 1000).mean()), name)
            current = {
                "qsurf": (z["qsurf"], y["qsurf"]),
                "projected_qsurf": (z["qsurf"], q),
                "supply": (z["humrel"], y["humrel"]),
                "GPP": (z["obs"][:, 0], y["obs"][:, 0]),
            }
            if arm == "base":
                baseline[mode, seed] = current
                continue
            for field, (a, b) in current.items():
                ref, pred = baseline[mode, seed][field]
                scale = 1000 if "qsurf" in field else 1
                mask = np.ones_like(a, dtype=bool) if field == "GPP" else light
                result = multiscale(key, field, (a - ref) * scale, (b - pred) * scale, mask)
                if field != "projected_qsurf":
                    for moment in MOMENTS:
                        audit.close(result[0][moment], metrics[1][k][field + "_" + moment], "original response")
                changes.extend(result)
    return gap


def report(levels, changes):
    lev = audit.aggregate(levels, ("period", "floor"), fields=LEVELS, counts=("steps",))
    res = audit.aggregate(changes, ("variable", "window"), fields=MOMENTS, counts=("steps", "windows"), response=True)
    focal = [
        x
        for x in lev
        if (x["mode"], x["cohort"], x["seed"], x["arm"], x["period"], x["floor"])
        == (summary.BASELINE, "all58", "both", "all", "lit", "all")
    ]
    verify(len(focal) == 1 and focal[0]["mae"] > 0, "missing focal estimate")
    x = focal[0]
    gate = dict(sites=x["sites"], below=x["below"], relative_gain=1 - x["projected_mae"] / x["mae"])
    gate["run_floor"] = x["sites"] == 58 and max(gate["below"], gate["relative_gain"]) >= 0.01
    return lev, res, gate


def run(args):
    start, wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    audit.checked(PLAN, PROTOCOL)
    source = scripts(SOURCES)
    data = trace.inputs(args.root, ident)
    labels = fit.MODES if args.include_b5 else ()
    tables, sites, proof = summary.load(args.root, labels)
    sources = read_sources(args.root, labels, proof, data, ident)
    metrics = summary.process_fields(tables)
    common = [s for s in sites if all((m, i, s) in metrics[2] for m, i in sources)]
    verify(set(sites) == set(data.rows) and common, "empty or changed site list")
    levels, changes = [], []
    args.output.mkdir(parents=True, exist_ok=False)
    max_deficit = 0.0
    for i, s in enumerate(common, 1):
        max_deficit = max(max_deficit, process_site(s, data, sources, metrics, levels, changes))
        if i % 5 == 0 or i == len(common):
            print(i, s, round(process_time() - start, 2), flush=True)
    expected = len(common) * len(sources)
    verify(len(levels) == expected * 5 * 9 and len(changes) == expected * 4 * 19, "incomplete analysis")
    lev, res, gate = report(levels, changes)
    files = {
        name: audit.save(args.output / f"BRIDGE_HUMIDITY_{name}.tsv", rows)
        for name, rows in (("LEVELS", lev), ("RESPONSE", res), ("ENTRIES", levels), ("WINDOWS", changes))
    }
    verify(source == scripts(SOURCES) and audit.digest(PLAN) == PROTOCOL, "code changed")
    outcome = dict(
        **ids,
        runtime=ident,
        source=source,
        protocol=PROTOCOL,
        evidence=proof,
        common=common,
        failures=list(tables["failures"].values()),
        files=files,
        max_physical_deficit=max_deficit,
        gate=gate,
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", outcome)
    write(args.output / "complete.json", dict(run=audit.digest(args.output / "run.json")))
    print(gate, outcome["cpu_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output", "cache"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--include-b5", action="store_true")
    run(cli.parse_args())
