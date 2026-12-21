"""Verify the B3 source packets once per site and measure paired process and carbon errors."""

import argparse
import csv
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_metrics as metrics
from . import bridge_trace as trace
from . import compact_package as package
from . import shared_data, shared_score, training_catalog
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ARMS = training_catalog.ARMS


def trace_receipt(folder, ident, data, mode, seed, pilot):
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", seal["run"])
    sites = [trace.REFERENCE] + ([] if pilot else [s for s in data.rows if s != trace.REFERENCE])
    verify(
        seal["sites"] == len(sites)
        and record["sites"] == sites == list(record["receipts"])
        and record["control"] is pilot
        and record["mode"] == mode
        and record["seed"] == seed
        and record["selection"] == data.evidence
        and record["source"] == scripts(trace.SOURCES)
        and record["runtime"] == ident
        and record["physics"] == trace.replay.PHYSICS
        and record["checkpoint"]["report"] == trace.REPORTS[mode, seed]
        and record["protocol"] == sha(trace.PLAN) == trace.PLAN_SHA,
        "B3 unsealed or mismatched input",
    )
    return record, seal["run"]


def load_forecast(path, a, case):
    y = package.read_npz(path, a["sha"])
    for k, shape in {
        "clock": (),
        "obs": (6,),
        "humrel": (48,),
        "qsurf": (48,),
        "growth": (48,),
        "roots": (11,),
        "gpp": (48,),
        "active": (48,),
        "profile_switch": (11,),
        "stempdiag": (11, 3),
        "shumdiag": (11, 3),
    }.items():
        verify(y[k].shape == (trace.DAYS, *shape), f"{k} shape")
    verify(all(np.isfinite(v).all() for v in y.values()), "forecast finite")
    np.testing.assert_array_equal(y["clock"], case.days.end_clock)
    np.testing.assert_array_equal(y["roots"][-1], y["column.roots"])
    np.testing.assert_array_equal(y["humrel"][0, 0], case.state.fast.humrel)
    np.testing.assert_array_equal(y["qsurf"][0, 0], case.state.fast.qsurf)
    np.testing.assert_allclose(y["roots"].sum(1), 1.0, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(y["gpp"][~y["active"]], 0.0)
    obs = y["obs"]
    np.testing.assert_allclose(y["gpp"].sum(1), obs[:, 0], rtol=1e-13, atol=1e-12)
    verify(
        y["column.clock"] == a["last_clock"] == y["clock"][-1] == 140160
        and np.all(y["profile_switch"] <= 48)
        and np.all(y["qsurf"] >= 0)
        and np.all(y["roots"] >= 0)
        and np.abs(obs[:, 0] - obs[:, 1] - obs[:, 4:].sum(1)).max() < 1e-8
        and max(a["closure"].values()) < 1e-8
        and trace.daily_run.summarize(obs) == a["total"]
        and int((obs[:, 0] < 0).sum()) == a["negative_days"],
        "sealed daily control",
    )
    return y


def site_rows(site, dataset, bundles, tables):
    case = dataset.case(site)
    _, _, folder, row = dataset.paths[(site, 6)]
    sw = np.asarray(case.days.air.swdown)
    group = "long8" if site in dataset.extended else "other50"
    cases, base, carbon = {}, {}, {}
    for k, (path, report) in bundles.items():
        ticket = read_json(path / site / "site.json", report["receipts"][site])
        verify(
            ticket["site"] == site
            and ticket["case"] == row["case"]
            and ticket["report"] == row["report"]
            and ticket["reference"] == row["arms"]
            and tuple(ticket["arms"]) == ARMS,
            "site identity",
        )
        cases[k] = ticket["arms"]
        carbon[k] = {}
    reference = {}
    for arm in ARMS:
        actual, z = shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(z["clock"], case.days.end_clock)
        reference[arm] = z["obs"]
        for (mode, seed), (path, _) in bundles.items():
            candidate = (mode, seed)
            a = cases[candidate][arm]
            key = dict(mode=mode, seed=seed, site=site, cohort=group, arm=arm)
            if a["status"] != "ok":
                verify(a["status"] == "failed" and a["reason"], "unknown attempt")
                tables["failures"].append(dict(**key, reason=a["reason"]))
                continue
            np.testing.assert_array_equal(a["params"], actual)
            if site == trace.REFERENCE:
                verify(a["control"]["pass_all"] and a["control"]["max_abs"] <= 1e-8, "control")
            y = load_forecast(path / site / (arm + ".npz"), a, case)
            carbon[candidate][arm] = y["obs"]
            err = metrics.error_fields(z, y)
            row1, layers = metrics.shape_metrics(key, y, err, delta=False)
            tables["targets"].append(row1)
            tables["layers"].extend(layers)
            tables["supply"].append(dict(**key, **metrics.path_metrics(z, y, sw, err)))
            tables["periods"].extend(metrics.by_period(key, z, y, sw, err))
            if arm == "base":
                base[candidate] = (z, y, err)
            elif candidate in base:
                z0, y0, err0 = base[candidate]
                change = {k: e - err0[k] for k, e in err.items()}
                delta, layer_change = metrics.shape_metrics(key, y, change, delta=True)
                tables["targets"].append(delta)
                tables["layers"].extend(layer_change)
                tables["response"].append(metrics.response(key, z, y, sw, (z0, y0)))
    for (mode, seed), obs in carbon.items():
        if set(obs) == set(ARMS):
            score = shared_score.score(reference, obs)
            tables["scores"].append(dict(mode=mode, seed=seed, site=site, cohort=group, A=score["A"], D=score["D"]))


def save(path, records):
    fields = list(records[0]) if records else ["mode", "seed", "site", "cohort", "arm", "reason"]
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    return dict(sha=sha(path), count=len(records))


def run(args):
    start, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    data = trace.inputs(args.root, ident)
    bundles, evidence = {}, {}
    pilot = args.pilot
    grid = [("extended", 43)] if pilot else list(trace.REPORTS)
    for m, s in grid:
        path = args.trace if pilot else args.trace / m / str(s)
        record, digest = trace_receipt(path, ident, data, m, s, pilot)
        bundles[(m, s)] = (path, record)
        evidence[m + str(s)] = dict(report=digest, checkpoint=record["checkpoint"], cpu_s=record["cpu_s"])
    tables = {k: [] for k in ("targets", "layers", "supply", "periods", "response", "scores", "failures")}
    args.output.mkdir(parents=True, exist_ok=False)
    sites = [trace.REFERENCE] if pilot else list(data.rows)
    for i, site in enumerate(sites, 1):
        site_rows(site, data, bundles, tables)
        if i % 5 == 0 or i == len(sites):
            print(i, site, round(process_time() - start, 1), flush=True)
    verify(len(tables["supply"]) + len(tables["failures"]) == len(sites) * len(ARMS) * len(grid), "missing attempts")
    proofs = {k: save(args.output / (k + ".tsv"), v) for k, v in tables.items()}
    write(
        args.output / "run.json",
        dict(
            **ids,
            runtime=ident,
            protocol=trace.PLAN_SHA,
            source=scripts(("bridge_read", "bridge_metrics")),
            evidence=evidence,
            pilot=pilot,
            files=proofs,
            cpu_s=process_time() - start,
            wall_s=perf_counter() - t,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        ),
    )
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "trace", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())
