"""Independently read derivative arrays and fixed configuration costs before reporting."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from . import daily_inverse, response_choices, scale_summary, shared_data, shared_gradient, weak_directions
from . import forecast_inputs as data
from . import forecast_probe as probe
from . import forecast_run as trial
from . import training_replay as replay
from .compact_audit import sha
from .compact_run import PARAMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(trial.SOURCES + ("forecast_summary",)))
PHASES = ("weather", "forward", "jvp", "vjp")


def costs(record):
    for phase in PHASES:
        call = record["timings"][phase]
        samples = call["measurements"]
        build = record["builds"][phase]
        verify(len(samples) == probe.REPEATS, "synchronous measurements")
        yield dict(
            phase=phase,
            reused=build["reused"],
            compile_cpu_s=0 if build["reused"] else build["lower"]["cpu_s"] + build["compile"]["cpu_s"],
            warm_cpu_s=call["warm"]["cpu_s"],
            **{k: median(x[k] for x in samples) for k in ("cpu_s", "wall_s")},
        )


def differences(record):
    stats = record["agreement"]
    for i, step in enumerate(shared_gradient.STEPS):
        for j, name in enumerate(PARAMS):
            pair = [v for v in record["branch_changes"] if v["step"] == step and v["axis"] == name]
            changes = {k: sum(v["events"][k]["days"] for v in pair) for k in probe.MASKS}
            yield dict(
                axis=name,
                step=step,
                successful=len(pair),
                failures=stats["fd_misses"][i][j],
                max_scaled=stats["fd_max_scaled"][i][j],
                changed_sides=sum(not v["events"]["observed_fixed"] for v in pair),
                **changes,
            )


def decisions(all_rows):
    """Retain the target, group and cohort. Never count multiple truths as new sites."""
    buckets = {}
    for x in all_rows:
        kind = "base" if x["target"] == "base" else "changed"
        key = (x["family"], x["cohort"], x["group"], x["prediction"], x["residual"], kind)
        buckets.setdefault(key, []).append(x)
    for (family, cohort, group, method, residual, kind), rows in buckets.items():
        count = len(rows)
        n_sites = len({r["site"] for r in rows})
        verify(
            count == len({(r["site"], r["target"]) for r in rows}) == n_sites * (1 if kind == "base" else 2)
            and n_sites <= 7,
            "duplicate choices or missing truth",
        )
        values = [r for r in rows if r["selected"] != "tie"]
        outcome = {}
        for period in ("fit", "future"):
            deltas = [r[period + "_delta"] for r in values]
            outcome[period + "_better"] = sum(v < -response_choices.TOL for v in deltas)
            outcome[period + "_worse"] = sum(v > response_choices.TOL for v in deltas)
            outcome[period + "_same"] = sum(abs(v) <= response_choices.TOL for v in deltas)
        yield dict(
            family=family,
            cohort=cohort,
            group=group,
            prediction=method,
            residual=residual,
            truth=kind,
            reference_sites=7,
            complete_sites=n_sites,
            n=count,
            ties=count - len(values),
            correct=sum(r["selected"] == r["target"] for r in values),
            stayed=sum(r["selected"] == "base" for r in values),
            wrong_move=sum(r["selected"] not in ("base", r["target"]) for r in values),
            **outcome,
        )


def verify_trial(root, folder, family, ident, cpu, rows, receipts):
    record, digest = weak_directions.complete_report(folder)
    verify(
        record["status"] == "complete"
        and record["family"] == family
        and record["source"] == scripts(trial.SOURCES)
        and record["runtime"] == ident
        and record["protocol"] == data.PROTOCOL
        and record["cpu"] == cpu
        and record["steps"] == list(shared_gradient.STEPS)
        and record["repeats"] == probe.REPEATS
        and not (folder / "failure.json").exists(),
        "unexpected diagnostic source or runtime",
    )
    _, _, ck, reports, paths, proof, previous = data.load(root, ident, family)
    verify(proof == record["proof"] and ck == record["fit"], "changed data or weights")
    panel, compact, directions, rosters = data.roster(root, reports)
    for cohort, items in rosters.items():
        verify(list(items) == list(record["sites"][cohort]), "unaccounted site slots")
        for site, (entry, row) in items.items():
            r = record["sites"][cohort][site]
            old = reports[cohort]["sites"][site]
            tag = dict(family=family, cohort=cohort, site=site)
            status = r["status"]
            chk = r.get("agreement", {})
            rows["sites"].append(
                dict(
                    **tag,
                    status=status,
                    reason=r.get("reason"),
                    cpu_s=r["cpu_s"],
                    numerical_alignment=r.get("alignment", {}).get("max_absolute"),
                    live_gC=r.get("audit", {}).get("closure", {}).get("live_gC"),
                    transpose_error=chk.get("reverse_max_absolute"),
                    transpose_ok=chk.get("reverse_ok"),
                    fd_missing=chk.get("fd_missing"),
                    any_step=chk.get("each_entry_any_step"),
                )
            )
            if entry["status"] != "admitted":
                verify(status == "physical_failure" and r["reason"] == entry["reason"], "changed physical failure")
                continue
            case = shared_data.load_case(panel, ident, replay.PHYSICS, row)
            archive, states = data.forecasts(cohort, paths[cohort] / site, old, case)
            verify(
                states == r["states"] and r["origin"] == case.origin and r["parameters"] == case.params.tolist(),
                "changed case or original status",
            )
            rows["arms"].extend(dict(**tag, arm=k, **v) for k, v in states.items())
            if status in ("base_failed", "runtime_failure"):
                verify(status == "runtime_failure" or "base" not in archive, "unexpected missing baseline")
                continue
            fields, jac, sigma = probe.readback(folder / cohort / site, r)
            verify(
                shared_gradient.compare_forward(fields, archive["base"]) == r["alignment"]
                and np.all(fields["carbon.live_carbon"] >= 0)
                and r["audit"]["closure"]["live_gC"] < 1e-8,
                "baseline readback",
            )
            actual = data.labels(cohort, paths, (panel, compact, directions), entry, row, case, old)
            np.testing.assert_array_equal(sigma, daily_inverse.normalize(daily_inverse.observe(actual["base"][:1095])))
            predicted = {k: v["obs"] for k, v in archive.items()}
            results = trial.diagnose(cohort, site, actual, predicted, jac, previous)
            partial = r["fd_failures"] or any(v["status"] != "ok" for v in results.values())
            verify(results == r["results"] and status == ("partial" if partial else "ok"), "changed choice or response")
            rows["timings"].extend(dict(**tag, **v) for v in costs(r))
            rows["differences"].extend(dict(**tag, **v) for v in differences(r))
            for group, summary in results.items():
                for name in ("errors", "choices"):
                    rows[name].extend(dict(**tag, group=group, **v) for v in summary.get(name, []))
    verify(sha(folder / "run.json") == digest, "changed derivative report")
    receipts[family] = dict(report=digest, cpu_s=record["cpu_s"], wall_s=record["wall_s"], peak_mib=record["peak_mib"])


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    rows = {k: [] for k in ("sites", "arms", "timings", "differences", "errors", "choices")}
    receipts = {}
    for family in data.FAMILIES:
        folder = args.root / data.BASE / "model" / family
        verify_trial(args.root, folder, family, ident, args.cpu, rows, receipts)
        print("verified", family, flush=True)
    rows["counts"] = list(decisions(rows["choices"]))
    verify(len(rows["sites"]) == 64 and source == scripts(SOURCES), "missing denominator or changed source")
    tables = {k: v for k, v in rows.items() if v}
    hashes = scale_summary.export(args.output, tables)
    record = dict(
        **identity(args),
        runtime=ident,
        source=source,
        protocol=data.PROTOCOL,
        inputs=receipts,
        counts={k: len(v) for k, v in rows.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["counts"], record["cpu_s"], record["wall_s"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())
