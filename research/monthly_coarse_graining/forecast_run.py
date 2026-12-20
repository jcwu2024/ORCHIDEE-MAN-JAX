"""Run the three-year trajectory, tangent, adjoint and fixed-intervention diagnostics."""

import argparse
import math
import os
from pathlib import Path
from time import perf_counter, process_time

from . import forecast_choices as choices
from . import forecast_inputs as data
from . import forecast_probe as probe
from . import independent_response, shared_data, shared_gradient
from . import training_replay as replay
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(probe.SOURCES + ("forecast_choices", "forecast_run")))


def groups(cohort):
    verify(cohort in data.COHORTS, "audit cohort")
    return ("mixed",) if cohort == "validation" else independent_response.FIXED


def same_choice(reference, row):
    method = row["residual"]
    verify(row["prediction"] == "finite" and reference[method] == row["selected"], "changed three-way choice")
    for k in ("fit_delta", "future_delta"):
        old = reference[method + "_" + k]
        verify(
            (old == "" and row[k] is None)
            or (old != "" and row[k] is not None and math.isclose(float(old), row[k], rel_tol=1e-10, abs_tol=1e-10)),
            "different physical cost change",
        )


def diagnose(cohort, site, actual, predicted, jac, previous):
    result = {}
    for group in groups(cohort):
        if set(choices.GROUPS[group]) - predicted.keys():
            result[group] = dict(status="model_failed")
            continue
        scores = choices.evaluate(group, actual, predicted, jac)
        if group == "mixed":
            for r in scores["choices"]:
                if r["prediction"] == "finite":
                    same_choice(previous[site, r["target"]], r)
        result[group] = dict(status="ok", **scores)
    return result


def evaluate(root, ident, family, folder, proc, persist):
    from jax.experimental.checkify import JaxRuntimeError

    p, norm, ck, reports, paths, proof, previous = data.load(root, ident, family)
    panel, compact, directions, rosters = data.roster(root, reports)
    cache = shared_gradient.Cache(proc)
    fns = probe.functions(family)
    output = dict(fit=ck, proof=proof, sites={k: {} for k in data.COHORTS})
    persist(output)
    for cohort, items in rosters.items():
        for site, (entry, row) in items.items():
            started = perf_counter(), process_time()
            record = output["sites"][cohort][site] = {}
            old = reports[cohort]["sites"][site]
            if entry["status"] != "admitted":
                record.update(status="physical_failure", source_status=entry["status"], reason=entry["reason"])
            else:
                case = shared_data.load_case(panel, ident, replay.PHYSICS, row)
                archive, states = data.forecasts(cohort, paths[cohort] / site, old, case)
                record.update(states=states, origin=case.origin, parameters=case.params.tolist())
                if "base" not in archive:
                    record.update(status="base_failed")
                else:
                    try:
                        stats, values, fields = probe.baseline(cache, fns, p, norm, case, archive["base"])
                        record.update(stats)
                        actual = data.labels(cohort, paths, (panel, compact, directions), entry, row, case, old)
                        jac = probe.derivatives(
                            cache, fns, values, fields, record, actual["base"], folder / cohort / site
                        )
                        predictions = {k: v["obs"] for k, v in archive.items()}
                        results = diagnose(cohort, site, actual, predictions, jac, previous)
                        partial = record["fd_failures"] or any(r["status"] != "ok" for r in results.values())
                        record.update(status="partial" if partial else "ok", results=results)
                    except (JaxRuntimeError, FloatingPointError) as exc:
                        record.update(status="runtime_failure", reason=f"{type(exc).__name__}: {exc}")
            record.update(wall_s=perf_counter() - started[0], cpu_s=process_time() - started[1])
            print(family, cohort, site, record["status"], round(record["cpu_s"], 2), flush=True)
            persist(output)
    verify(all(sha(Path(path) / "run.json") == digest for path, digest in proof.items()), "changed evidence")
    return output


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    verify(
        args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve()
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in replay.ENV.items()),
        "local pinned CPU with binary64",
    )
    record = dict(
        **identity(args),
        runtime=ident,
        source=source,
        protocol=data.PROTOCOL,
        family=args.family,
        steps=list(shared_gradient.STEPS),
        repeats=probe.REPEATS,
    )
    verify(
        record["physics"] == replay.PHYSICS
        and Path(record["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve(),
        "working copy or physical source",
    )
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)

    def persist(output):
        record.update(
            **output,
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write(dest / "run.json", record)

    persist({})
    try:
        output = evaluate(args.root, ident, args.family, dest, proc, persist)
        verify(
            proc.cpu_affinity() == [args.cpu] and scripts(SOURCES) == source and sha(data.PLAN) == data.PROTOCOL,
            "changed CPU or sources",
        )
    except Exception as exc:
        persist({})
        write(dest / "failure.json", dict(reason=f"{type(exc).__name__}: {exc}", run=sha(dest / "run.json")))
        raise
    persist(dict(status="complete", **output))
    write(dest / "complete.json", dict(run=sha(dest / "run.json")))
    print(args.family, record["cpu_s"], record["wall_s"], record["peak_mib"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--family", choices=data.FAMILIES, required=True)
    run(cli.parse_args())
