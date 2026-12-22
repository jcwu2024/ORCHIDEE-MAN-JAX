"""B15 原开发及原八长期站两种子配对；三组总体判断另行汇总。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([cli.cpu])

from collections import defaultdict
from statistics import fmean

from . import bridge_expand_assess as assess
from . import bridge_expand_readback as read
from . import bridge_fit_summary as paired
from . import bridge_pair_summary as comparison
from . import seed_compare, seed_summary, window_analysis
from .compact_audit import sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEEDS = assess.SEEDS
BACKENDS = paired.BACKENDS
SCOPE = "original_development_and_long8"
LABELS = ("historical", assess.OBJECTIVE)


def source_ids():
    return read.source_ids() | scripts(
        ("bridge_pair_summary", "bridge_expand_summary", "seed_compare", "window_analysis")
    )


def signed_stocks(tables, backend, channel):
    """Only the eight original main stations contribute; retain signed error before averaging."""
    sites = assess.long.MAIN
    data = {r["site"]: r for r in tables["endpoints"] if r["backend"] == backend and r["site"] in sites}
    verify(set(data) == set(sites), "B15 original stock slots")
    found = {}
    for site, row in data.items():
        error = paired.number(row[channel + "_error"])
        verify((error is not None) == (row["status"] == "ok"), "B15 stock status and signed error")
        if error is not None:
            found[site] = error
    return found


def signed_pair(header, before, after, counts):
    """Signed biases are diagnostic means, not absolute-error improvement gates."""
    result = window_analysis.paired(before, after)
    leave = result["leave_one_out"]
    row = dict(
        **header,
        expected=8,
        n=result["n"],
        before_available=result["available"][0]["n"],
        after_available=result["available"][1]["n"],
        before_bias=result["before"]["mean"],
        after_bias=result["after"]["mean"],
        bias_change=result["delta"]["mean"],
        loo_n=len(leave),
        loo_min=min(leave.values(), default=None),
        loo_max=max(leave.values(), default=None),
    )
    sites = list(seed_compare.site_rows(header, before, after, result, assess.long.MAIN, counts[0], counts[1]))
    return row, sites


def signed_bias(tables):
    """Mean signed error on matched seed/site pairs, plus two-seed complete site means."""
    summary, stations = [], []
    for backend in BACKENDS:
        for channel in ("AGB", "BGB"):
            values = {
                seed: tuple(signed_stocks(tables[label, seed], backend, channel) for label in LABELS) for seed in SEEDS
            }
            header = dict(
                objective=assess.OBJECTIVE,
                reference="historical",
                backend=backend,
                channel=channel,
                unit="Mg dry matter ha-1",
            )
            for seed, (a, b) in values.items():
                row, sites = signed_pair(
                    dict(**header, aggregation="seed", seed=seed),
                    a,
                    b,
                    (dict.fromkeys(a, 1), dict.fromkeys(b, 1)),
                )
                summary.append(row)
                stations.extend(sites)
            sides, counts = [], []
            for i in (0, 1):
                available = {s: [values[k][i][s] for k in SEEDS if s in values[k][i]] for s in assess.long.MAIN}
                sides.append({s: fmean(x) for s, x in available.items() if len(x) == len(SEEDS)})
                counts.append({s: len(x) for s, x in available.items()})
            row, sites = signed_pair(dict(**header, aggregation="two_seed_site_mean", seed=None), *sides, counts)
            summary.append(row)
            stations.extend(sites)
    return summary, stations


def scoped_gates(gates):
    """Development and original8 gates remain separate for the parent's three-cohort decision."""
    verify(
        len(gates) == len(SEEDS) * len(BACKENDS)
        and {(r["seed"], r["backend"]) for r in gates} == {(s, b) for s in SEEDS for b in BACKENDS}
        and all(r["objective"] == assess.OBJECTIVE and r["reference"] == "historical" for r in gates),
        "B15 original-scope gate grid",
    )
    rows = []
    for r in gates:
        development = r["dev_eligible"] and r["base_move_eligible"]
        time = r["time_eligible"] and r["endpoints_eligible"]
        verify((development and time) == r["full_eligible"], "inconsistent B15 original-scope gate")
        rows.append(dict(r, development_eligible=development, original8_eligible=time))
    decision = dict(scope=SCOPE, objective=assess.OBJECTIVE, reference="historical")
    for key in ("development", "original8"):
        for backend in BACKENDS:
            decision[f"{key}_{backend}_both_seeds"] = all(r[f"{key}_eligible"] for r in rows if r["backend"] == backend)
        decision[f"{key}_supported"] = all(decision[f"{key}_{backend}_both_seeds"] for backend in BACKENDS)
    decision["scope_supported"] = decision["development_supported"] and decision["original8_supported"]
    return rows, decision


def collect(root, ident):
    rows, inputs, tables, values = defaultdict(list), {}, {}, {}
    for seed in SEEDS:
        current, now = read.load_summary(root, seed, ident)
        old, historic = comparison.historical(root, seed, ident)
        verify(now["historical_fit"] == historic["fit"], "B15 historical comparator")
        tables[assess.OBJECTIVE, seed], tables["historical", seed] = current, old
        inputs[f"{assess.OBJECTIVE}/{seed}"], inputs[f"historical/{seed}"] = now, historic
        print(seed, "old", historic["successful"], "expand", now["successful"], flush=True)
    first, second = (inputs[f"{assess.OBJECTIVE}/{s}"] for s in SEEDS)
    verify(
        first["acceptance"] == second["acceptance"] and first["training_windows"] == second["training_windows"],
        "B15 different approved expansion cohort across seeds",
    )
    for key, data in tables.items():
        values[key] = comparison.model_values(data, *key)
        for name, items in data.items():
            rows["raw_choices" if name == "choices" else name].extend(items)
    comparison.add_comparison(rows, tables, values, assess.OBJECTIVE, "historical")
    rows["gates"], decision = scoped_gates(rows["gates"])
    rows["eligibility"] = [decision]
    rows["bias"], rows["bias_sites"] = signed_bias(tables)
    verify(
        len(rows["attempts"]) == 272
        and len(rows["development"]) == 64
        and len(rows["endpoints"]) == 80
        and len(rows["pairs"]) == 36
        and len(rows["sites"]) == 270
        and len(rows["choices"]) == 96
        and len(rows["decisions"]) == 64
        and len(rows["gates"]) == 4
        and len(rows["bias"]) == 12
        and len(rows["bias_sites"]) == 96,
        "B15 original-scope denominators",
    )
    return rows, inputs, first["acceptance"]


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed B15 root")
    verify(
        args.output.resolve().is_relative_to((args.root / assess.ASSESS).resolve()) and not args.output.exists(),
        "new B15 summary directory",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in assess.ENV.items()), "single CPU")
    worktree = worktree_identity()
    source, protocol = source_ids(), assess.protocol_digest()
    rows, inputs, admission = collect(args.root, ident)
    comparison.check_evidence(inputs)
    verify(
        admission == assess.accepted(args.root) and source == source_ids() and protocol == assess.protocol_digest(),
        "changed B15 approval or summary sources",
    )
    hashes = seed_summary.scale.export(
        args.output, {f"BRIDGE_EXPAND_ASSESS_{k.upper()}": v for k, v in rows.items() if v}
    )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=protocol,
        scope=SCOPE,
        objective=assess.OBJECTIVE,
        acceptance=admission,
        inputs=inputs,
        counts={k: len(v) for k, v in rows.items()},
        eligibility=rows["eligibility"][0],
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B15 summary memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **hashes))
    print(record["eligibility"], record["counts"], record["cpu_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
