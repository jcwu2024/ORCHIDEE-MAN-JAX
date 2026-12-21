"""B5: 从原日值读回评分并与同种子的旧延长十轮模型配对。"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output", "validation", "long"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from collections import defaultdict

import numpy as np

from . import (
    batch_assess,
    batch_choices,
    batch_compare,
    batch_summary,
    compact_package,
    seed_compare,
    seed_summary,
    signed_audit,
    weak_directions,
    window_analysis,
    window_assess,
    window_long,
)
from . import bridge_assess as assess
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

KINDS = ("validation", "long")
BACKENDS = window_assess.BACKENDS
SOURCES = tuple(dict.fromkeys(batch_summary.SOURCES + ("bridge_assess", "bridge_assess_summary")))


def paired_training(before, after):
    """Only the objective and the learned parameters may differ in this same-input comparison."""
    for name in ("variant", "task", "mode", "network", "roster", "physics", "completed", "starting", "initial", "arms"):
        verify(before[name] == after[name], f"unpaired B5 training {name}")
    for name in (
        "inputs",
        "catalog",
        "years",
        "epochs",
        "batch",
        "rate",
        "seed",
        "schedule",
        "normalization_years",
        "total_years",
    ):
        verify(before["contract"][name] == after["contract"][name], f"unpaired B5 training contract {name}")


def load_pair(root, paths, ident):
    """Read every saved prediction with the original gates, and verify the paired historical checkpoint."""
    current, historical, proof, successful = {}, {}, {}, dict(current={}, historical={})
    for kind in KINDS:
        r, digest, n = assess.readback(root, paths[kind], ident)
        verify(r["kind"] == kind, "wrong B5 assessment kind")
        current[kind] = r
        proof[str(paths[kind])] = digest
        successful["current"][kind] = n
    validation, long = (current[k] for k in KINDS)
    for k in (
        "seed",
        "fit",
        "fit_path",
        "objective",
        "fit_kind",
        "training_protocol",
        "training_roster",
        "training_windows",
    ):
        verify(validation[k] == long[k], "different B5 checkpoints in assessment pair")
    seed_value = validation["seed"]
    old_paths = {k: assess.historical_path(root, k, seed_value) for k in KINDS}
    for kind in KINDS:
        r, digest, n = batch_assess.readback(root, old_paths[kind], ident)
        verify(
            digest == assess.CONTROL[seed_value][kind]
            and r["fit"]["report"] == assess.CONTROL[seed_value]["fit"]
            and r["fit"]["weights"] == assess.CONTROL[seed_value]["weights"],
            "changed historical B5 reference",
        )
        historical[kind] = r
        proof[str(old_paths[kind])] = digest
        successful["historical"][kind] = n
    for records in (current, historical):
        fit = Path(records["validation"]["fit_path"])
        meta, digest = weak_directions.complete_report(fit)
        verify(
            all(r["fit"]["report"] == digest and Path(r["fit_path"]) == fit for r in records.values()),
            "changed training weight receipt",
        )
        proof[str(fit)] = digest
        records["fit"] = meta
    paired_training(historical["fit"], current["fit"])
    return current, historical, old_paths, proof, successful


def forecast_items(record, kind):
    for site, row in record["sites"].items():
        for backend in BACKENDS:
            if kind == "validation":
                entry = row[backend]
                for arm in window_assess.ARMS:
                    yield site, backend, arm, entry.get("arms", {}).get(arm, entry)
            else:
                entry = row.get("backends", {}).get(backend, row)
                yield site, backend, "base", entry


def compare_replay(paths, current, historical, old_paths):
    """Control with unchanged weights: all attempts, arrays, sign flags and final states."""
    rows = []
    for kind in KINDS:
        before = {(s, b, a): item for s, b, a, item in forecast_items(historical[kind], kind)}
        after = {(s, b, a): item for s, b, a, item in forecast_items(current[kind], kind)}
        verify(before.keys() == after.keys(), "control trajectory identity")
        for (site, backend, arm), first in before.items():
            second = after[site, backend, arm]
            status = first["status"]
            verify(status == second["status"], "control failure status changed")
            row = dict(kind=kind, site=site, backend=backend, arm=arm, status=status)
            if status == "ok":
                previous, recent = old_paths[kind] / site / backend, paths[kind] / site / backend
                a = compact_package.read_npz(previous / f"{arm}.npz", first["daily"])
                b = compact_package.read_npz(recent / f"{arm}.npz", second["daily"])
                daily = signed_audit.compare_fields(a, b)
                final = signed_audit.compare_fields(
                    compact_package.read_npz(previous / f"{arm}-end.npz", first["final"]),
                    compact_package.read_npz(recent / f"{arm}-end.npz", second["final"]),
                )
                daily_max, final_max = max(daily.values()), max(final.values())
                np.testing.assert_array_equal(a["obs"][:, 0] == 0, b["obs"][:, 0] == 0)
                np.testing.assert_array_equal(a["obs"][:, 0] < 0, b["obs"][:, 0] < 0)
                verify(max(daily_max, final_max) <= signed_audit.ATOL, "control raw forecast changed")
                row.update(
                    max_daily_abs=daily_max, max_final_abs=final_max, zero_days_match=True, negative_days_match=True
                )
            else:
                verify(first.get("reason") == second.get("reason"), "control failure reason changed")
                row.update(max_daily_abs=None, max_final_abs=None, zero_days_match=None, negative_days_match=None)
            row["reason"] = first.get("reason")
            rows.append(row)
    verify(len(rows) == 68, "all control attempts")
    return rows


def extract(records, paths, ident, root, successful):
    """Use the same batch reducers for individual metrics, choices and physical outcomes."""
    rows, models = defaultdict(list), {}
    key = ("m48", "expanded", records["validation"]["seed"], "extended")
    bill = window_analysis.costs(records["fit"])
    batch_summary.add_variant(
        rows, key, records, bill, {}, seed_summary.targets(root, ident), paths, successful, models, {}
    )
    return rows, {b: models[(*key, b)] for b in BACKENDS}


def decision_pairs(before, after, backend):
    old, new = [
        {(r["site"], r["target"]): r for r in rows["choices"] if r["backend"] == backend} for rows in (before, after)
    ]
    return [
        dict(
            backend=backend,
            band=band,
            truth=truth,
            method=method,
            **batch_choices.group_counts(old, new, sites, targets, method),
        )
        for band, sites in batch_choices.groups(assess.DEVELOPMENT).items()
        for truth, targets in (("base", ("base",)), ("changed", window_assess.ARMS[1:]))
        for method in ("own", "shared")
    ]


def score_pairs(before, after, backend):
    """Preserve each metric's registered denominator, leave-one-site and complete-site gates."""
    results = {m: window_analysis.paired(before[m], after[m]) for m in batch_compare.METRICS}
    dev, time = batch_compare.decisions(results)
    pairs, sites = [], []
    for m, result in results.items():
        registered = assess.DEVELOPMENT if m in batch_compare.DEV_METRICS else window_long.MAIN
        header = dict(backend=backend, metric=m, unit=batch_compare.UNITS[m])
        pairs.append(
            dict(
                **header,
                **seed_compare.pair_fields(result, len(registered), len(registered)),
                **batch_compare.decision_fields(dev, time),
            )
        )
        sites.extend(
            seed_compare.site_rows(
                header,
                before[m],
                after[m],
                result,
                registered,
                dict.fromkeys(before[m], 1),
                dict.fromkeys(after[m], 1),
            )
        )
    return pairs, sites


def check_control_scores(before, after):
    """Decision choices must coincide and original scalar scores must repeat at numerical precision."""
    for name in ("development", "endpoints", "choices", "terms", "forecast", "windows", "annual"):
        a, b = before[name], after[name]
        verify(len(a) == len(b), f"control row count changed: {name}")
        for left, right in zip(a, b, strict=True):
            verify(left.keys() == right.keys(), f"control fields changed: {name}")
            for k, value in left.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(value, right[k], rtol=1e-12, atol=1e-10)
                else:
                    verify(value == right[k], f"control score changed: {name}/{k}")


def timing(records, paths, name):
    result = []
    for kind in ("fit", *KINDS):
        r = records[kind]
        path = Path(records["validation"]["fit_path"]) if kind == "fit" else paths[kind]
        result.append(
            dict(
                role=name,
                kind=kind,
                report=sha(path / "run.json"),
                weights=records["validation"]["fit"]["weights"],
                cpu=r["cpu"],
                git=r["git"],
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
                peak_mib=r["peak_mib"],
            )
        )
    return result


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(args.root.resolve() == assess.ROOT.resolve(), "fixed physical data root")
    verify(args.output.resolve().is_relative_to((args.root / assess.BRIDGE).resolve()), "B5 summary root")
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "CPU/thread contract")
    source = scripts(SOURCES)
    protocol = batch_assess.protocol_digest()
    verify(sha(seed_summary.choices.PLAN) == seed_summary.choices.PROTOCOL, "fixed three-choice protocol")
    paths = {k: getattr(args, k).resolve() for k in KINDS}
    current, historical, old_paths, proof, successful = load_pair(args.root, paths, ident)
    before, left = extract(historical, old_paths, ident, args.root, successful["historical"])
    after, right = extract(current, paths, ident, args.root, successful["current"])
    label = current["validation"]["objective"]

    rows = defaultdict(list)
    # Preserve each version's complete raw-score tables, including explicit failure rows.
    for name, data in (("historical", before), (label if label != "historical" else "control_replay", after)):
        for table, values in data.items():
            rows[table].extend(dict(objective=name, **item) for item in values)
        rows["work"].extend(
            timing(historical if name == "historical" else current, old_paths if name == "historical" else paths, name)
        )

    for backend in BACKENDS:
        pairs, sites = score_pairs(left[backend], right[backend], backend)
        rows["pairs"].extend(pairs)
        rows["sites"].extend(sites)
        rows["decisions"].extend(decision_pairs(before, after, backend))
    if current["validation"]["fit_kind"] == "control":
        rows["control_replay"] = compare_replay(paths, current, historical, old_paths)
        check_control_scores(before, after)
    verify(
        len(rows["attempts"]) == 136
        and len(rows["endpoints"]) == 40
        and len(rows["development"]) == 32
        and len(rows["pairs"]) == 12
        and len(rows["sites"]) == 90
        and len(rows["decisions"]) == 32,
        "B5 complete metric and failure grid",
    )
    verify(
        source == scripts(SOURCES)
        and protocol == batch_assess.protocol_digest()
        and all(sha(Path(p) / "run.json") == d for p, d in proof.items()),
        "B5 score inputs changed",
    )
    tables = seed_summary.scale.export(args.output, {k: v for k, v in rows.items() if v})
    record = dict(
        **identity(args),
        runtime=ident,
        source=source,
        protocol=protocol,
        objective=label,
        fit_kind=current["validation"]["fit_kind"],
        seed=current["validation"]["seed"],
        fit=current["validation"]["fit"],
        historical_fit=historical["validation"]["fit"],
        prediction_paths={k: str(v) for k, v in paths.items()},
        proof=proof,
        successful=successful,
        counts={k: len(v) for k, v in rows.items()},
        development=list(assess.DEVELOPMENT),
        main=list(window_long.MAIN),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    verify(record["peak_mib"] < 3072, "B5 summary memory limit")
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **tables))
    print(record["counts"], record["cpu_s"], record["wall_s"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
