"""B17 original-window controls and the four matched lag training costs."""

import argparse
import os
from itertools import product
from math import fsum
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
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

from . import bridge_lag_fit as fit
from . import bridge_report
from . import bridge_stage_cost as cost
from .compact_audit import read_json, sha
from .confirm_inputs import worktree_identity
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ROOT = Path("E:/ORCHIDEE-MAN-JAX")
SOURCES = tuple(dict.fromkeys((*fit.SOURCES, "bridge_report", "bridge_stage_cost", "bridge_lag_cost")))
WINDOWS = ("6", "24")
TIMES = ("cpu_s", "wall_s")


def build_cost(builds):
    """Lower and compile timings only, separate from loading and execution."""
    items = list(builds)
    return dict(
        **{f"build_{k}": fsum(v[stage][k] for v in items for stage in ("lower", "compile")) for k in TIMES},
        build_temp_bytes=max((v["temp_bytes"] for v in items), default=0),
    )


def window_builds(builds):
    verify(set(builds) == set(WINDOWS), "B17 compiled windows")
    return [builds[n][part] for n, part in product(WINDOWS, ("forward", "gradient"))]


def compilation(record):
    """Only builds actually executed in this B17 process, including the new control's B10 replay."""
    lag = build_cost(window_builds(record["builds"]))
    result = {f"lag_{k}": v for k, v in lag.items()}
    if record["control"]:
        original = build_cost(window_builds(record["original_builds"]))
        segment = build_cost(v for builds in record["segment"]["builds"].values() for v in builds)
        result.update({f"control_reference_{k}": v for k, v in original.items()})
        result.update({f"segment_{k}": v for k, v in segment.items()})
    return result


def proof_path(proof, path, digest):
    key = str(Path(path).resolve())
    verify(proof.setdefault(key, digest) == digest, "B17 different archived receipt")


def details(folder, record, digest, proof):
    """Preserve interrupted process costs and files without counting their copied history twice."""
    rows = []
    current, path, stamp = record, folder, digest
    while True:
        verify(path.resolve() not in {Path(r["folder"]).resolve() for r in rows}, "B17 cyclic resume path")
        proof_path(proof, path / "run.json", stamp)
        entries = [p for p in path.rglob("*") if p.is_file()]
        rows.append(
            dict(
                folder=str(path.resolve()),
                report=stamp,
                completed=current.get("completed", 0),
                cpu=current["cpu"],
                git=current["git"],
                cpu_s=current["cpu_s"],
                wall_s=current["wall_s"],
                peak_mib=current["peak_mib"],
                setup_cpu_s=current.get("setup_cpu_s"),
                entries=len(entries),
                bytes=sum(p.stat().st_size for p in entries),
                **compilation(current),
            )
        )
        if not current.get("resume"):
            break
        link = current["resume"]
        path, stamp = Path(link["folder"]), link["report"]
        previous = read_json(path / "run.json", stamp)
        n = previous["completed"]
        verify(
            link["step"] == n < current["completed"]
            and len(previous["history"]) == n
            and previous["history"] == current["history"][:n]
            and all(previous[k] == current[k] for k in ("contract", "starting", "initial")),
            "B17 resumed training prefix changed",
        )
        current = previous
    rows.reverse()
    return rows


def add_process_cost(run, segments):
    verify(len(segments) == run["resumed"] + 1, "B17 interrupted process count")
    keys = {k for s in segments for k in s if "_build_" in k}
    for key in sorted(keys):
        values = [s[key] for s in segments if key in s]
        run[key] = max(values) if key.endswith("_temp_bytes") else fsum(values)
    run.update(
        build_cpu_s=fsum(run.get(f"{part}_build_cpu_s", 0.0) for part in ("lag", "control_reference", "segment")),
        build_wall_s=fsum(run.get(f"{part}_build_wall_s", 0.0) for part in ("lag", "control_reference", "segment")),
        setup_cpu_s=fsum(s["setup_cpu_s"] for s in segments)
        if all(s["setup_cpu_s"] is not None for s in segments)
        else None,
        final_entries=segments[-1]["entries"],
        final_bytes=segments[-1]["bytes"],
        retained_entries=sum(s["entries"] for s in segments),
        retained_bytes=sum(s["bytes"] for s in segments),
    )


def epochs(record, mode, seed):
    """Retain the B10 station-level loss and gradient statistics for exactly four complete epochs."""
    years = record["contract"]["years"]
    verify(
        len(years) == 58
        and list(years.values()).count(6) == 50
        and list(years.values()).count(24) == 8
        and len(record["history"]) == 232
        and record["contract"]["total_years"] == 9840,
        "B17 registered exposure",
    )
    result = []
    for epoch in range(1, 5):
        row = cost.pair_epoch(record["history"], epoch, mode, seed)
        steps = [v for v in record["history"] if v["epoch"] == epoch]
        row.update(
            years=row["days"] // 365,
            examples=sum(len(v["examples"]) for v in steps),
            short_stations=sum(v["examples"][0]["years"] == 6 for v in steps),
            long_stations=sum(v["examples"][0]["years"] == 24 for v in steps),
        )
        verify(
            row["examples"] == 290 and row["short_stations"] == 50 and row["long_stations"] == 8, "B17 epoch coverage"
        )
        result.append(row)
    return result


def checks(control, mode, seed):
    """The two actual trajectory windows, plus the year-boundary split on the six-year row."""
    verify(
        set(control["checks"]) == set(control["reference"]) == set(WINDOWS),
        "B17 two control windows",
    )
    rows = []
    for n in WINDOWS:
        record = control["checks"][n]
        timing = record["timing"]
        old = control["reference"][n]
        row = dict(
            mode=mode,
            seed=seed,
            years=int(n),
            site=record["site"],
            original_cpu_s=old["cpu_s"],
            original_wall_s=old["wall_s"],
            lag_cpu_s=timing["cpu_s"],
            lag_wall_s=timing["wall_s"],
            **{
                k: record[k]
                for k in ("max_abs", "discrete_equal", "injection_norm", "inject_update", "full_norm", "full_update")
            },
            **{f"error_{k}": v for k, v in record["errors"].items()},
            **{
                f"{label}_{k}": value
                for label, builds in (("original", control["original_builds"]), ("lag", control["builds"]))
                for k, value in build_cost(builds[n][part] for part in ("forward", "gradient")).items()
            },
        )
        if n == "6":
            row.update(
                {f"segment_{k}": control["segment"][k] for k in ("max_abs", "repeat", "lag_norm", "injected_norm")}
            )
        rows.append(row)
    return rows


def add_run(data, proof, processes, folder, record, receipt, phase, mode, seed, control_report):
    if phase == "fit":
        cost.add_epochs(data, record, mode, seed, receipt, epochs(record, mode, seed))
    else:
        cost.append_run(data, record, mode, seed, receipt)
    row = data["runs"][-1]
    segments = details(folder, record, receipt, proof)
    add_process_cost(row, segments)
    checkpoint = record["checkpoints"]["232" if phase == "fit" else "0"]
    row.update(
        phase=phase,
        git=record["git"],
        parameters=record["parameters"],
        control_report=control_report,
        joint_report=record["contract"]["joint"],
        schedule=record["contract"]["schedule"],
        starting_weights=record["starting"]["weights"],
        initial_weights=record["checkpoints"]["0"]["sha"],
        initial_optimizer=record["checkpoints"]["0"]["optimizer_sha"],
        final_weights=checkpoint["sha"],
        final_optimizer=checkpoint["optimizer_sha"],
        years=row["days"] // 365,
        core_hours=row["cpu_s"] / 3600,
    )
    processes[f"{phase}/{mode}/{seed}"] = segments


def collect(root, ident):
    data, proof, processes = dict(runs=[], epochs=[], checks=[]), {}, {}
    for seed in fit.SEEDS:
        models = []
        for mode in fit.MODES:
            path = fit.location(root, "fit", mode, seed)
            record = fit.verify_fit(root, path)
            receipt = sha(path / "run.json")
            contract = record["contract"]
            control_stamp = contract["control_report"]
            control_path = fit.location(root, "control", mode, seed)
            control = read_json(control_path / "run.json", control_stamp)
            checkpoint = control["checkpoints"]["0"]
            verify(
                read_json(path / "complete.json") == dict(run=receipt, updates=232)
                and read_json(control_path / "complete.json") == dict(run=control_stamp)
                and not (control_path / "failure.json").exists()
                and control["control"] is True
                and record["control"] is False
                and record["feedback"] == control["feedback"] == mode
                and record["contract"]["seed"] == control["contract"]["seed"] == seed
                and control["runtime"] == record["runtime"] == ident
                and control["source"] == record["source"]
                and control["network"] == record["network"]
                and control["starting"] == record["starting"]
                and control["contract"]["protocol"] == contract["protocol"] == fit.PLAN_SHA
                and control["contract"]["joint"] == contract["joint"] == fit.JOINT[seed]
                and dict(sha=checkpoint["sha"], optimizer_sha=checkpoint["optimizer_sha"]) == record["initial"],
                "B17 control and final continuation identity",
            )
            proof_path(proof, root / fit.pair.BASE / "fit/joint" / str(seed) / "run.json", contract["joint"])
            add_run(data, proof, processes, control_path, control, control_stamp, "control", mode, seed, control_stamp)
            add_run(data, proof, processes, path, record, receipt, "fit", mode, seed, control_stamp)
            data["checks"].extend(checks(control, mode, seed))
            models.append(record)
        first, other = models
        verify(
            all(first[k] == other[k] for k in ("roster", "starting", "arms", "rate", "batch", "epochs"))
            and all(
                first["contract"][k] == other["contract"][k]
                for k in ("schedule", "years", "inputs", "coefficients", "joint", "total_years")
            ),
            "B17 matched canopy and water training",
        )
    verify(tuple(map(len, data.values())) == (8, 16, 8), "B17 complete cost grid")
    return data, proof, processes


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        args.root.resolve() == ROOT.resolve()
        and args.output.resolve() == (args.root / fit.BASE / "cost").resolve()
        and not args.output.exists()
        and sha(fit.PLAN) == fit.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B17 cost scope or numeric environment",
    )
    source = scripts(SOURCES)
    rows, proof, processes = collect(args.root, ident)
    verify(
        scripts(SOURCES) == source and all(sha(Path(p)) == digest for p, digest in proof.items()),
        "B17 cost source or saved receipt changed",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        key: bridge_report.save(args.output / f"BRIDGE_LAG_COST_{key.upper()}.tsv", values)
        for key, values in rows.items()
    }
    totals = {}
    for phase in ("control", "fit"):
        values = [r for r in rows["runs"] if r["phase"] == phase]
        totals[phase] = dict(
            runs=len(values),
            steps=sum(r["steps"] for r in values),
            days=sum(r["days"] for r in values),
            cpu_s=fsum(r["cpu_s"] for r in values),
            wall_s=fsum(r["wall_s"] for r in values),
            peak_mib=max(r["peak_mib"] for r in values),
            build_cpu_s=fsum(r["build_cpu_s"] for r in values),
        )
    record = dict(
        **identity(args),
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=fit.PLAN_SHA,
        inputs=proof,
        processes=processes,
        totals=totals,
        files=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(totals, files, flush=True)
    return record


if __name__ == "__main__":
    run(cli)
