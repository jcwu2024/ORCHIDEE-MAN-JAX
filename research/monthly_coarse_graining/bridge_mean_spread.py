"""B26 seed-to-seed spread of already exported same-site annual predictions."""

import argparse
import csv
import os
from itertools import product
from pathlib import Path
from statistics import fmean
from time import perf_counter, process_time

PARENTS = {"mean8": "joint", "mean20": "joint20"}
SEEDS, BACKENDS = (43, 71), ("strict", "signed")
BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/trials")
PLAN = Path(__file__).with_name("BRIDGE_MEAN_PROTOCOL.md")
PROTOCOL = "1efd9fba12d08d4f1a36f5664edd986f2f36305e9c3c5f24387f4b14f70dd42f"
TRANSFER = "2f5f8a0b7e6932118287543329db14c6bd68ba2bfab09c6649edaa07cc832b54"
REFERENCE = "aa14b7678f5e009dfadcc4c819e2c3375d21f5965dc2442ad47b4dc1b9d15a1d"
YEARS = tuple(range(1963, 2011))
WINDOWS = {"first24": (1963, 1986), "future24": (1987, 2010), "end2010": (2010, 2010)}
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
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--name", required=True, choices=PARENTS)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from .compact_audit import OBS, PARAMS, check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

STOCKS = ("AGB", "BGB")
UNITS = {v: "Mg dry matter ha-1" if v in STOCKS else "g C m-2 yr-1" for v in OBS}
MAIN_TABLES = ("annual_trajectories", "annual_attempts", "annual_pairs", "annual_pair_sites")
EXTRA_TABLES = ("TRAJECTORIES", "ATTEMPTS", "PAIRS", "PAIR_SITES")


def output_path(root, name):
    verify(name in PARENTS, "registered averaged-weight spread name")
    return Path(root) / BASE / name / "spread"


def sealed_tables(folder, main):
    """Hash the annual data and existing support tables before opening those TSVs."""
    seal = read_json(folder / "complete.json")
    digest = seal["run"]
    record = read_json(folder / "run.json", digest)
    files = {}
    if main:
        counts = record["counts"]
        verify(
            set(seal) == {"run", *(f"BRIDGE_TRIAL_DECISION_{k.upper()}" for k, n in counts.items() if n)},
            "original eight decision table seals",
        )
        for key in MAIN_TABLES:
            label = f"BRIDGE_TRIAL_DECISION_{key.upper()}"
            files[key] = dict(rows=counts[key], sha=seal[label], file=label + ".tsv")
    else:
        verify(
            seal == dict(run=digest) and record["format"] == 1 and record["status"] == "complete",
            "extra-site completed comparison receipt",
        )
        for key in EXTRA_TABLES:
            files[key] = dict(**record["tables"][key], file=f"BRIDGE_TRIAL_COMPARE_{key}.tsv")
    for info in files.values():
        check_file(folder / info["file"], info["sha"])
    tables = {}
    for key, info in files.items():
        with (folder / info["file"]).open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        verify(len(rows) == info["rows"], "sealed annual table row count")
        tables[key] = rows
    proof = dict(
        path=str(folder.resolve()),
        report=digest,
        receipt=sha(folder / "complete.json"),
        tables=files,
        resources={k: record[k] for k in ("cpu_s", "wall_s", "peak_mib", "peak_private_mib") if k in record},
    )
    return record, tables, proof


def bind_inputs(original, extra, name, ident, main):
    """The two sealed comparisons must describe the same four checkpoints and exposure."""
    baseline = PARENTS[name]
    models = (baseline, name)
    expected = {f"{m}/{s}" for m, s in product(models, SEEDS)}
    roster = extra["roster"]
    verify(
        original["objective"] == extra["candidate"] == name
        and original["reference"] == extra["baseline"] == baseline
        and original["runtime"] == extra["runtime"] == ident
        and original["protocols"]["transfer"] == extra["protocol"] == TRANSFER
        and extra["reference"] == REFERENCE
        and extra["main_window"] == "future24"
        and tuple(original["main"]) == tuple(main)
        and tuple(original["seeds"]) == SEEDS
        and tuple(original["backends"]) == BACKENDS
        and set(original["inputs"]) == set(extra["inputs"]) == expected
        and len(roster) == 16
        and sorted(r["rank"] for r in roster.values()) == list(range(1, 17))
        and not set(main) & set(roster)
        and len(main) == len(set(main)) == 8,
        "B26 sealed comparison identity and planned sites",
    )
    ranked = sorted(roster, key=lambda s: roster[s]["rank"])
    short, new = ranked[:4], ranked[4:]
    verify(
        len(short) == 4
        and len(new) == 12
        and all(roster[s]["group"] == "transfer" for s in short)
        and all(roster[s]["group"] == "added" for s in new),
        "B26 frozen transfer and new sites",
    )
    references = extra["inputs"][f"{baseline}/{SEEDS[0]}"]["references"]
    verify(references["expand_reference"] == REFERENCE, "B26 fixed physical reference")
    exposure = None
    for model, seed in product(models, SEEDS):
        key = f"{model}/{seed}"
        before, transfer = original["inputs"][key], extra["inputs"][key]
        ck, receipt = before["fit"], before["trial_proof"]
        windows = before["training_windows"]
        verify(
            ck == transfer["fit"]
            and receipt == transfer["acceptance"]
            and Path(before["fit_path"]).resolve() == Path(transfer["fit_path"]).resolve()
            and windows == transfer["training_windows"]
            and transfer["references"] == references
            and transfer["roster"] == roster
            and ck["step"] == receipt["step"] == 232
            and ck["network"] == dict(seed=seed, width=24, memory=48)
            and receipt["name"] == model
            and receipt["seed"] == seed
            and ck["report"] == receipt["report"]
            and ck["weights"] == receipt["weights"]
            and receipt["transfer"] == TRANSFER
            and (model != name or receipt["protocol"] == PROTOCOL)
            and receipt["nlong"] == (8 if name == "mean8" else 20)
            and len(windows) == 58
            and set(windows.values()) == {6, 24}
            and sum(v == 24 for v in windows.values()) == receipt["nlong"]
            and all(windows[s] == 24 for s in main)
            and all(windows[s] == 6 for s in short)
            and all(windows[s] == (6 if name == "mean8" else 24) for s in new),
            "same B26 mean/parent checkpoint and training exposure across comparisons",
        )
        if exposure is None:
            exposure = windows
        verify(windows == exposure, "unchanged B26 exposure across seeds and paired models")
    return dict(original8=list(main), new12=new, short4=short)


def number(value):
    if value in ("", None):
        return None
    x = float(value)
    verify(np.isfinite(x), "finite exported annual prediction")
    return x


def index(rows, key, expected):
    result = {key(r): r for r in rows}
    verify(len(rows) == len(result) == len(expected) and set(result) == expected, "B26 complete exported table grid")
    return result


def series(rows, suffix):
    values = [[number(row[f"{var}_{suffix}"]) for var in OBS] for row in rows]
    if all(x is None for row in values for x in row):
        return None
    verify(all(x is not None for row in values for x in row), "partially exported annual trajectory")
    return np.asarray(values, dtype=np.float64)


def original_path(root, model, seed):
    parent = BASE.parent
    if model == "joint":
        return (Path(root) / parent / "pair" / "assess" / "joint" / str(seed) / "long").resolve()
    return (Path(root) / BASE / model / "assess" / str(seed) / "long").resolve()


def trajectories(root, record, tables, name, members, main):
    """Normalize and check exported attempts and the 48 annual observations only."""
    models = (PARENTS[name], name)
    label_key = "objective" if main else "kind"
    attempt_key = "annual_attempts" if main else "ATTEMPTS"
    trajectory_key = "annual_trajectories" if main else "TRAJECTORIES"
    keys = set(product(models, SEEDS, BACKENDS, members))

    def key(row):
        return row[label_key], int(row["seed"]), row["backend"], row["site"]

    attempts = index(tables[attempt_key], key, keys)
    years = index(tables[trajectory_key], lambda r: (*key(r), int(r["year"])), {(*k, y) for k in keys for y in YEARS})
    canonical, data = {}, {}
    for k, attempt in attempts.items():
        model, seed, backend, site = k
        bound = record["inputs"][f"{model}/{seed}"]
        detail = [years[*k, year] for year in YEARS]
        state, ok = attempt["status"], attempt["status"] == "ok"
        if main:
            path = original_path(root, model, seed)
            dependencies = {Path(p).resolve(): h for p, h in bound["proof"].items()}
            verify(
                attempt["model"] == model
                and attempt["checkpoint"] == bound["fit"]["weights"]
                and attempt["report"] == dependencies[path]
                and state in ("ok", "failed"),
                "original eight annual checkpoint and long forecast identity",
            )
        else:
            spec = record["roster"][site]
            verify(
                attempt["fit"] == bound["fit"]["report"]
                and attempt["weights"] == bound["fit"]["weights"]
                and attempt["forecast_report"] == bound["forecast_report"]
                and attempt["teacher_status"] == spec["teacher_status"]
                and attempt["physical_verified"] == str(spec["physical_verified"])
                and all(
                    r["group"] == spec["group"]
                    and int(r["rank"]) == spec["rank"]
                    and r["cohort"] == ("transfer4" if spec["rank"] <= 4 else "new12")
                    for r in (attempt, *detail)
                ),
                "extra-site annual checkpoint and long forecast identity",
            )
        verify(
            int(attempt["training_years"]) == bound["training_windows"][site]
            and (ok or bool(attempt["reason"]))
            and all(
                r["status"] == state
                and (not main or r["model"] == model)
                and int(r["year_end_clock"]) == 35040 + 48 * 365 * (int(r["year"]) - 1962)
                for r in detail
            )
            and (not ok or all(attempt[f] for f in ("reference_sha", "daily_sha", "final_sha", "attempt_sha"))),
            "annual attempt availability and year-end clock",
        )
        physical, prediction, error = (series(detail, suffix) for suffix in ("physical", "predicted", "error"))
        verify(
            ok == (prediction is not None) == (error is not None) and (not main or physical is not None),
            "B26 exported annual availability",
        )
        if physical is not None:
            params = tuple(number(attempt[p]) for p in PARAMS)
            signature = (params, None if main else attempt["physical_sha"])
            verify(all(p is not None for p in params) and (main or signature[1]), "annual physical identity")
            if site in canonical:
                old, old_signature = canonical[site]
                verify(
                    signature == old_signature and np.array_equal(old, physical),
                    "different paired annual physical target",
                )
            else:
                canonical[site] = physical, signature
        if ok:
            verify(physical is not None, "missing prediction physical reference")
            np.testing.assert_allclose(prediction - physical, error, rtol=1e-12, atol=1e-12)
        data[k] = dict(
            status=state,
            physical=physical,
            prediction=prediction,
            reason=attempt["reason"],
            attempt=attempt,
            training_years=int(attempt["training_years"]),
            forecast=attempt["report"] if main else attempt["forecast_report"],
            weights=bound["fit"]["weights"],
            fit_report=bound["fit"]["report"],
        )
    return data


def mean(values):
    return fmean(values) if values else None


def same(value, expected):
    actual = number(value)
    if actual is None or expected is None:
        return actual is expected
    return bool(np.isclose(actual, expected, rtol=1e-12, atol=1e-12))


def available(data, model, backend, site):
    return sum(data[model, seed, backend, site]["status"] == "ok" for seed in SEEDS)


def agb_mae(data, model, backend, site):
    """Independently match the existing future-window AGB MAE site support."""
    if available(data, model, backend, site) != len(SEEDS):
        return None
    j = OBS.index("AGB")
    return fmean(
        float(np.abs(item["prediction"][24:, j] - item["physical"][24:, j]).mean())
        for item in (data[model, seed, backend, site] for seed in SEEDS)
    )


def check_pair_support(tables, data, name, groups, main):
    """Bind the four-trajectory intersection to the exported two-seed comparison support."""
    baseline = PARENTS[name]
    pair_key, site_key = ("annual_pairs", "annual_pair_sites") if main else ("PAIRS", "PAIR_SITES")
    selected = {
        k: [
            r
            for r in tables[k]
            if r["aggregation"] == "two_seed_site_mean"
            and r["window"] == "future24"
            and r["variable"] == "AGB"
            and r["metric"] == "mae"
            and (main or r["cohort"] in groups)
        ]
        for k in (pair_key, site_key)
    }

    def key(row):
        return ("original8" if main else row["cohort"], row["backend"])

    pairs = index(selected[pair_key], key, set(product(groups, BACKENDS)))
    sites = index(
        selected[site_key],
        lambda r: (*key(r), r["site"]),
        {(g, b, s) for (g, members), b in product(groups.items(), BACKENDS) for s in members},
    )
    checks = []
    for (group, members), backend in product(groups.items(), BACKENDS):
        pair = pairs[group, backend]
        old, new = ([s for s in members if available(data, m, backend, s) == len(SEEDS)] for m in (baseline, name))
        common = [s for s in members if s in old and s in new]
        if main:
            verify(
                pair["objective"] == name
                and pair["reference"] == baseline
                and int(pair["expected"]) == len(members)
                and int(pair["before_n"]) == len(old)
                and int(pair["after_n"]) == len(new)
                and int(pair["n"]) == len(common)
                and set(filter(None, pair["missing_before"].split(","))) == set(members) - set(old)
                and set(filter(None, pair["missing_after"].split(","))) == set(members) - set(new)
                and same(pair["before_mean"], mean([agb_mae(data, baseline, backend, s) for s in common]))
                and same(pair["after_mean"], mean([agb_mae(data, name, backend, s) for s in common])),
                "original eight exported comparison support",
            )
        else:
            verify(
                pair["candidate_model"] == name
                and pair["baseline_model"] == baseline
                and int(pair["expected"]) == len(members)
                and int(pair["n_baseline"]) == len(old)
                and int(pair["n_candidate"]) == len(new)
                and int(pair["n_paired"]) == len(common)
                and set(filter(None, pair["common_sites"].split(","))) == set(common)
                and same(pair["baseline"], mean([agb_mae(data, baseline, backend, s) for s in common]))
                and same(pair["candidate"], mean([agb_mae(data, name, backend, s) for s in common])),
                "extra-site exported comparison support",
            )
        for site in members:
            row = sites[group, backend, site]
            old_n, new_n = (available(data, m, backend, site) for m in (baseline, name))
            a, b = (agb_mae(data, m, backend, site) for m in (baseline, name))
            if main:
                verify(
                    row["objective"] == name
                    and row["reference"] == baseline
                    and int(row["before_seed_n"]) == old_n
                    and int(row["after_seed_n"]) == new_n
                    and same(row["before"], a)
                    and same(row["after"], b),
                    "original exported paired site",
                )
            else:
                verify(
                    row["candidate_model"] == name
                    and row["baseline_model"] == baseline
                    and int(row["baseline_count"]) == old_n
                    and int(row["candidate_count"]) == new_n
                    and row["paired"] == str(site in common)
                    and same(row["baseline"], a)
                    and same(row["candidate"], b),
                    "extra exported paired site",
                )
        checks.append(
            dict(
                cohort=group,
                backend=backend,
                expected=len(members),
                baseline_n=len(old),
                candidate_n=len(new),
                common_n=len(common),
                common_sites=",".join(common),
            )
        )
    return checks


def spread_tables(data, groups, name):
    """Compute per-site absolute seed difference first, then the equal-site mean."""
    baseline = PARENTS[name]
    models = (baseline, name)
    expected = set(product(models, SEEDS, BACKENDS, [s for members in groups.values() for s in members]))
    verify(set(data) == expected, "all 24 original and extra seed forecast slots")
    summaries, sites, attempts = [], [], []
    for (cohort, members), backend in product(groups.items(), BACKENDS):
        complete = {m: [s for s in members if available(data, m, backend, s) == len(SEEDS)] for m in models}
        common = [s for s in members if all(s in complete[m] for m in models)]
        differences = {
            (m, s): np.abs(data[m, SEEDS[0], backend, s]["prediction"] - data[m, SEEDS[1], backend, s]["prediction"])
            for m, s in product(models, common)
        }
        for model, seed, site in product(models, SEEDS, members):
            item = data[model, seed, backend, site]
            row = item["attempt"]
            attempts.append(
                dict(
                    cohort=cohort,
                    model=model,
                    seed=seed,
                    backend=backend,
                    site=site,
                    status=item["status"],
                    reason=item["reason"],
                    training_years=item["training_years"],
                    forecast_report=item["forecast"],
                    fit_report=item["fit_report"],
                    weights=item["weights"],
                    physical_sha=row.get("physical_sha"),
                    reference_sha=row["reference_sha"],
                    daily_sha=row["daily_sha"],
                    final_sha=row["final_sha"],
                    attempt_sha=row["attempt_sha"],
                    **{param: row[param] for param in PARAMS},
                    common_site=site in common,
                )
            )
        for (window, (first, last)), (j, variable) in product(WINDOWS.items(), enumerate(OBS)):
            values = {
                (m, s): float(differences[m, s][first - YEARS[0] : last - YEARS[0] + 1, j].mean())
                for m, s in product(models, common)
            }
            header = dict(
                candidate_model=name,
                baseline_model=baseline,
                cohort=cohort,
                backend=backend,
                window=window,
                first_year=first,
                last_year=last,
                years=last - first + 1,
                variable=variable,
                unit=UNITS[variable],
            )
            for site in members:
                old, new = (values.get((m, site)) for m in models)
                sites.append(
                    dict(
                        **header,
                        site=site,
                        common=site in common,
                        **{
                            f"{role}_{seed}_status": data[m, seed, backend, site]["status"]
                            for role, m in (("baseline", baseline), ("candidate", name))
                            for seed in SEEDS
                        },
                        baseline_training_years=data[baseline, SEEDS[0], backend, site]["training_years"],
                        candidate_training_years=data[name, SEEDS[0], backend, site]["training_years"],
                        baseline_seed_n=available(data, baseline, backend, site),
                        candidate_seed_n=available(data, name, backend, site),
                        baseline_spread=old,
                        candidate_spread=new,
                        spread_change=None if old is None else new - old,
                    )
                )
            a, b = (mean([values[m, s] for s in common]) for m in models)
            delta = None if a is None else b - a
            summaries.append(
                dict(
                    **header,
                    expected=len(members),
                    baseline_n=len(complete[baseline]),
                    candidate_n=len(complete[name]),
                    common_n=len(common),
                    common_sites=",".join(common),
                    missing_baseline=",".join(s for s in members if s not in complete[baseline]),
                    missing_candidate=",".join(s for s in members if s not in complete[name]),
                    baseline_spread=a,
                    candidate_spread=b,
                    spread_change=delta,
                    reduction_pct=None if not a else -100 * delta / a,
                )
            )
    return dict(SPREAD=summaries, SPREAD_SITES=sites, ATTEMPTS=attempts)


def collect(root, ident, name):
    from . import window_long

    baseline = PARENTS[name]
    base = Path(root) / BASE
    decision, original, first = sealed_tables(base / name / "decision" / baseline, main=True)
    comparison, extra, second = sealed_tables(base / f"{name}_vs_{baseline}", main=False)
    groups = bind_inputs(decision, comparison, name, ident, window_long.MAIN)
    extra_groups = {k: groups[k] for k in ("new12", "short4")}
    # The earlier transfer report called the four consistently short records transfer4.
    long_data = trajectories(root, decision, original, name, groups["original8"], main=True)
    extra_data = trajectories(root, comparison, extra, name, extra_groups["new12"] + extra_groups["short4"], main=False)
    support = check_pair_support(original, long_data, name, {"original8": groups["original8"]}, main=True)
    transfer_support = check_pair_support(
        extra, extra_data, name, {"new12": groups["new12"], "transfer4": groups["short4"]}, main=False
    )
    support.extend(dict(r, cohort="short4" if r["cohort"] == "transfer4" else r["cohort"]) for r in transfer_support)
    tables = spread_tables(long_data | extra_data, groups, name)
    tables["SUPPORT"] = support
    return tables, groups, dict(original=first, extra=second), decision["inputs"]


def run(args):
    from . import bridge_expand_time_report as review
    from .confirm_inputs import worktree_identity

    wall, cpu = perf_counter(), process_time()
    verify(
        args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve()
        and args.output.resolve() == output_path(args.root, args.name).resolve()
        and not args.output.exists()
        and sha(PLAN) == PROTOCOL,
        "registered B26 spread directory and protocol",
    )
    proc, ident = runtime(args)
    worktree = worktree_identity()
    verify(
        proc.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in ENV.items()), "B26 single CPU runtime"
    )
    source = scripts(("bridge_mean_spread", "window_long"))
    tables, groups, proofs, identities = collect(args.root, ident, args.name)
    for item in proofs.values():
        folder = Path(item["path"])
        verify(
            sha(folder / "run.json") == item["report"] and sha(folder / "complete.json") == item["receipt"],
            "changed input comparison receipt",
        )
        for info in item["tables"].values():
            check_file(folder / info["file"], info["sha"])
    verify(source == scripts(("bridge_mean_spread", "window_long")) and sha(PLAN) == PROTOCOL, "changed spread source")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {k: review.table(args.output / f"BRIDGE_MEAN_SPREAD_{k}.tsv", v) for k, v in tables.items()}
    memory = proc.memory_info()
    record = dict(
        **identity(args),
        format=1,
        status="complete",
        worktree=worktree,
        runtime=ident,
        source=source,
        protocol=PROTOCOL,
        candidate=args.name,
        baseline=PARENTS[args.name],
        reference=REFERENCE,
        groups=groups,
        seeds=SEEDS,
        backends=BACKENDS,
        windows=WINDOWS,
        units=UNITS,
        inputs=proofs,
        interpretation="Smaller seed spread does not imply greater predictive accuracy.",
        checkpoints={k: v["fit"] for k, v in identities.items()},
        tables=files,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=memory.peak_wset / 2**20,
        peak_private_mib=memory.peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(args.name, {k: v["rows"] for k, v in files.items()}, flush=True)
    return record


if __name__ == "__main__":
    run(cli)
