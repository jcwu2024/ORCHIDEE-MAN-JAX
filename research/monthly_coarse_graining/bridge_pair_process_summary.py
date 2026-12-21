"""Read back B10 forecasts and compare each objective with both registered controls."""

import argparse
import os
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time
from types import SimpleNamespace

if __name__ == "__main__":
    import psutil

    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    options = cli.parse_args()
    psutil.Process().cpu_affinity([options.cpu])

# ruff: noqa: E402
from . import bridge_pair_process as proc
from . import bridge_process_summary as b5
from . import bridge_report as audit
from . import shared_score
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

BASELINE = "extended"
MODES = (BASELINE, *proc.OBJECTIVES)
SOURCES = tuple(dict.fromkeys(proc.SOURCES + b5.SOURCES + ("shared_score", "bridge_pair_process_summary")))
COMPARISONS = tuple((BASELINE, m) for m in proc.OBJECTIVES) + tuple(("grouped", m) for m in proc.OBJECTIVES[1:])
COHORTS = ("all58", "long8", "other50")
EXTRA_LEVELS = ("humrel_mae", "humrel_bias", "qsurf_mae", "qsurf_bias")


def carbon_components(truth, forecast):
    """Unsmoothed monthly/annual normalized errors, with a shared physical-base scale."""
    score = shared_score.score(truth, forecast)
    direct, response = score["trajectory"], score["response"]
    result = dict(A=score["A"], B=mean(direct["base"].values()), D=score["D"])
    for var in shared_score.OBS:
        result.update(
            {
                "A_" + var: mean(direct[a][var] for a in audit.ARMS),
                "B_" + var: direct["base"][var],
                "D_" + var: mean(response[a][var] for a in audit.ARMS[1:]),
            }
        )
    for prefix, by_arm in (("A", direct), ("D", response)):
        for arm, fields in by_arm.items():
            result[f"{prefix}_{arm}"] = mean(fields.values())
            result.update({f"{prefix}_{arm}_{var}": value for var, value in fields.items()})
    return result


def read_carbon(path):
    """The caller authenticates the NPZ before reading these two arrays only."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        obs = data["obs"]
        clock = data["clock"]
    verify(obs.shape == (audit.DAYS, 6) and obs.dtype == np.float64 and np.isfinite(obs).all(), "daily carbon")
    np.testing.assert_array_equal(clock, 35040 + 48 * np.arange(1, audit.DAYS + 1))
    verify(np.abs(obs[:, 0] - obs[:, 1] - obs[:, 4:].sum(1)).max() < 1e-8, "daily carbon closure")
    return obs


def check_site(folder, record, site, source):
    row, _, _, teacher = source
    ticket = audit.read_json(folder / site / "site.json", record["receipts"][site])
    verify(
        ticket["site"] == site
        and ticket["case"] == row["case"]
        and ticket["report"] == row["report"]
        and ticket["reference"] == row["arms"]
        and tuple(ticket["arms"]) == audit.ARMS,
        "forecast-to-teacher citation",
    )
    for arm, item in ticket["arms"].items():
        if item["status"] == "ok":
            verify(item["params"] == teacher["arms"][arm]["parameters"], "parameter arm")
            if site == proc.trace.REFERENCE:
                control = item["control"]
                verify(
                    control["pass_all"] and control["max_abs"] <= 1e-8 and control["mismatch"] == 0,
                    "public signed forecast control",
                )


def carbon_readback(tables, bundles, sources, sites):
    """Check B3/B10 A and D against raw readback and add B and component metrics."""
    for site in sites:
        source = sources[site]
        for folder, record in bundles.values():
            check_site(folder, record, site, source)
        keys = [k for k in bundles if (*k, site) in tables["scores"]]
        if not keys:
            continue
        row, teacher_root, _, _ = source
        teacher = {
            a: read_carbon(audit.checked(teacher_root / "labels" / site / (a + ".npz"), row["arms"][a]))
            for a in audit.ARMS
        }
        for mode, seed in keys:
            folder, _ = bundles[mode, seed]
            # inspect_trace already checked every successful predicted packet SHA.
            forecast = {a: read_carbon(folder / site / (a + ".npz")) for a in audit.ARMS}
            score = carbon_components(teacher, forecast)
            stored = tables["scores"][mode, seed, site]
            for name in ("A", "D"):
                audit.close(stored[name], score[name], (mode, seed, site, name, "raw readback"))
            stored.update(score)


def load(root):
    bridge = root / proc.b5.fit.BASE
    baseline_metrics = bridge / "metrics"
    old = audit.read_json(baseline_metrics / "run.json", proc.b5.B3)
    verify(
        audit.read_json(baseline_metrics / "complete.json")["run"] == proc.b5.B3
        and old["protocol"] == proc.trace.PLAN_SHA
        and old["physics"] == audit.PHYSICS
        and not old["pilot"],
        "historical B3 metrics",
    )
    audit.checked_sources(old["source"], Path(__file__).parent)
    proof, seen, bundles, controls = {}, {}, {}, {}
    selection = None
    for seed in proc.SEEDS:
        folder = bridge / "trace" / BASELINE / str(seed)
        evidence = old["evidence"][BASELINE + str(seed)]
        r = audit.read_json(folder / "run.json", evidence["report"])
        verify(
            audit.read_json(folder / "complete.json") == dict(run=evidence["report"], sites=58)
            and r["checkpoint"] == evidence["checkpoint"]
            and r["cpu_s"] == evidence["cpu_s"]
            and r["checkpoint"]["report"] == audit.CHECKPOINTS[BASELINE, seed]
            and r["runtime"] == old["runtime"]
            and r["protocol"] == proc.trace.PLAN_SHA
            and not r["control"],
            "historical B3 forecast",
        )
        audit.checked_sources(r["source"], Path(__file__).parent)
        if selection is None:
            selection = r["selection"]
        verify(selection == r["selection"], "historical training selection")
        bundles[BASELINE, seed] = (folder, r)
        seen[BASELINE, seed] = b5.inspect_trace(folder, r, seed, BASELINE)
        proof[f"{BASELINE}/{seed}"] = evidence["report"]
        controls[seed] = proc.b5.control_receipt(root, seed)
    roster, sources = audit.source_roster(root, selection)
    sites = bundles[BASELINE, 43][1]["sites"]
    verify(sites == bundles[BASELINE, 71][1]["sites"] and set(sites) == set(roster), "six-year station domain")
    tables = b5.read_tables(baseline_metrics, old, seen)
    data = SimpleNamespace(rows=roster, extended=audit.LONG)
    for mode, seed in product(proc.OBJECTIVES, proc.SEEDS):
        folder = root / proc.BASE / "process" / mode / str(seed)
        r, digest = proc.sealed(folder, mode, seed)
        prior = bundles[BASELINE, seed][1]
        ck = r["checkpoint"]
        expected = root / proc.BASE / "fit" / mode / str(seed)
        verify(root / ck["folder"] == expected, "B10 continuation directory")
        training = audit.read_json(expected / "run.json", ck["report"])
        audit.checked_sources(training["source"], Path(__file__).parent)
        start = proc.original_start(root, seed)
        verify(
            r["selection"] == prior["selection"]
            and r["sites"] == prior["sites"]
            and r["runtime"] == prior["runtime"]
            and r["control"] == controls[seed]
            and ck["start"] == start
            and ck["network"] == prior["checkpoint"]["network"]
            and proc.trace.shared_assess.provenance(expected, proc.UPDATES, training["roster"])
            == {k: ck[k] for k in ("report", "step", "weights", "network")},
            "B10 paired forecast provenance",
        )
        proc.check_fit(training, mode, seed, r["runtime"], data, start)
        entry = training["checkpoints"][str(proc.UPDATES)]
        audit.checked(expected / entry["file"], ck["weights"])
        proof[f"{mode}/{seed}"] = digest
        bundles[mode, seed] = (folder, r)
        seen[mode, seed] = b5.inspect_trace(folder, r, seed, mode)
        current = b5.read_tables(folder, r, {(mode, seed): seen[mode, seed]})
        for name, rows in current.items():
            verify(not tables[name].keys() & rows.keys(), "duplicate metric")
            tables[name].update(rows)
    carbon_readback(tables, bundles, sources, sites)
    return tables, sites, seen, proof, controls


def process_fields(tables):
    levels, changes, scores = b5.process_fields(tables)
    for k, row in levels.items():
        target = tables["targets"][(*k, "level")]
        row.update({f: target[f] for f in EXTRA_LEVELS})
    for k, row in scores.items():
        stored = tables["scores"][k]
        row.update({f: v for f, v in stored.items() if f not in audit.IDENTIFIERS | {"seed"}})
        row.update({f: mean(levels[(*k, arm)][f] for arm in audit.ARMS) for f in EXTRA_LEVELS})
    return levels, changes, scores


def grouped_sites(scores, sites, modes, seeds):
    return [s for s in sites if all((m, i, s) in scores for m, i in product(modes, seeds))]


def values(scores, mode, seeds, sites, metric):
    return [mean(scores[mode, i, s][metric] for i in seeds) for s in sites]


def average(v):
    return mean(v) if v else None


def counts(delta):
    return dict(lower=sum(x < 0 for x in delta), higher=sum(x > 0 for x in delta), equal=sum(x == 0 for x in delta))


def comparisons(scores, sites, metrics):
    absolute, pairs, interactions = [], [], []
    for cohort in COHORTS:
        domain = [s for s in sites if cohort == "all58" or audit.cohort(s) == cohort]
        for seeds in ((43,), (71,), proc.SEEDS):
            seed = "both" if len(seeds) == 2 else seeds[0]
            valid = {m: grouped_sites(scores, domain, (m,), seeds) for m in MODES}
            for metric in metrics:
                headers = dict(cohort=cohort, seed=seed, metric=metric, expected=len(domain))
                for mode, keep in valid.items():
                    absolute.append(
                        dict(
                            **headers,
                            mode=mode,
                            n=len(keep),
                            missing=",".join(s for s in domain if s not in keep),
                            mean=average(values(scores, mode, seeds, keep, metric)),
                        )
                    )
                for baseline, candidate in COMPARISONS:
                    keep = grouped_sites(scores, domain, (baseline, candidate), seeds)
                    a, b = (values(scores, m, seeds, keep, metric) for m in (baseline, candidate))
                    delta = [y - x for x, y in zip(a, b, strict=True)]
                    pairs.append(
                        dict(
                            **headers,
                            baseline=baseline,
                            candidate=candidate,
                            n=len(keep),
                            baseline_complete=len(valid[baseline]),
                            candidate_complete=len(valid[candidate]),
                            missing=",".join(s for s in domain if s not in keep),
                            baseline_mean=average(a),
                            candidate_mean=average(b),
                            delta=average(delta),
                            **counts(delta),
                        )
                    )
                keep = grouped_sites(scores, domain, proc.OBJECTIVES, seeds)
                arms = {m: values(scores, m, seeds, keep, metric) for m in proc.OBJECTIVES}
                delta = [j - b - d + g for g, b, d, j in zip(*(arms[m] for m in proc.OBJECTIVES), strict=True)]
                interactions.append(
                    dict(
                        **headers,
                        n=len(keep),
                        missing=",".join(s for s in domain if s not in keep),
                        **{m: average(v) for m, v in arms.items()},
                        interaction=average(delta),
                        **counts(delta),
                    )
                )
    return absolute, pairs, interactions


def training_gates(pairs):
    declared = {("base", "B"), ("response", "D"), ("joint", "B"), ("joint", "D")}
    gates = []
    for row in pairs:
        if (
            row["baseline"] == "grouped"
            and row["cohort"] == "all58"
            and row["seed"] in proc.SEEDS
            and (row["candidate"], row["metric"]) in declared
        ):
            gates.append(
                dict(
                    **row,
                    passed=row["n"] == row["expected"] == 58
                    and row["delta"] is not None
                    and row["delta"] < 0
                    and row["lower"] >= 30,
                )
            )
    verify(len(gates) == 8, "training-only gate completeness")
    return gates


def summarize(tables, sites, seen):
    levels, changes, scores = process_fields(tables)
    # Metric fields are fixed by the score definition and process reductions, including
    # when no complete station remains. No failure is converted to a zero value.
    metrics = tuple(next(iter(scores.values()))) if scores else ("A", "B", "D")
    absolute, pairs, interactions = comparisons(scores, sites, metrics)
    common = set(grouped_sites(scores, sites, MODES, proc.SEEDS))
    keep = {(m, i, s) for m, i, s in product(MODES, proc.SEEDS, common)}
    attempts = []
    for (mode, seed), records in seen.items():
        for (site, arm), status in records.items():
            key = (mode, seed, site, arm)
            attempts.append(
                dict(
                    mode=mode,
                    seed=seed,
                    site=site,
                    arm=arm,
                    cohort=audit.cohort(site),
                    status=status,
                    reason=tables["failures"].get(key, {}).get("reason", ""),
                )
            )
    outcome = dict(
        MEANS=absolute,
        PAIRS=pairs,
        INTERACTION=interactions,
        GATES=training_gates(pairs),
        ATTEMPTS=attempts,
        SITES=[
            dict(
                mode=m,
                seed=i,
                site=s,
                cohort=audit.cohort(s),
                complete=(m, i, s) in scores,
                **scores.get((m, i, s), {}),
            )
            for m, i, s in product(MODES, proc.SEEDS, sites)
        ],
        FAILURES=list(tables["failures"].values()),
    )
    if common:
        outcome["LEVELS"] = audit.aggregate(b5.by_arm(levels, keep))
        outcome["RESPONSE"] = audit.response_summary(b5.by_arm(changes, keep))
    return outcome, sorted(common)


def run(args):
    import psutil

    cpu, wall = process_time(), perf_counter()
    process = psutil.Process()
    process.cpu_affinity([args.cpu])
    root = args.root.resolve()
    verify(
        args.output.resolve() == (root / proc.BASE / "summaries" / "process_all").resolve()
        and sha(proc.PLAN) == proc.PLAN_SHA,
        "registered summary output",
    )
    source = scripts(SOURCES)
    tables, sites, seen, proof, controls = load(root)
    outcome, common = summarize(tables, sites, seen)
    verify(len(outcome["ATTEMPTS"]) == len(MODES) * len(proc.SEEDS) * 58 * 5, "attempt denominator")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in outcome.items():
        path = args.output / ("BRIDGE_PAIR_PROCESS_" + name + ".tsv")
        files[name] = audit.save(path, rows) if rows else proc.read.save(path, rows)
    verify(
        scripts(SOURCES) == source
        and process.cpu_affinity() == [args.cpu]
        and process.memory_info().peak_wset < 3 * 2**30,
        "summary source or resource changed",
    )
    result = dict(
        source=source,
        protocol=proc.PLAN_SHA,
        historical=proc.b5.B3,
        evidence=proof,
        controls=controls,
        objectives=proc.OBJECTIVES,
        common_all_modes_both_seeds=common,
        files=files,
        cpu=args.cpu,
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=process.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(run=audit.digest(args.output / "run.json")))
    print(files, result["cpu_s"], flush=True)


if __name__ == "__main__":
    run(options)
