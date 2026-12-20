"""Reconcile the prespecified repeated fits against their original six-year controls."""

import argparse
import math
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import (
    architecture_fit,
    capacity_fit,
    compact_package,
    daily_inverse,
    seed_assess,
    seed_compare,
    shared_data,
    shared_fit,
    shared_score,
    spatial_evidence,
    weak_directions,
    window_assess,
    window_fit,
    window_long,
    window_review,
)
from . import (
    network_comparison as original,
)
from . import (
    response_choices as choices,
)
from . import (
    scale_summary as scale,
)
from . import (
    seed_fit as fit,
)
from . import (
    training_replay as replay,
)
from . import (
    window_analysis as analysis,
)
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(original.SOURCES + seed_assess.SOURCES + fit.SOURCES + ("seed_compare", "seed_summary")))
SEEDS = (17, *fit.SEEDS)


def locations(root, family, task, seed):
    if seed != 17:
        base = root / fit.BASE / family
        sub = Path(task) / str(seed)
        return {
            "pre": base / "fit" / sub / "pre",
            "fit": base / "fit" / sub / "short",
            **{k: base / k / sub for k in ("validation", "long")},
        }
    if family == "m48":
        base, sub = window_review.locations(root, task, "short")
        parent = (
            root / window_fit.BASE / replay.ARCHIVES["conditional"][0]
            if task == "core29"
            else base / "fit" / task / "pre"
        )
    else:
        base = root / (capacity_fit.BASE if family == "m96" else architecture_fit.BASE / family)
        sub = Path(task) / "short"
        parent = base / "fit" / task / "pre"
    return dict(pre=parent, **{k: base / k / sub for k in ("fit", "validation", "long")})


def training_stream(r, sites, task, mode, seed):
    """Reconstruct both complete optimizer streams, even in the archived first pass."""
    tasks = list(shared_fit.steps(SimpleNamespace(rows=sites), 20 if mode == "pre" else 10, seed, 2))
    verify(
        len(tasks) == capacity_fit.STEPS[task][mode != "pre"] == len(r["history"]) == r["completed"],
        "missing scheduled updates",
    )
    for i, (row, (epoch, keys)) in enumerate(zip(r["history"], tasks, strict=True), 1):
        verify(
            row["epoch"] == epoch
            and row["step"] == i
            and [v["key"] for v in row["examples"]] == [list(k) for k in keys]
            and all(v.get("years", 6) == 6 for v in row["examples"]),
            "unpaired training samples",
        )
    return dict(steps=len(tasks), examples=sum(len(k) for _, k in tasks), singletons=sum(len(k) == 1 for _, k in tasks))


def checkpoint(folder, r, step):
    item = r["checkpoints"][str(step)]
    return fit.restore(folder / item["file"], item["sha"], r["network"])


def exact(cache, key, value):
    check = replay.compare_tree(cache.setdefault(key, value), value)
    verify(check["max_abs"] == 0, "unmatched normalization or initialization")
    return check["count"]


def forecasts(root, ident, paths, key, prior, proof):
    pre, pdigest = weak_directions.complete_report(paths["pre"])
    joint, digest = weak_directions.complete_report(paths["fit"])
    verify(
        joint["starting"]["report"] == pdigest
        and joint["network"] == pre["network"]
        and joint["starting"]["weights"]
        == pre["checkpoints"][str(pre["completed"])]["sha"]
        == joint["checkpoints"]["0"]["sha"]
        and pre["roster"] == joint["roster"]
        and pre["physics"] == joint["physics"] == replay.PHYSICS,
        "changed pretraining",
    )
    proof[str(paths["pre"])] = pdigest
    proof[str(paths["fit"])] = digest
    if prior is not None:
        verify(digest == prior["resources"][key + "_fit"]["report"], "changed first-pass fit")
    reports = {}
    for name in ("validation", "long"):
        path = paths[name]
        if prior is None:
            record, actual, _ = seed_assess.readback(root, path, ident)
            verify(Path(record["fit_path"]).resolve() == paths["fit"].resolve(), "different evaluation fit path")
        else:
            record, actual = weak_directions.complete_report(path)
            verify(actual == prior["resources"][key + "_" + name]["report"], "changed first-pass assessment")
        verify(
            record["fit"]["report"] == digest
            and record["fit"]["network"] == joint["network"]
            and record["fit"]["weights"] == joint["checkpoints"][str(joint["completed"])]["sha"],
            "different assessment weights",
        )
        proof[str(path)] = actual
        reports[name] = record
    return pre, joint, reports["validation"], reports["long"]


def targets(root, ident):
    panel = root / window_long.PANEL
    roster = shared_data.roster(panel, "validation")
    labels = {}
    for row in roster["rows"]:
        if row["status"] == "admitted":
            case = shared_data.load_case(panel, ident, replay.PHYSICS, row)
            raw, proof = window_assess.reference(panel, row, case, replay.PHYSICS)
            labels[row["site"]] = raw, proof, choices.observations(raw)
    verify(len(roster["rows"]) == 8 and len(labels) == 7, "development reference count")
    return roster, labels


def selections(path, model, report, reference):
    roster, labels = reference
    verify(report["roster"] == roster and tuple(report["arms"]) == choices.ARMS, "different development target")
    picked, terms, status = [], [], []
    for site, entry in report["sites"].items():
        for backend in analysis.BACKENDS:
            item = entry[backend]
            key = dict(model=model, backend=backend, site=site)
            status.append(dict(**key, status=item["status"]))
            if item["status"] != "ok":
                verify(
                    (site not in labels and item["status"].startswith("physical_"))
                    or (site in labels and item["status"] == "model_failed"),
                    "technical failure",
                )
                continue
            raw, proof, windows = labels[site]
            verify(spatial_evidence.close(entry["reference"], proof), "changed physical labels")
            arrays = {
                arm: compact_package.read_npz(path / site / backend / (arm + ".npz"), item["arms"][arm]["daily"])["obs"]
                for arm in choices.ARMS
            }
            verify(spatial_evidence.close(item["score"], shared_score.score(raw, arrays)), "changed forecast scores")
            candidate = {arm: np.asarray(daily_inverse.observe(a[:1095])) for arm, a in arrays.items()}
            decisions, changes = choices.evaluate(*windows, candidate)
            picked.extend(dict(**key, **row) for row in decisions)
            terms.extend(dict(**key, **row) for row in changes)
    return dict(choices=picked, terms=terms, status=status, counts=choices.counts(picked, status))


def endpoints(long, info, backend, refs):
    records = []
    verify(tuple(long["sites"]) == window_long.SITES, "long forecast denominator")
    for site, entry in long["sites"].items():
        item = entry.get("backends", {}).get(backend, {})
        fields = original.endpoint_fields(item)
        if fields["T"] is not None:
            ref = (fields["AGB_reference"], fields["BGB_reference"])
            verify(refs.setdefault(site, ref) == ref, "changed long stock reference")
        records.append(dict(site=site, role=entry["role"], status=item.get("status", entry["status"]), **fields))
    valid = {r["site"]: r for r in records if r["role"] == "main" and r["status"] == "ok"}
    verify({s: r["T"] for s, r in valid.items()} == info["future"], "unmatched future scores")
    mae = {
        k + "_mae": (math.fsum(abs(r[k + "_error"]) for r in valid.values()) / 8 if len(valid) == 8 else None)
        for k in ("AGB", "BGB")
    }
    return records, mae


def outline(info, work):
    directions = info["directions"].values()
    verify(info["planned"] == 8 and 0 <= work["max_live"] < 1e-8, "development denominator or carbon check")
    return dict(
        development_n=info["D"]["n"],
        long_n=info["T"]["n"],
        **{k: info[k]["mean"] for k in (*analysis.MEASURES, "T")},
        D_worst=info["D"]["max"],
        D_site=info["D"]["max_site"],
        T_worst=info["T"]["max"],
        T_site=info["T"]["max_site"],
        eligible_signs=sum(v["informative"] for v in directions),
        right_signs=sum(v["correct"] for v in directions),
        training_balance=work["max_live"],
        forecast_balance=info["closure"]["live_gC"],
    )


def assemble(root, ident, scope):
    reports, diagnostics, proof = original.load_all(root, ident)
    old = original.tables(reports, diagnostics)
    baseline = {(r["family"], r["trial"], r["backend"]): r for r in old["overview"]}
    verify(sha(choices.PLAN) == choices.PROTOCOL, "three-choice protocol")
    reference = targets(root, ident)
    home = root / fit.BASE
    tasks = list(fit.SITES) if scope == "all" else ["expanded"]
    models, controls, init, norm, refs, rosters = {}, {}, {}, {}, {}, {}
    rows = {k: [] for k in ("overview", "learning", "checks", "endpoints", "choices", "terms", "counts", "status")}
    rows["replays"] = []
    for family in original.FAMILIES:
        controls[family] = fit.controls(root, family)
        for mode, digest in controls[family].items():
            folder = home / family / "control" / mode
            archive, _ = fit.reference(root, family, mode)
            r = replay.read(folder / "run.json")
            verify(
                r["reference"] == sha(archive / "run.json"),
                "wrong seed-17 control archive",
            )
            rows["replays"].append(
                dict(
                    family=family,
                    mode=mode,
                    cpu=r["cpu"],
                    cpu_s=r["cpu_s"],
                    report=digest,
                    replayed_values=sum(v["replay"]["count"] for v in r["history"]),
                    diagnostic_max=max(v["replay"]["max_abs"] for v in r["history"]),
                    identical_checkpoint_pairs=sum(v["identical_files"] for v in r["checks"].values()),
                    checkpoint_max=max(v["numeric"]["max_abs"] for v in r["checks"].values()),
                )
            )
            proof[str(folder)] = digest
        for task in tasks:
            trial = task + "_short"
            key = trial if family == "m48" else family + "_" + trial
            for seed in SEEDS:
                paths = locations(root, family, task, seed)
                prior = reports[family] if seed == 17 else None
                pre, joint, dev, long = forecasts(root, ident, paths, key, prior, proof)
                tag = dict(family=family, task=task, seed=seed)
                model = f"{family}_{task}_{seed}"
                sites = list(joint["contract"]["years"])
                verify(
                    len(sites) == fit.SITES[task]
                    and set(joint["contract"]["years"].values()) == {6}
                    and joint["network"] == fit.configuration("core29", "short", family, seed)
                    and (sites, joint["roster"]) == rosters.setdefault(task, (sites, pre["roster"]))
                    and joint["parameters"] == fit.COUNTS[family],
                    "changed six-year fit",
                )
                p, s = checkpoint(paths["pre"], pre, 0)
                n_init = exact(init, (family, seed), p)
                n_scale = exact(norm, task, s)
                for folder, fitted in ((paths["pre"], pre), (paths["fit"], joint)):
                    _, final_scale = checkpoint(folder, fitted, fitted["completed"])
                    exact(norm, task, final_scale)
                for r, mode in ((pre, "pre"), (joint, "short")):
                    rows["checks"].append(
                        dict(
                            **tag,
                            mode=mode,
                            initial_values=n_init,
                            normalization_values=n_scale,
                            **training_stream(r, sites, task, mode, seed),
                        )
                    )
                work = analysis.costs(joint)
                rows["learning"].extend(
                    dict(**tag, epoch=epoch, mean_example_loss=loss) for epoch, loss in work["epoch_loss"].items()
                )
                result = selections(paths["validation"], model, dev, reference)
                for name, records in result.items():
                    rows[name].extend(dict(**tag, **item) for item in records)
                compared = models[family, task, seed] = {}
                for backend in analysis.BACKENDS:
                    info = compared[backend] = scale.stations(dev, long, backend)
                    stock, mae = endpoints(long, info, backend, refs)
                    rows["endpoints"].extend(dict(**tag, backend=backend, **item) for item in stock)
                    row = dict(
                        **tag,
                        backend=backend,
                        **outline(info, work),
                        **mae,
                        **original.attribution(result["choices"], model, backend, result["counts"]),
                        pre_cpu_s=pre["cpu_s"],
                        joint_cpu_s=joint["cpu_s"],
                        pre_cpu=pre["cpu"],
                        joint_cpu=joint["cpu"],
                        pre_report=proof[str(paths["pre"])],
                        joint_report=proof[str(paths["fit"])],
                    )
                    verify(row["changed_n"] == 2 * row["development_n"], "selection denominator")
                    if prior is not None:
                        before = baseline[family, trial, backend]
                        verify(
                            prior["models"][key][backend] == info
                            and all(row[k] == before[k] for k in row.keys() & before.keys()),
                            "original diagnostics changed",
                        )
                    rows["overview"].append(row)
                print("verified", model, flush=True)
    rows.update(seed_compare.tables(models))
    return rows, proof, controls


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    protocol = seed_assess.protocol_digest()
    data, proof, controls = assemble(args.root, ident, args.scope)
    verify(
        source == scripts(SOURCES)
        and protocol == seed_assess.protocol_digest()
        and all(sha(Path(path) / "run.json") == digest for path, digest in proof.items()),
        "changed repeat evidence",
    )
    digests = scale.export(args.output, data)
    record = dict(
        **identity(args),
        runtime=ident,
        source=source,
        protocol=protocol,
        scope=args.scope,
        proof=proof,
        controls=controls,
        counts={k: len(v) for k, v in data.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **digests))
    print(record["counts"], record["cpu_s"], record["wall_s"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--scope", choices=("expanded", "all"), required=True)
    run(cli.parse_args())
