"""Reconcile independently verified forecasts, response arms, schedules and CPU receipts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

from . import independent_response as directions
from . import (
    scale_base_fit,
    scale_base_weak,
    shared_assess,
    weak_directions,
    weak_directions_compare,
    window_fit,
    window_long,
    window_review,
    window_weak,
)
from . import training_replay as replay
from . import window_analysis as analysis
from .compact_audit import sha
from .compact_run import OBS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(window_review.SOURCES + scale_base_weak.SOURCES + ("window_analysis", "scale_summary")))
CORE = ("core29_short", "core29_extended")
ALL = CORE + (
    "10A_short",
    "10B_short",
    "different_blocks_short",
    "dense_A_short",
    "dense_B_short",
    "expanded_short",
    "matched_short",
    "expanded_extended",
)
PAIRS = {
    "length29": (*CORE, True),
    "length58": ("expanded_short", "expanded_extended", True),
    "density": ("core29_short", "expanded_short", False),
    "equal_updates": ("core29_short", "matched_short", False),
    "more_updates": ("matched_short", "expanded_short", False),
    "long_density": ("core29_extended", "expanded_extended", False),
    "ten_sites": ("10A_short", "10B_short", False),
    "ten_A_to_29": ("10A_short", "core29_short", False),
    "ten_B_to_29": ("10B_short", "core29_short", False),
    "blocks_A": ("dense_A_short", "different_blocks_short", False),
    "blocks_B": ("dense_B_short", "different_blocks_short", False),
}


def costs(r, folder):
    return dict(
        report=sha(folder / "run.json"),
        git=r["git"],
        cpu=r["cpu"],
        **{k: r[k] for k in ("cpu_s", "wall_s", "peak_mib")},
    )


def check_prefix(full, matched):
    """The first singleton is at step 73. All preceding pretraining updates are identical."""
    verify(
        full["mode"] == matched["mode"] == "pre"
        and full["roster"] == matched["roster"]
        and full["task"] == "expanded"
        and matched["task"] == "matched",
        "pretraining scopes",
    )
    before, after = full["history"], matched["history"]

    def flatten(rows):
        return [e["key"] for row in rows for e in row["examples"]]

    verify(
        len(before) == 2900
        and len(after) == 1460
        and flatten(before[:1450]) == flatten(after)
        and len(before[72]["examples"]) == 2
        and len(after[72]["examples"]) == 1,
        "matched sample stream",
    )
    for k in ("0", "1", "5", "10"):
        verify(full["checkpoints"][k] == matched["checkpoints"][k], "pretraining starting states")
    checks = [replay.compare_row(a, b, "conditional") for a, b in zip(before[:72], after[:72], strict=True)]
    verify(all(c["pass_all"] for c in checks), "unequal common prefix")
    return dict(
        updates=72,
        scalars=sum(c["count"] for c in checks),
        max_abs=max(c["max_abs"] for c in checks),
        initial=full["checkpoints"]["0"]["sha"],
    )


def trial(root, name, pre, resources):
    """Use sealed raw-array reviews. Refuse any changed training or scoring record."""
    task, mode = name.rsplit("_", 1)
    base, suffix = window_review.locations(root, task, mode)
    folder = base / "fit" / suffix
    meta, digest = weak_directions.complete_report(folder)
    check_folder = base / "review" / suffix
    audit, _ = weak_directions.complete_report(check_folder)
    verify(
        audit["source"] == scripts(window_review.SOURCES)
        and audit["fit"] == digest
        and audit["task"] == task
        and audit["mode"] == mode
        and meta["mode"] == mode
        and meta.get("task", "core29") == task
        and meta["source"] == scripts(tuple(meta["source"]))
        and meta["completed"] == len(meta["history"]),
        "unreviewed fit",
    )
    for s, ck in meta["checkpoints"].items():
        for k, h in (("file", "sha"), ("optimizer", "optimizer_sha")):
            verify(sha(folder / ck[k]) == ck[h], "training checkpoint changed")
    if task != "core29":
        parent = base / "fit" / task / "pre"
        verify(parent.resolve() == Path(meta["pretrained"]).resolve(), "pretraining location")
        info, pdigest = weak_directions.complete_report(parent)
        verify(
            pdigest == meta["starting"]["report"]
            and info["task"] == task
            and info["mode"] == "pre"
            and info["roster"] == meta["roster"]
            and info["source"] == scripts(scale_base_fit.SOURCES)
            and info["checkpoints"][str(info["completed"])]["sha"] == meta["checkpoints"]["0"]["sha"],
            "pretraining identity",
        )
        if task not in pre:
            pre[task] = info
            resources[task + "_pre"] = dict(**costs(info, parent), work=analysis.costs(info))
    resources[name + "_fit"] = dict(**costs(meta, folder), work=analysis.costs(meta))
    resources[name + "_review"] = costs(audit, check_folder)
    records = {}
    for kind, evidence in audit["evaluations"].items():
        path = base / kind / suffix
        r, actual = window_review.confirm_eval(path, kind, meta, folder)
        verify(actual == evidence["report"], "changed forecast report")
        records[kind] = r
        resources[name + "_" + kind] = costs(r, path)
    verify(
        set(records) == ({"validation", "long"} if task in ("core29", "expanded", "matched") else {"validation"}),
        "evaluation coverage",
    )
    return meta, records


def stations(record, long, backend):
    values = {}
    for site, row in record["sites"].items():
        r = row[backend]
        if r["status"] == "ok":
            score = r["score"]
            values[site] = {**{k: score[k] for k in ("A", "D", "selection")}, "B": r["B"]}
    info = {k: analysis.stats({s: t[k] for s, t in values.items()}) for k in analysis.MEASURES}
    info.update(
        planned=len(record["sites"]),
        completed=list(values),
        by_site=values,
        statuses=record["summary"][backend]["status"],
        closure=record["summary"][backend]["execution"]["closure_max"],
        directions=record["summary"][backend].get("all", {}).get("directions", {}),
    )
    if long:
        rows = {s: long["sites"][s]["backends"][backend] for s in window_long.MAIN}
        taken = {s: r["periods"]["future24"]["T"] for s, r in rows.items() if r["status"] == "ok"}
        info.update(
            T=analysis.stats(taken),
            future=taken,
            long_status={s: r["status"] for s, r in rows.items()},
            other=long["summary"]["additional"][backend],
        )
    return info


def match_windows(short, extended):
    verify(
        short["mode"] == "short"
        and extended["mode"] == "extended"
        and all(short[k] == extended[k] for k in ("roster", "starting", "network", "arms", "rate", "completed"))
        and short["checkpoints"]["0"] == extended["checkpoints"]["0"]
        and short["contract"]["schedule"] == extended["contract"]["schedule"],
        "unmatched common start",
    )
    extra = {k for k, v in extended["contract"]["years"].items() if v == 24}
    verify(set(short["contract"]["years"].values()) == {6} and extra == set(window_long.MAIN), "window membership")
    if "task" not in short:
        verify(
            extended["short_control"]["prefix"] == window_fit.sha(json.dumps(short["history"][:10]).encode())
            and extended["short_control"]["checkpoint"] == short["checkpoints"]["10"],
            "trial launch order",
        )
    stats = Counter()
    for a, b in zip(short["history"], extended["history"], strict=True):
        verify(a["step"] == b["step"] and a["epoch"] == b["epoch"], "unpaired updates")
        for x, y in zip(a["examples"], b["examples"], strict=True):
            verify(
                x["key"] == y["key"] and x["years"] == 6 and y["years"] == (24 if y["key"][0] in extra else 6),
                "unpaired samples",
            )
            stats[y["years"]] += 1
    participants = sum(r["status"] == "admitted" for r in short["roster"]["rows"])
    verify(
        stats[24] == 400 and stats[6] == participants * 50 - 400,
        "wrong exposure",
    )
    return dict(short=stats[6], extended=stats[24], extra_years=18 * stats[24], steps=short["completed"])


def weak_reports(root, models, resources):
    core, _ = window_review.locations(root, "core29", "short")
    folder = core / "weak" / "compare"
    checked, _ = weak_directions.complete_report(folder)
    verify(
        checked["source"] == scripts(window_weak.SOURCES + ("weak_directions_compare",))
        and checked["short_control_passed"]
        and checked["plan"] == window_fit.PROTOCOL,
        "weak control",
    )
    resources["weak_control_comparison"] = costs(checked, folder)
    reports = {}
    reference = None
    for name in models:
        task, mode = name.rsplit("_", 1)
        if task not in ("core29", "expanded", "matched"):
            continue
        base, suffix = window_review.locations(root, task, mode)
        path = base / "weak" / suffix
        if name in CORE:
            r, digest = weak_directions.complete_report(path)
            verify(checked["inputs"][mode] == digest, "changed core weak report")
            labels = weak_directions_compare.readback(path, r)
        else:
            r, digest, labels = scale_base_weak.readback(root, path)
        if reference is None:
            reference = labels
        verify(
            reference == labels
            and len(labels) == 7
            and r["candidate"]["fit"] == shared_assess.provenance(base / "fit" / suffix, None, models[name]["roster"])
            and r["summary"]["comparison"]["overlap_failed"] == 0,
            "weak response identity",
        )
        reports[name] = r
        resources[name + "_weak"] = costs(r, path)
    return reports


def perturbations(a, b, backend):
    """Fixed training-only finite responses. Keep the direction and time window separate."""
    result = {}
    for window in directions.WINDOWS:
        result[window] = {}
        for axis in directions.PAIRS:
            before, after = [weak_directions_compare.direction_rows(r, backend, window, axis) for r in (a, b)]
            common = sorted(before.keys() & after.keys())
            change = window_weak.changes(*[{k: v[k] for k in common} for v in (before, after)])
            centers = analysis.paired(
                *[{s: r["center"]["weighted_l2_error"] for s, r in group.items()} for group in (before, after)]
            )
            per_channel = analysis.channels(
                *[
                    {s: {k: r["channels"][k]["normalized_rmse"] for k in OBS} for s, r in group.items()}
                    for group in (before, after)
                ]
            )
            result[window][axis] = dict(
                center=centers,
                channels=per_channel,
                wrong=change["informative_wrong"],
                new_wrong=change["informative_sign_losses"],
            )
    return dict(
        windows=result, lost_arms=weak_directions_compare.arm_losses({"pair_zero": a, "pair_delta": b}, backend)
    )


def budget(pre, models):
    """Check pretraining and joint exposure separately across the equal-budget contrast."""
    controls = {}
    for stage, left, right in (
        ("pre", pre["core29"], pre["matched"]),
        ("short", models["core29_short"], models["matched_short"]),
    ):
        counts = []
        for r in (left, right):
            sizes = [len(s["examples"]) for s in r["history"]]
            counts.append(dict(steps=len(sizes), examples=sum(sizes), single=sizes.count(1)))
        verify(counts[0] == counts[1], "unmatched training budget")
        controls[stage] = counts[0]
    return controls


def build(root, scope):
    models, validation, long, pre, resources = {}, {}, {}, {}, {}
    names = CORE if scope == "core" else ALL
    for name in names:
        meta, scores = trial(root, name, pre, resources)
        models[name] = meta
        validation[name] = scores["validation"]
        if "long" in scores:
            long[name] = scores["long"]
        print("verified", name, flush=True)
    core = models["core29_short"]
    controls = dict(
        length29=match_windows(*(models[k] for k in CORE)),
        history_max=max(r["replay"]["max_abs"] for r in core["history"]),
        history_values=sum(r["replay"]["count"] for r in core["history"]),
        checkpoint_count=len(core["checkpoints"]),
        identical_files=sum(c["replay"]["identical_files"] for c in core["checkpoints"].values()),
    )
    if scope == "all":
        old, digest = weak_directions.complete_report(root / window_fit.BASE / replay.ARCHIVES["conditional"][0])
        verify(digest == core["starting"]["report"], "historical pretraining")
        pre["core29"] = old
        controls.update(
            length58=match_windows(models["expanded_short"], models["expanded_extended"]),
            matched_prefix=check_prefix(pre["expanded"], pre["matched"]),
            equal_budget=budget(pre, models),
        )
    weak = weak_reports(root, models, resources)
    summaries = {name: {b: stations(validation[name], long.get(name), b) for b in analysis.BACKENDS} for name in names}
    contrasts = {}
    for key, (first, second, window) in PAIRS.items():
        if not {first, second} <= set(names):
            continue
        pair = analysis.compare(validation, long, first, second, window_long.MAIN, window_long.EXTRA, window=window)
        if first in weak and second in weak:
            for b in analysis.BACKENDS:
                pair[b]["weak"] = perturbations(weak[first], weak[second], b)
        contrasts[key] = pair
    training = {
        name: dict(
            steps=r["completed"],
            years=r["contract"]["total_years"],
            sites=len(r["contract"]["years"]),
            pretraining=r["starting"],
            weights=r["checkpoints"][str(r["completed"])]["sha"],
        )
        for name, r in models.items()
    }
    return dict(
        scope=scope,
        controls=controls,
        training=training,
        models=summaries,
        comparisons=contrasts,
        weak_coverage={name: r["summary"]["comparison"] for name, r in weak.items()},
        resources=resources,
    )


def tables(result):
    scores, sites, changes, weak, annual = [], [], [], [], []
    for name, item in result["models"].items():
        for backend, info in item.items():
            row = dict(
                model=name,
                backend=backend,
                sites=result["training"][name]["sites"],
                completed=info["A"]["n"],
                planned=info["planned"],
                future_n=info.get("T", {}).get("n"),
                **{k: info.get(k, {}).get("mean") for k in (*analysis.MEASURES, "T")},
            )
            scores.append(row)
            for k, stats in info["by_site"].items():
                sites.append(dict(model=name, backend=backend, domain="development", site=k, **stats, T=None))
            for k, t in info.get("future", {}).items():
                sites.append(
                    dict(model=name, backend=backend, domain="future", site=k, **dict.fromkeys(analysis.MEASURES), T=t)
                )
    for name, r in result["comparisons"].items():
        for backend in analysis.BACKENDS:
            item = r[backend]
            row = dict(contrast=name, backend=backend, reference=r["reference"], candidate=r["candidate"])
            metrics = dict(item["dev"]["metrics"])
            if item["long"]:
                metrics.update(T=item["long"]["periods"]["future24"])
                for year, v in item["long"]["annual"].items():
                    annual.append(
                        dict(**row, year=year, n=v["n"], before=v["before"]["mean"], after=v["after"]["mean"])
                    )
            for k, v in metrics.items():
                changes.append(
                    dict(
                        **row,
                        metric=k,
                        n=v["n"],
                        before=v["before"]["mean"],
                        after=v["after"]["mean"],
                        delta=v["delta"]["mean"],
                        relative_pct=v["relative_pct"],
                        better=v["improved"],
                        worse=v["worse"],
                        tied=v["tied"],
                        unstable=v["unstable"],
                    )
                )
            for window, axes in item.get("weak", {}).get("windows", {}).items():
                for k, v in axes.items():
                    c = v["center"]
                    weak.append(
                        dict(
                            **row,
                            window=window,
                            parameter=k,
                            n=c["n"],
                            before=c["before"]["mean"],
                            after=c["after"]["mean"],
                            relative_pct=c["relative_pct"],
                            better=c["improved"],
                            worse=c["worse"],
                            sign_losses=len(v["new_wrong"]),
                        )
                    )
    resources = [
        dict(stage=k, **{key: v[key] for key in ("cpu_s", "wall_s", "peak_mib", "cpu", "git", "report")})
        for k, v in result["resources"].items()
    ]
    return dict(scores=scores, sites=sites, paired=changes, annual=annual, weak=weak, resources=resources)


def export(folder, records):
    folder.mkdir(exist_ok=False, parents=True)
    digests = {}
    for k, rows in records.items():
        file = folder / f"{k}.tsv"
        with file.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        digests[k] = sha(file)
    return digests


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    results = build(args.root, args.scope)
    records = tables(results)
    digests = export(args.output, records)
    verify(source == scripts(SOURCES), "changed during summary")
    out = dict(
        **identity(args),
        runtime=ident,
        source=source,
        **results,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", out)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **digests))
    print(out["controls"], out["cpu_s"], out["wall_s"])
    for row in records["scores"]:
        if row["backend"] == "strict":
            print(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--scope", choices=("core", "all"), required=True)
    run(cli.parse_args())
