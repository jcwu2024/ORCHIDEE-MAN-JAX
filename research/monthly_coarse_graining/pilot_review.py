"""Reproduce the matched training budget, strict forecasts and long-horizon comparisons."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import psutil

from . import checked_fit as checked
from . import (
    long_analyze,
    long_panel,
    projection_fit,
    projection_review,
    rooted_assess,
    rooted_span,
    shared_assess,
    shared_data,
    shared_fit,
    shared_score,
    signed_fit,
)
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

START = "roots_joint"
EXPERIMENTS = {"observation": projection_fit.MODES, "signed": signed_fit.MODES, "checked": checked.MODES}
SOURCES = (
    "pilot_review",
    "projection_review",
    "spatial_evidence",
    "long_analyze",
    "long_shared",
    "long_panel",
    "shared_score",
    "shared_assess",
    "shared_fit",
    "rooted_assess",
)


def budget(report, roster, *, enforce):
    rows = [r["site"] for r in roster["rows"] if r["status"] == "admitted"]
    epochs = report["epochs"]
    expected = list(shared_fit.steps(SimpleNamespace(rows=rows), epochs, 17, 2))
    verify(
        len(rows) == 29
        and len(expected) == 73 * epochs
        and report["completed"] == len(report["history"]) == len(expected),
        "pilot update budget",
    )
    verify(report["contract"]["schedule"] == sha(json.dumps(expected).encode()), "schedule digest")
    stats = []
    failures = []
    for i, ((epoch, keys), row) in enumerate(zip(expected, report["history"], strict=True), 1):
        items = row["examples"]
        verify(
            i == row["step"] and epoch == row["epoch"] and [tuple(e["key"]) for e in items] == keys,
            "matched site/arm order",
        )
        stats.extend(e["stats"] for e in items)
        failures.extend(dict(step=i, key=e["key"], max_balance=e["stats"][7]) for e in items if e["stats"][7] >= 1e-8)
        np.testing.assert_allclose(row["loss"], np.mean([e["loss"] for e in items]), atol=1e-12, rtol=0)
    a = np.asarray(stats)
    verify(
        a.shape == (145 * epochs, len(report["summary"])) and np.isfinite(a).all() and np.min(a[:, 7]) >= 0,
        "trajectory accounting",
    )
    # Read failed historical records as evidence. Never certify them as passing.
    if enforce:
        verify(not failures, "live carbon gate failed in checked retraining")
    return dict(
        balance_passed=not failures,
        balance_failures=failures,
        guarded_reverse=enforce,
        updates=len(expected),
        examples=len(stats),
        order=report["contract"]["schedule"],
        max_balance=float(a[:, 7].max()),
        event_totals=dict(zip(report["summary"][8:], a[:, 8:].sum(0).tolist(), strict=True)),
    )


def checked_fit(name, folder, roster, origin, v):
    ck = shared_assess.provenance(folder, None, roster)
    r = json.loads((folder / "run.json").read_bytes())
    verify(
        r["physics"] == long_panel.PHYSICS and r["days"] == 2190 and r["network"] == origin["network"],
        "training identity",
    )
    out = dict(fit=ck, git=r["git"], cpu_s=r["cpu_s"], wall_s=r["wall_s"], peak_mib=r["peak_mib"])
    if name == START:
        verify(ck == origin, "initial release changed")
        out.update(budget(r, roster, enforce=False))
    else:
        signed = name in signed_fit.MODES
        guarded = name in checked.MODES
        if guarded:
            module, kind = checked, "rooted_checked_joint"
            origin = checked.start(Path(long_analyze.command_option(r["command"], "--fit")), roster, r["network"])
        else:
            module = signed_fit if signed else projection_fit
            kind = "rooted_signed_pilot" if signed else "rooted_observation_pilot"
        e = r["experiment"]
        verify(
            r["source"] == scripts(module.SOURCES)
            and r["kind"] == kind
            and e["mode"] == name
            and e["plan"] == sha(module.PLAN.read_bytes())
            and r["starting"] == origin
            and r["checkpoints"]["0"]["sha"] == origin["weights"]
            and r["parameters"] == 34512
            and r["arms"] == list(shared_fit.fit.FIT_ARMS)
            and r["epochs"] == (10 if guarded else 4)
            and r["rate"] == (0.00025 if guarded else 0.00005)
            and r["batch"] == 2
            and r["emphasis"] == 1
            and r["contract"]["seed"] == 17
            and "resume" not in r,
            "pilot registration",
        )
        for key in (
            "roster",
            "starting",
            "source",
            "experiment",
            "days",
            "physics",
            "batch",
            "rate",
            "network",
            "kind",
            "emphasis",
        ):
            verify(r["contract"][key] == r[key], "contract " + key)
        for row in r["checkpoints"].values():
            for path, digest in (("file", "sha"), ("optimizer", "optimizer_sha")):
                verify(long_panel.file_sha(folder / row[path]) == row[digest], "checkpoint change")
        if guarded:
            verify(e == dict(**checked.receipt(v, r)[0], mode=name), "checked preflight")
        elif signed:
            meta, _ = signed_fit.process.receipt(v / "process_control", r)
            verify(e == dict(**signed_fit.receipt(v / "signed_check", r, meta), mode=name), "signed pilot preflight")
        else:
            verify(
                e["weight"] == projection_fit.WEIGHT
                and set(e["axes"]) == {x["site"] for x in roster["rows"] if x["status"] == "admitted"},
                "pilot axes",
            )
        out.update(
            budget(r, roster, enforce=guarded),
            experiment_without_mode=sha(
                json.dumps({k: x for k, x in e.items() if k != "mode"}, sort_keys=True).encode()
            ),
            optimizer_start=r["checkpoints"]["0"]["optimizer_sha"],
        )
    key = shared_assess.fingerprint("rooted", ck, long_panel.PHYSICS, scripts(rooted_assess.Rooted.sources))
    return key, out


def common_scores(reports):
    """Compare complete matched sites even when model failures differ."""
    first = next(iter(reports.values()))
    sites = [s for s in first["sites"] if all(r["sites"][s]["status"] == "ok" for r in reports.values())]
    scores = {name: {s: r["sites"][s]["score"] for s in sites} for name, r in reports.items()}
    metrics = {name: shared_score.summarize(q) for name, q in scores.items()} if sites else {}
    return dict(sites=sites, by_model=metrics)


def long_scores(sites):
    result = {}
    for window in ("first24", "second24", "full"):
        rows = {
            s: x["windows"][window]["relative_percent"]
            for s, x in sites.items()
            if x["status"] == "ok" and x["windows"][window]["available"]
        }
        result[window] = {
            k: projection_review.statistics({s: abs(y[k]) for s, y in rows.items() if y[k] is not None})
            for k in long_analyze.OBS
        }
    return result


def run(args):
    start, tick = perf_counter(), process_time()
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    import jax_orchidee

    v, x = args.pilot, args.shared
    roster = shared_data.roster(args.panel, "train")
    origin = rooted_span.starting_receipt(x / "cohort" / START, roster, dict(seed=17, width=24, memory=48))
    sources = scripts(SOURCES)
    names = (START, *EXPERIMENTS[args.study])
    result = dict(
        study=args.study,
        source=sources,
        command=sys.argv,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=sys.executable,
        module=jax_orchidee.__file__,
        numpy=np.__version__,
        system=platform.platform(),
        cpu=proc.cpu_affinity(),
        training={},
        train={},
        validation={},
    )
    folders = {}
    for name in names:
        base = x if name == START else v
        key, result["training"][name] = checked_fit(name, base / "cohort" / name, roster, origin, v)
        for group in ("train", "validation"):
            record = projection_review.evaluate(args.panel, base / group / name, group, key)
            result[group][name] = record
            s = record["summary"]
            print(
                group,
                name,
                s["successful"],
                {k: round(r["mean"], 6) for k, r in s.get("all", {}).get("metrics", {}).items()},
                flush=True,
            )
        folders[name] = base / "long_assess" / name
    for k in ("experiment_without_mode", "optimizer_start", "order"):
        verify(len({result["training"][n][k] for n in names[1:]}) == 1, "unmatched " + k)
    result["common"] = {group: common_scores(result[group]) for group in ("train", "validation")}
    result["long"] = long_analyze.analyze(folders, x / "long_panel")
    for name, row in result["long"]["candidates"].items():
        verify(
            row["provenance"]["candidate"] == result["train"][name]["candidate"]
            and row["provenance"]["training_assessment"] == result["train"][name]["report_sha256"],
            "long linkage",
        )
        row["absolute_percent"] = long_scores(row["sites"])
        report = json.loads((folders[name] / "run.json").read_bytes())
        row["cost"] = {k: report[k] for k in ("cpu_s", "wall_s", "peak_mib")}
        print(name, "second24 GPP", row["absolute_percent"]["second24"]["GPP"], flush=True)
    verify(sources == scripts(SOURCES), "review sources changed")
    result.update(
        cpu_s=process_time() - tick, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output / "run.json", result)
    write(args.output / "complete.json", dict(study=args.study, run=sha((args.output / "run.json").read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("shared", "pilot", "panel", "output"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--study", required=True, choices=EXPERIMENTS)
    cli.add_argument("--cpu", type=int, default=16)
    run(cli.parse_args())
