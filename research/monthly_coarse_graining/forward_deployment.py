"""Score pre-existing verification decisions on the fixed 42-year forecast.

No choice can depend on prediction outcomes. Long physical replays are reused
unchanged and no unavailable candidate is silently replaced by a baseline.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import forward_metrics, forward_run, forward_stats, shared_transfer, transfer_check
from .compact_audit import check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

METHODS = forward_run.FITTED
WINDOW = forward_metrics.PRIMARY_WINDOW
PLAN = Path(__file__).with_name("TRANSFER_CHECK_PLAN.md")
PLAN_SHA = "32024514eebd9204ff15b353bbc681d6fd67b706eedf821016af7fcd8761277b"
SOURCES = ("forward_deployment", "shared_transfer", "transfer_check", "forward_stats")


def read_forecast(folder):
    proof = read_json(folder / "complete.json")
    path = folder / "report.json"
    report = read_json(path, proof["report"])
    check_file(folder / "primary.csv", proof["primary"])
    verify(
        report["primary_csv"] == proof["primary"]
        and report["source"] == scripts(forward_stats.SOURCES)
        and report["selection"] == forward_run.forward_inputs.SELECTION
        and report["inputs"] == forward_run.forward_inputs.INPUTS
        and report["protocol"] == forward_run.PLAN_SHA
        and report["physics"] == forward_run.forward_inputs.PHYSICS
        and report["labels"] == forward_run.LABEL_SHA,
        "forecast inventory",
    )
    verify(
        list(report["sites"]) == list(report["ledger"])
        and len(report["sites"]) == 16
        and report["summary"]["primary_window"] == WINDOW
        and report["summary"]["planned_sites"] == 16,
        "all planned sites",
    )
    return report, proof["report"]


def read_decisions(folder, forecast):
    proof = read_json(folder / "complete.json")
    review = read_json(folder / "report.json", proof["report"])
    verify(
        proof["round"] == review["round"] == "confirm"
        and review["planned_sites"] == 16
        and review["audit"] == forecast["audit"]
        and review["threshold"] == transfer_check.THRESHOLD
        and review["source"]["scripts"] == scripts(transfer_check.SOURCES),
        "original three-year decisions",
    )
    result = {}
    for k in METHODS:
        method = review["methods"][k]
        verify(method["run"] == forecast["inverse"][k], "same inverse")
        items = method["experiments"]
        table = {(v["site"], v["tag"]): v for v in items}
        verify(
            len(table) == len(items) == 160 and table.keys() == targets(forecast["ledger"]), "full confirmation targets"
        )
        result[k] = table
    return result, proof["report"]


def targets(sites):
    return {
        (site, f"{arm}-noise{noise}")
        for site in sites
        for arm in ("base", "mix1", "mix2", "mix3", "mix4")
        for noise in (0, 1)
    }


def select(method, decision):
    """Check the stored action before accessing any long-window scores."""
    verify(method in METHODS, "method")
    if decision is None:
        return None
    threshold = transfer_check.THRESHOLD
    b, c = decision["S_base"], decision["S_candidate"]
    verify(decision["threshold"] == threshold and np.isfinite([b, c]).all() and min(b, c) >= 0, "valid decision")
    accepted = shared_transfer.direction(threshold, b) == "degraded" and shared_transfer.direction(b, c) == "improved"
    verify(decision["accepted"] is accepted, "unaltered acceptance")
    return method if accepted else "base"


def one(method, record, item, site_scores):
    site, tag = record["site"], record["tag"]
    arm = record["arms"][method]
    verify(
        (site, tag) == (item["site"], item["tag"]) and item["noise"] == 1 and item["arm"] + "-noise1" == tag,
        "predeclared target",
    )
    selected = select(method, item["decision"])
    verify((selected is not None) == (item["status"] == "ok"), "no assumed decision for missing evidence")
    if arm["status"] != "unavailable":
        verify(
            selected is not None
            and item["archive"] == arm["short_sha"]
            and item["original_multipliers"] == arm["q"]
            and item["parameters_original"] == arm["parameters"],
            "unchanged return",
        )
    if selected is not None:
        expected = item["parameters_original"] if selected == method else item["parameters_base"]
        verify(expected == item["parameters_selected"], "stored decision and returned parameters")
        chosen = record["arms"][selected]
        if chosen["status"] != "unavailable":
            verify(chosen["parameters"] == expected, "exact chosen physical parameters")
    results = site_scores["windows"][WINDOW]["physical"]

    def value(name):
        if name is None or results[name] is None:
            return None
        score = results[name]["rms_in_sigma"]
        verify(score >= 0 and np.isfinite(score), "forecast error")
        return score

    before, proposal, final = value("base"), value(method), value(selected)
    common = all(v is not None for v in (before, proposal, final))
    return dict(
        site=site,
        tag=tag,
        inverse_status=item["status"],
        selected=selected,
        status={
            k: record["arms"][k].get("physical", {}).get("status", "unavailable") for k in ("base", "truth", method)
        },
        baseline=before,
        proposal=proposal,
        delivered=final,
        common=common,
        proposal_vs_base=None if not common else shared_transfer.direction(before, proposal),
        delivered_vs_base=None if not common else shared_transfer.direction(before, final),
        delivered_vs_proposal=None if not common else shared_transfer.direction(proposal, final),
    )


def summarize(rows):
    complete = [r for r in rows if r["common"]]
    return dict(
        planned=len(rows),
        decided=sum(r["selected"] is not None for r in rows),
        kept=sum(r["selected"] == "base" for r in rows),
        delivered_scores=sum(r["delivered"] is not None for r in rows),
        common=len(complete),
        common_sites=[r["site"] for r in complete],
        scores={
            k: shared_transfer.named_summary(complete, lambda r: r[k]) for k in ("baseline", "proposal", "delivered")
        },
        change={
            k: dict(Counter(r[k] for r in complete))
            for k in ("proposal_vs_base", "delivered_vs_base", "delivered_vs_proposal")
        },
        foregone_future_gain=[
            r["site"] for r in complete if r["selected"] == "base" and r["proposal_vs_base"] == "improved"
        ],
        blocked_future_loss=[
            r["site"] for r in complete if r["selected"] == "base" and r["proposal_vs_base"] == "degraded"
        ],
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    proc = psutil.Process()
    proc.cpu_affinity([args.cpu])
    check_file(PLAN, PLAN_SHA)
    source = scripts(SOURCES)
    forecast, long_digest = read_forecast(args.forecast)
    checks, short_digest = read_decisions(args.check, forecast)
    methods = {}
    for k in METHODS:
        rows = []
        for i, (site, record) in enumerate(forecast["ledger"].items()):
            tag = forward_run.design(i)[1]
            verify(record["tag"] == tag and record["slot"] == i + 1 and record["site"] == site, "forecast allocation")
            rows.append(one(k, record, checks[k][site, tag], forecast["sites"][site]))
        methods[k] = dict(rows=rows, summary=summarize(rows))
    paired = [
        (a, b) for a, b in zip(*(methods[k]["rows"] for k in METHODS), strict=True) if a["common"] and b["common"]
    ]
    result = dict(
        window=WINDOW,
        plan=PLAN_SHA,
        source=source,
        forecast=long_digest,
        check=short_digest,
        methods=methods,
        common_across_methods=[a["site"] for a, b in paired],
        metric_vs_main={
            key: shared_transfer.count_directions((a[key], b[key]) for a, b in paired)
            for key in ("proposal", "delivered")
        },
        command=sys.argv,
        python=sys.executable,
        numpy=np.__version__,
        cpu=args.cpu,
    )
    check_file(args.forecast / "report.json", long_digest)
    check_file(args.check / "report.json", short_digest)
    check_file(PLAN, PLAN_SHA)
    verify(scripts(SOURCES) == source, "analysis changed")
    args.output.mkdir(exist_ok=False, parents=True)
    result.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(args.output / "report.json", result)
    write(args.output / "complete.json", dict(report=sha(args.output / "report.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forecast", "check", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
