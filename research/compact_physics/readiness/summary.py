"""Combine readback receipts into a portable site table. No eligibility is changed here."""

import csv
import statistics

from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment, scope
from . import decision, inventory, panel, readcheck, registry, view, windows

MAIN = "outputs/reviews/main-physics-20261228/teacher-release-readiness/full-archive/full-metadata.csv"
REVIEW = "0c19d31296ce03938e220ae8ab8a61d365ab720141a7e5ba591949a15258b02e"


def crosswalk(root, rows):
    # This independent check only annotates existing full-model comparisons.
    raw = (root / MAIN).read_bytes()
    verify(sha(raw) == REVIEW, "main review changed")
    relevant = registry.unique([r for r in csv.DictReader(raw.decode("utf-8-sig").splitlines()) if r["site"] in rows])
    verify(len(relevant) == 36, "reference metadata")
    for s, m in relevant.items():
        verify(
            m["group"] in ("fitted", "train_unused")
            and m["run_sha"] == rows[s]["full_report"]
            and int(m["soil"]) == int(rows[s]["usda"]),
            "different full-model archive",
        )
    return relevant


def stats(data):
    return dict(minimum=min(data), maximum=max(data), mean=statistics.fmean(data), median=statistics.median(data))


def confirm(site, x, obs):
    verify(
        obs["source"] == x["diagnostic"]
        and obs["all_50"]["joint"] == x["example_batch"]
        and obs["first_two"]["check"]
        == dict(conditional=dict(values=1389261, fields=16), joint=dict(values=1742634, fields=158))
        and all(set(obs[k]) == {"conditional", "joint"} for k in ("first_35", "all_50"))
        and x["strict"] == "passed"
        and x["process_view"] == "1",
        "incomplete reading " + site,
    )


def run(args, r):
    db, _ = registry.check_source(args, r)
    base = args.output.parent
    a, b = [
        panel.link(base, z, "readcheck-" + name + "-")
        for z, name in zip((args.pair, args.window), readcheck.CONTEXTS, strict=True)
    ]
    verify(
        a["decision"] == b["decision"]
        and all(m["codec"] == windows.PACK and m["interface"] == windows.FORGE for m in (a, b))
        and not a["sites"].keys() & b["sites"].keys()
        and set(a["daily"]) == set(readcheck.FALLBACKS),
        "mixed training views",
    )
    receipt, rows = view.routes(args.root, a["decision"])
    reviewed = crosswalk(args.root, rows)
    verified = {**a["sites"], **b["sites"]}
    accepted = {s for s, x in rows.items() if x["action"] == "compact_labels"}
    verify(
        verified.keys() == accepted
        and a["refused"] == 2 * (len(rows) - len(accepted))
        and set(a["sites"]) == accepted.intersection(scope.D5),
        "readback coverage",
    )
    panel_receipt = panel.link(base, receipt["panel"], "panel-")
    candidates = registry.unique(
        registry.table((base / receipt["panel"][0] / "panel.tsv").read_bytes(), panel_receipt["panel"]["sha"])
    )
    output = []
    for s, x in rows.items():
        method = reviewed.get(s, {})
        mode = ""
        if s in verified:
            mode = "D5" if s in a["sites"] else "D6"
            confirm(s, x, verified[s])
            if s in receipt["views"]:
                verify(verified[s]["first_two"] == receipt["views"][s]["prefix"], "different short prefix")
        if s in a["daily"]:
            verify(
                a["daily"][s]["reference"] == x["full_report"] and x["action"] == "full_daily",
                "incorrect reference access",
            )
        # Keep the smaller human-facing table separate from routing.tsv's full provenance.
        names = "site usda default_soil d2_soil last_update action compact strict process_view daily_ref full_view d9 prior_assessment prior_remote obstacle next_step old_year old_doy old_step exit_clock ice_on_exit first_snow layer annual_trace_step old_batch_equal registered assimilation"
        output.append(
            dict(
                {k: x[k] for k in names.split()},
                archive_context=mode,
                read_2_35_50=int(bool(mode)),
                native_2y_and_restart_1995_96=x["prefix_730"],
                reader_daily_probe=int(s in a["daily"]),
                external_yearly_200=method.get("yearly_pass", ""),
                external_series_4=method.get("series_pass", ""),
            )
        )
    verify(receipt["counts"] == decision.summaries(output), "reclassified")
    keys = (
        "label_wall",
        "label_cpu",
        "plain_wall",
        "label_build_wall",
        "plain_build_wall",
        "both_and_io_wall",
        "block_bytes",
        "restart_bytes",
        "payload_bytes",
        "files",
    )
    costs = {k: stats([float(candidates[s][k]) for s in sorted(accepted)]) for k in keys}
    costs["reader_50_with_proof"] = stats([v["timings"]["read_50_and_verify"]["wall_s"] for v in verified.values()])
    costs["reader_35"] = stats([v["timings"]["read_35"]["wall_s"] for v in verified.values()])
    costs["prefix_bytes"] = stats([v["first_two"]["bytes"] for v in verified.values()])
    for k in ("base", "forcing", "initial", "all"):
        costs[k + "_cache_bytes"] = stats(
            [
                sum(n for name, n in v["packed"]["files"].items() if k == "all" or name.startswith(k))
                for v in receipt["views"].values()
            ]
        )
    r.update(
        decision=a["decision"],
        checks=[args.pair, args.window],
        main_review=dict(path=MAIN, sha=REVIEW),
        counts=receipt["counts"],
        costs=costs,
        sites=inventory.write(args.output / "sites.tsv", output),
    )
    db.finish()
    print(r["sites"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, comparisons=True)
