"""Join the separately sealed single-seed trials. Never fit, select or run a model here."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter, process_time

from . import (
    architecture_choices,
    architecture_summary,
    capacity_summary,
    response_choices,
    weak_directions,
    window_analysis,
    window_long,
    window_review,
)
from . import scale_summary as scale
from . import training_replay as replay
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(architecture_choices.SOURCES + ("network_comparison",)))
FAMILIES = ("m48", "m96", "attention", "timescale")
SIZE = {"m48": 34512, "m96": 75504, "attention": 34680, "timescale": 34512}
NAMES = capacity_summary.NAMES
LONG = ("core29", "expanded", "matched")
BACKENDS = window_analysis.BACKENDS


def sealed(folder, sources, ident, receipts, scope="all"):
    record, digest = weak_directions.complete_report(folder)
    verify(
        record["scope"] == scope and record["source"] == scripts(sources) and record["runtime"] == ident,
        "unexpected report scope, code or numerical environment",
    )
    files = replay.read(folder / "complete.json")
    for key, expected in files.items():
        if key != "run":
            verify(sha(folder / (key + ".tsv")) == expected, "mutated table")
    receipts[str(folder)] = digest
    return record, digest


def load_all(root, ident):
    base = window_review.locations(root, "expanded", "short")[0]
    wide = root / capacity_summary.fit.BASE
    home = root / architecture_summary.fit.BASE
    receipts = {}
    old, baseline = sealed(base / "summary", scale.SOURCES, ident, receipts)
    cap, _ = sealed(wide / "summary", capacity_summary.SOURCES, ident, receipts)
    choices, choice_hash = sealed(base / "choices", response_choices.SOURCES, ident, receipts)
    # The wide comparison has scope "wide" and also recomputes the previous 10 references.
    wide_choices, _ = sealed(wide / "choices", response_choices.SOURCES, ident, receipts, scope="wide")
    verify(
        wide_choices["evidence"]["wide"] == receipts[str(wide / "summary")],
        "wrong wider-model diagnostic",
    )
    verify(
        choices["evidence"]["baseline"] == baseline == wide_choices["evidence"]["baseline"]
        and choices["protocol"] == wide_choices["protocol"] == response_choices.PROTOCOL
        and choices["evidence"]["labels"] == wide_choices["evidence"]["labels"]
        and len(choices["evidence"]["labels"]) == 7
        and choices["counts"] == [r for r in wide_choices["counts"] if r["model"].startswith("m48_")],
        "changed base choices",
    )
    reports = dict(m48=old, m96=cap)
    diagnostics = dict(m48=(base / "choices", choices), m96=(wide / "choices", wide_choices))
    for variant in architecture_summary.assess.VARIANTS:
        report, current = sealed(home / variant / "summary", architecture_summary.SOURCES, ident, receipts)
        folder = home / variant / "choices"
        diag, _ = sealed(folder, architecture_choices.SOURCES, ident, receipts)
        proof = diag["evidence"]
        verify(
            report["variant"] == diag["variant"] == variant
            and diag["protocol"] == response_choices.PROTOCOL
            and proof["baseline_choices"] == choice_hash
            and proof["assessment"] == current
            and proof["baseline"] == baseline
            and proof["labels"] == choices["evidence"]["labels"],
            "unmatched finite-response diagnostic",
        )
        reports[variant] = report
        diagnostics[variant] = (folder, diag)
    for family, current in reports.items():
        if family != "m48":
            verify(
                current["baseline"] == baseline
                and all(current["models"]["m48_" + n] == old["models"][n] for n in NAMES),
                "changed M48 results",
            )
    return reports, diagnostics, receipts


def choice_rows(folder, report, family):
    seals = replay.read(folder / "complete.json")
    verify(sha(folder / "choices.tsv") == seals["choices"], "changed choices")
    with (folder / "choices.tsv").open(encoding="utf-8", newline="") as stream:
        entries = [r for r in csv.DictReader(stream, delimiter="\t") if r["model"].startswith(family + "_")]
    keys = {(r["model"], r["backend"], r["site"], r["target"]) for r in entries}
    expected = {family + "_" + n for n in (scale.ALL if family == "m48" else NAMES)}
    verify(
        len(keys) == len(entries)
        and {r["model"] for r in entries} <= expected
        and all(
            r["backend"] in BACKENDS
            and r["target"] in response_choices.ARMS
            and all(r[k] in (*response_choices.ARMS, "tie") for k in ("own", "shared"))
            for r in entries
        ),
        "duplicate or unexpected choice",
    )
    return entries


def attribution(rows, full, backend, counts):
    """Partition changed truths by whether removing the starting offset restores the correct decision."""
    data = [r for r in rows if r["model"] == full and r["backend"] == backend]
    anchor = [r for r in data if r["target"] == "base"]
    changed = [r for r in data if r["target"] != "base"]
    selected = {(r["truth"], r["method"]): r for r in counts if r["model"] == full and r["backend"] == backend}
    verify(
        len(selected) == 4
        and len(changed) == 2 * len(anchor)
        and all(
            {r["target"] for r in data if r["site"] == s} == set(response_choices.ARMS)
            for s in {v["site"] for v in data}
        ),
        "incomplete three-way diagnostic",
    )
    for (truth, method), r in selected.items():
        items = anchor if truth == "base" else changed
        verify(
            r["complete"] == len(anchor)
            and len(items) == r["n"]
            and r["admitted"] == 7
            and r["ties"] == sum(x[method] == "tie" for x in items)
            and r["correct"] == sum(x[method] == x["target"] for x in items),
            "three-way count mismatch",
        )
    original = selected["base", "own"]
    own = selected["changed", "own"]
    shared = selected["changed", "shared"]
    result = dict(
        correct_at_base=original["correct"],
        moved_at_base=original["wrong_move"],
        base_ties=original["ties"],
        changed_n=len(changed),
        chosen_true=own["correct"],
        chosen_ties=own["ties"],
        changed_stay=own["stay"],
        other_move=own["wrong_move"],
        future_better=own["future_better"],
        future_worse=own["future_worse"],
        future_same=own["future_same"],
        shared_true=shared["correct"],
        shared_ties=shared["ties"],
    )
    for name in ("both_correct", "only_own", "only_shared", "both_wrong", "either_tied"):
        result[name] = 0
    for r in changed:
        a, b = r["own"] == r["target"], r["shared"] == r["target"]
        cat = (
            "either_tied"
            if "tie" in (r["own"], r["shared"])
            else "both_correct"
            if a and b
            else "only_own"
            if a
            else "only_shared"
            if b
            else "both_wrong"
        )
        result[cat] += 1
    verify(
        original["correct"] + original["wrong_move"] + original["ties"] == len(anchor)
        and own["correct"] + own["wrong_move"] + own["stay"] + own["ties"] == len(changed),
        "missing configurations",
    )
    return result


def decision_rows(family, report):
    rows = []
    for label, pair in report["comparisons"].items():
        for backend in BACKENDS:
            entry = pair[backend]
            metrics = entry["dev"]["metrics"]
            future = entry["long"]["periods"]["future24"] if entry["long"] else None
            decision = window_analysis.decision(metrics, future if pair["requires_time"] else None)
            verify(decision == entry["decision"], "decision replay")
            signals = entry["dev"]["directions"]
            row = dict(
                family=family,
                contrast=label,
                backend=backend,
                reference=pair["reference"],
                candidate=pair["candidate"],
                time_required=pair["requires_time"],
                eligible=decision["eligible"],
                unstable=decision["unstable"],
                agreement=pair["backend_agreement"],
                signals=signals["eligible"],
                correct_before=signals["before"],
                correct_after=signals["after"],
                lost=sum(x["kind"] == "lost" for x in signals["errors"]),
                recovered=sum(x["kind"] == "recovered" for x in signals["errors"]),
            )
            for k, item in {**metrics, "T": future}.items():
                row.update(
                    {
                        k + "_" + v: item[v] if item else None
                        for v in ("n", "relative_pct", "improved", "worse", "unstable")
                    }
                )
                row[k + "_delta"] = item["delta"]["mean"] if item else None
            rows.append(row)
    return rows


def tables(reports, diagnostics):
    overview, checks, learning = [], [], []
    for family in FAMILIES:
        report = reports[family]
        folder, diag = diagnostics[family]
        choices = choice_rows(folder, diag, family)
        checks.extend(decision_rows(family, report))
        for name in scale.ALL if family == "m48" else NAMES:
            task, mode = name.rsplit("_", 1)
            full = family + "_" + name
            key = name if family == "m48" else full
            pre = (task if family == "m48" else family + "_" + task) + "_pre"
            initial = reports["m96"]["resources"]["m48_core29_pre"] if pre == "core29_pre" else report["resources"][pre]
            fit = report["resources"][key + "_fit"]
            work = fit["work"]
            model = report["models"][key]
            verify(
                diag["evidence"]["reports"][full] == report["resources"][key + "_validation"]["report"]
                and 0 <= work["max_live"] < 1e-8,
                "wrong validation or carbon closure",
            )
            for epoch, loss in work["epoch_loss"].items():
                learning.append(dict(family=family, trial=name, epoch=epoch, mean_update_loss=loss))
            for backend in BACKENDS:
                info = model[backend]
                parts = attribution(choices, full, backend, diag["counts"])
                verify(
                    info["planned"] == 8
                    and info["D"]["n"] * 2 == parts["changed_n"]
                    and ("T" in info) == (task in LONG),
                    "denominator or prediction horizon changed",
                )
                row = dict(
                    family=family,
                    trial=name,
                    backend=backend,
                    parameters=SIZE[family],
                    sites=report["training"][key]["sites"],
                    development_n=info["D"]["n"],
                    **{k: info[k]["mean"] for k in window_analysis.MEASURES},
                    D_worst=info["D"]["max"],
                    D_site=info["D"]["max_site"],
                    long_n=info.get("T", {}).get("n"),
                    T=info.get("T", {}).get("mean"),
                    T_worst=info.get("T", {}).get("max"),
                    T_site=info.get("T", {}).get("max_site"),
                    eligible_signs=sum(v["informative"] for v in info["directions"].values()),
                    right_signs=sum(v["correct"] for v in info["directions"].values()),
                    training_balance=work["max_live"],
                    forecast_balance=info["closure"]["live_gC"],
                    pre_cpu_s=initial["cpu_s"],
                    joint_cpu_s=fit["cpu_s"],
                    joint_wall_s=fit["wall_s"],
                    train_peak_mib=max(initial["peak_mib"], fit["peak_mib"]),
                    clipped=sum(b["clipped"] for b in work["by_batch"].values()),
                    updates=work["steps"],
                    **parts,
                )
                overview.append(row)
    verify(
        len(overview) == 62 and len({(r["family"], r["trial"], r["backend"]) for r in overview}) == 62,
        "incomplete comparison",
    )
    return dict(overview=overview, decisions=checks, learning=learning)


def endpoint_fields(item):
    """2010 stock errors in Mg dry matter per ha, complementary to the scaled multi-year T."""
    result = dict(T=None, zero_gpp_disagreements=None)
    for channel in ("AGB", "BGB"):
        for k in ("reference", "forecast", "error"):
            result[channel + "_" + k] = None
    if item.get("status") != "ok":
        return result
    p = item["periods"]["future24"]
    verify((p["first_year"], p["last_year"], p["days"]) == (1987, 2010, 8760), "fixed extrapolation window")
    result.update(T=p["T"], zero_gpp_disagreements=p["zero"]["mismatches"])
    for channel in ("AGB", "BGB"):
        real, estimate = p["physical"][channel], p["predicted"][channel]
        delta = estimate - real
        verify(math.isclose(delta, p["stock_end_error"][channel], rel_tol=0, abs_tol=1e-10), "incorrect stock error")
        result.update({channel + "_reference": real, channel + "_forecast": estimate, channel + "_error": delta})
    return result


def endpoints(root, reports, overview):
    """Read only existing per-site scoring summaries, retaining additional and failed slots."""
    out = []
    seen = {}
    for row in overview:
        family, name, backend = (row[k] for k in ("family", "trial", "backend"))
        task, mode = name.rsplit("_", 1)
        for channel in ("AGB", "BGB"):
            for stat in ("bias", "mae"):
                row[channel + "_" + stat] = None
        if task not in LONG:
            continue
        if family == "m48":
            base, suffix = window_review.locations(root, task, mode)
            key = name
        else:
            base = (
                root / capacity_summary.fit.BASE if family == "m96" else root / architecture_summary.fit.BASE / family
            )
            suffix = Path(task) / mode
            key = family + "_" + name
        record, digest = weak_directions.complete_report(base / "long" / suffix)
        report = reports[family]
        verify(
            digest == report["resources"][key + "_long"]["report"] and tuple(record["sites"]) == window_long.SITES,
            "unverified long score",
        )
        future = report["models"][key][backend]["future"]
        successful = {}
        for site, r in record["sites"].items():
            item = r.get("backends", {}).get(backend, {})
            fields = endpoint_fields(item)
            if fields["T"] is not None:
                if site in window_long.MAIN:
                    successful[site] = fields
                ref = tuple(fields[k + "_reference"] for k in ("AGB", "BGB"))
                verify(seen.setdefault(site, ref) == ref, "changed physical endpoint")
            out.append(
                dict(
                    family=family,
                    trial=name,
                    backend=backend,
                    site=site,
                    role=r["role"],
                    status=item.get("status", r["status"]),
                    **fields,
                )
            )
        verify({s: v["T"] for s, v in successful.items()} == future, "endpoints and long scores disagree")
        if len(successful) == 8:
            for channel in ("AGB", "BGB"):
                values = [r[channel + "_error"] for r in successful.values()]
                row[channel + "_bias"] = math.fsum(values) / 8
                row[channel + "_mae"] = math.fsum(map(abs, values)) / 8
    verify(len(out) == 400, "missing scored or failed long trajectories")
    return out


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    source = scripts(SOURCES)
    reports, diagnostics, proof = load_all(args.root, ident)
    data = tables(reports, diagnostics)
    data["endpoints"] = endpoints(args.root, reports, data["overview"])
    verify(
        source == scripts(SOURCES) and all(sha(Path(p) / "run.json") == v for p, v in proof.items()), "changed evidence"
    )
    digests = scale.export(args.output, data)
    record = dict(
        **identity(args),
        runtime=ident,
        source=source,
        proof=proof,
        counts={k: len(v) for k, v in data.items()},
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), **digests))
    print(record["counts"], record["cpu_s"], record["wall_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
