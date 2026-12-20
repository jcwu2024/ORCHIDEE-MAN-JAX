"""Read raw autonomous forecasts back against their original train or development references."""

import argparse
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import daily_run, rooted_assess, shared_assess, shared_data, signed_audit, weak_directions
from . import scale_base_assess as cross
from . import scale_base_fit as scale
from . import window_assess as dev
from . import window_fit as fit
from . import window_long as long
from .compact_audit import read_json, sha
from .compact_run import OBS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close

SOURCES = tuple(dict.fromkeys(cross.SOURCES + scale.SOURCES + ("window_review",)))


def prediction(folder, arm, row, case, backend):
    """Recompute daily and end-state closure independently of saved summary fields."""
    if row["status"] != "ok":
        verify(
            row["status"] == "failed" and row["reason"] and "daily" not in row and "final" not in row,
            "unmarked failure",
        )
        return None, None, row
    daily = package.read_npz(folder / f"{arm}.npz", row["daily"])
    final = package.read_npz(folder / f"{arm}-end.npz", row["final"])
    end = SimpleNamespace(clock=final["column.clock"], plant=SimpleNamespace(carbon=final["column.plant.carbon"]))
    np.testing.assert_array_equal(daily["clock"], case.days.end_clock)
    verify(all(np.isfinite(v).all() for v in final.values()), "invalid terminal state")
    audit = daily_run.audit(daily, case.state, end)
    verify(close(audit, {k: row[k] for k in audit}), "daily audit readback")
    negative = signed_audit.negative_days(daily["obs"][:, 0], daily["clock"])
    verify(close(negative, row["negative"]) and (backend == "signed" or not negative), "daily GPP signs")
    return daily, final, row


def check_validation(root, folder, r, ident, historical):
    panel = root / long.PANEL
    roster = shared_data.roster(panel, "validation")
    verify(
        roster == r["roster"]
        and list(r["sites"]) == [v["site"] for v in roster["rows"]]
        and r["arms"] == list(dev.ARMS)
        and r["historical"] == {k: v[1] for k, v in historical.items()},
        "development-only arm and roster identity",
    )
    successful = 0
    for row in roster["rows"]:
        site = row["site"]
        entry = r["sites"][site]
        if row["status"] != "admitted":
            expected = dict(status="physical_" + row["status"], reason=row["reason"])
            verify(all(entry[b] == expected for b in dev.BACKENDS), "missing physical failure")
            continue
        verify(entry["status"] == "physically_admitted", "unresolved validation verification failure")
        case = shared_data.load_case(panel, ident, r["physics"], row)
        verify(case.origin == entry["origin"], "initial conditions")
        physical, ref = dev.reference(panel, row, case, r["physics"])
        verify(close(ref, entry["reference"]), "validation teacher receipts")
        predictions = {b: {} for b in dev.BACKENDS}
        for arm in dev.ARMS:
            pair = {}
            for backend in dev.BACKENDS:
                item = entry[backend]["arms"][arm]
                np.testing.assert_array_equal(item["parameters"], ref[arm]["parameters"])
                out = pair[backend] = prediction(folder / site / backend, arm, item, case, backend)
                if out[0] is not None:
                    successful += 1
                    predictions[backend][arm] = out[0]["obs"]
                if backend in historical:
                    prior, _, old = historical[backend]
                    repeat = weak_directions.repeat_check(prior, site, arm, old[site]["arms"][arm], out)
                    verify(close(repeat, item["historical"]) and repeat["passed"], "historical development replay")
            observed = dev.compare(**pair)
            verify(
                close(observed, entry["comparison"][arm]) and (observed["status"] != "overlap" or observed["passed"]),
                "entry-point disagreement",
            )
        for backend in dev.BACKENDS:
            saved = entry[backend]
            arms = {k: {a: v for a, v in d.items() if a != "diagnostics"} for k, d in saved["arms"].items()}
            computed = dev.score_entry(physical, predictions[backend], arms)
            verify(close(computed, saved), "development metrics readback")
    verify(close(dev.summarize(r["sites"]), r["summary"]), "development summary")
    return successful


def check_long(root, folder, r, ident):
    original = shared_data.roster(root / long.PANEL, "train")
    old, new, manifests = long.frozen_references(root, original)
    verify(r["physical"] == manifests and tuple(r["sites"]) == long.SITES, "ten frozen long sites")
    successful = 0
    for site in long.SITES:
        item = r["sites"][site]
        if site == long.OLD_FAILURE:
            verify(item["status"] == "physical_failed" and item["physical"] == old[site], "old physical failure")
            continue
        verify(item["status"] in ("ok", "model_failed"), "unresolved long verification failure")
        if site in old:
            case, ref, proof = long.old_input(root, site, old[site], ident)
        else:
            case, ref, proof = long.new_input(root, *new[site], manifests["extension_selection"], ident)
        long.verify_case(case, ref)
        verify(close(item["physical"], proof), "48-year source")
        np.testing.assert_array_equal(item["parameters"], case.params)
        subset = package.read_npz(folder / site / "reference.npz", item["reference"])
        for k in ("clock", "obs", "carbon.valid"):
            np.testing.assert_array_equal(subset[k], ref[k])
        outcomes = {}
        for backend in dev.BACKENDS:
            path = folder / site / backend
            saved = item["backends"][backend]
            attempt = read_json(path / "attempt.json", saved["attempt_receipt"])
            verify(
                close(attempt, {k: v for k, v in saved.items() if k not in ("periods", "attempt_receipt")}),
                "attempt evidence",
            )
            out = outcomes[backend] = prediction(path, "base", saved, case, backend)
            if out[0] is None:
                verify("periods" not in saved, "scored failed long forecast")
                continue
            successful += 1
            verify(close(long.periods(ref["obs"], out[0]["obs"]), saved["periods"]), "long-period metrics readback")
        parity = weak_directions.overlap(**outcomes)
        verify(
            close(parity, item["comparison"]) and (parity["status"] != "overlap" or parity["passed"]),
            "long entry-point disagreement",
        )
        verify((item["status"] == "ok") == all(x[0] is not None for x in outcomes.values()), "long pair status")
    verify(close(long.summarize(r["sites"]), r["summary"]), "long-term summary")
    return successful


def confirm_eval(folder, kind, train, fit_folder):
    r, digest = weak_directions.complete_report(folder)
    expanded = "task" in train
    sources = cross.SOURCES if expanded else dev.SOURCES if kind == "validation" else long.SOURCES
    protocol = scale.PLAN_SHA if expanded else fit.PROTOCOL
    ck = shared_assess.provenance(fit_folder, train["completed"], train["roster"])
    seal = dict(run=digest, group="validation" if kind == "validation" else "train")
    if kind == "long":
        seal.update(mode=train["mode"])
    verify(
        read_json(folder / "complete.json") == seal
        and r["source"] == scripts(sources)
        and r["mode"] == train["mode"]
        and r.get("task") == train.get("task")
        and r.get("plan" if kind == "validation" else "protocol") == protocol
        and r["fit"] == ck
        and Path(r["fit_path"]).resolve() == fit_folder.resolve()
        and r["physics"] == train["physics"]
        and r["obs"] == list(OBS)
        and r["backend"] == "cpu"
        and r["precision"] == "float64",
        "evaluation identity",
    )
    if kind == "long" or expanded:
        verify(
            r["training_windows"] == train["contract"]["years"]
            and r.get("training_roster", r["roster"]) == train["roster"],
            "actual participant roster",
        )
    if kind == "validation":
        active = {s["site"] for s in train["roster"]["rows"] if s["status"] == "admitted"}
        verify(not active.intersection(s["site"] for s in r["roster"]["rows"]), "train/validation overlap")
    for key, name, src in (
        ("candidate", "rooted", rooted_assess.Rooted.sources),
        ("signed_candidate", "signed_rooted", signed_audit.SOURCES),
    ):
        verify(r[key] == shared_assess.fingerprint(name, ck, r["physics"], scripts(src)), "forecast fingerprint")
    return r, digest


def locations(root, task, mode):
    if task == "core29":
        return Path(root) / fit.BASE / "window29_3ab85a80", Path(mode)
    return Path(root) / fit.BASE / "scale_base_a58df547", Path(task) / mode


def review(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    base, suffix = locations(args.root, args.task, args.mode)
    folder = base / "fit" / suffix
    original = args.task == "core29"
    meta = (fit if original else scale).verify_fit(args.root, folder)
    verify(meta["mode"] == args.mode and meta.get("task", "core29") == args.task, "requested fit")
    report = dict(
        **identity(args),
        runtime=ident,
        source=scripts(SOURCES),
        task=args.task,
        mode=args.mode,
        fit=sha(folder / "run.json"),
        evaluations={},
    )
    for kind in ("validation", "long") if args.task in ("core29", "expanded", "matched") else ("validation",):
        path = base / kind / suffix
        r, digest = confirm_eval(path, kind, meta, folder)
        if kind == "validation":
            history = (
                dev.historical_reports(args.root / fit.BASE, r["roster"], meta["physics"], args.mode)
                if original
                else {}
            )
            count = check_validation(args.root, path, r, ident, history)
        else:
            count = check_long(args.root, path, r, ident)
        verify(sha(path / "run.json") == digest, "changed during verification")
        report["evaluations"][kind] = dict(report=digest, trajectories=count)
        print(args.task, args.mode, kind, count, flush=True)
    verify(report["source"] == scripts(SOURCES) and report["fit"] == sha(folder / "run.json"), "inputs changed")
    report.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output / "run.json", report)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(report["cpu_s"], report["wall_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--task", choices=("core29", *scale.TASKS), required=True)
    cli.add_argument("--mode", choices=("short", "extended"), required=True)
    review(cli.parse_args())
