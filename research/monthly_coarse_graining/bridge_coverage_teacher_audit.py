"""B27a: export the independently verified 1.10x teacher and its receipts."""

import argparse
import os
from collections import Counter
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


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])


# ruff: noqa: E402
import numpy as np

from . import bridge_coverage_reference as ref
from . import bridge_enrich_teacher_audit as parent_audit
from . import bridge_report
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = ref.BASE / "teacher-audit"
SOURCES = tuple(dict.fromkeys((*ref.SOURCES, *parent_audit.SOURCES, "bridge_coverage_teacher_audit")))
TIMES = parent_audit.TIMES
FIELDS = parent_audit.FIELDS
prior = ref.prior


class Inputs(parent_audit.Inputs):
    def payload(self, path, stamp, size=None, *, teacher=False):
        if teacher and Path(path).resolve().is_relative_to(ref.folder_of(self.root).resolve()):
            return self.bind(path, stamp, "independent_B27_readback_sha256", size)
        return super().payload(path, stamp, size, teacher=teacher)


def read_seals(root, ident, data, evidence):
    rows, proof = ref.sealed(root, ident, data)
    folder = ref.folder_of(root)
    teacher = evidence.read(folder / "run.json", proof["teacher"])
    verify(evidence.read(folder / "complete.json") == dict(run=proof["teacher"], sites=len(rows)), "B27 teacher seal")
    contract = evidence.read(folder / "contract.json", proof["contract"])
    selection, parent, parent_contract, parent_check = parent_audit.read_seals(root, ident, evidence)
    expansion = root / ref.BASE.parent / "expand/teacher"
    verify(evidence.read(expansion / "selection-complete.json") == dict(sha256=ref.B15_SELECTION), "B27 expansion seal")
    expanded = evidence.read(expansion / "selection.json", ref.B15_SELECTION)
    verify(
        proof["parent"]
        == teacher["parent"]
        == contract["parent"]
        == dict(
            teacher=ref.B23_TEACHER,
            verification=ref.B23_VERIFICATION,
            contract=parent["contract"],
            expansion=ref.B15_SELECTION,
            transfer=ref.B1_SELECTION,
        )
        and expanded["reference"] == ref.B1_SELECTION
        and ref.select(parent_contract["fit"], expanded["order"], expanded["transfer"]) == ref.SITES
        and list(rows) == list(teacher["sites"]) == contract["sites"] == list(ref.SITES)
        and rows == teacher["sites"]
        and all(contract["prior_rows"][s] == parent["sites"][s] for s in rows)
        and all(contract["inputs"][s] == parent_contract["inputs"][s] for s in rows),
        "B27 fixed B23/B15 lineage",
    )
    return teacher, contract, proof, selection, parent_check


def verification_rows(root, teacher, proof, evidence):
    folder = ref.folder_of(root) / "verification"
    result, checked = [], None
    for i, attempt in enumerate(sorted(folder.iterdir()), 1):
        verify(attempt.is_dir() and attempt.name == f"attempt-{i:04d}", "B27 verification attempts")
        files = {p.name: evidence.measured(p) for p in sorted(attempt.iterdir())}
        marker = evidence.read(attempt / "complete.json", files["complete.json"]) if "complete.json" in files else None
        failure = evidence.read(attempt / "failure.json", files["failure.json"]) if "failure.json" in files else None
        run = evidence.read(attempt / "run.json", files["run.json"]) if "run.json" in files else None
        verify(not (marker and failure), "B27 conflicting verification outcomes")
        if marker:
            verify(run and marker == dict(run=files["run.json"], sites=len(teacher["sites"])), "B27 verification seal")
            if files["run.json"] == proof["verification"] and checked is None:
                checked = run
        measured = failure or run or {}
        if measured:
            verify(
                measured["teacher"] == proof["teacher"]
                and measured["contract"] == proof["contract"]
                and measured["source"] == teacher["source"]
                and measured["parent"] == proof["parent"],
                "B27 verification attempt identity",
            )
        result.append(
            dict(
                folder=evidence.path(attempt),
                attempt=i,
                status="complete" if marker else "failed" if failure else "running",
                report=files.get("run.json"),
                failure=files.get("failure.json"),
                reason=measured.get("reason"),
                sites=len(measured.get("sites", {})),
                cpu=measured.get("cpu"),
                git=measured.get("git"),
                files=len(files),
                bytes=sum(evidence.files[evidence.path(attempt / name)]["bytes"] for name in files),
                **{k: measured.get(k) for k in TIMES},
            )
        )
    verify(
        checked is not None and list(checked["sites"]) == list(teacher["sites"]), "B27 independent full verification"
    )
    return result, checked


def parent_site(root, site, contract, selection, parent_check, evidence):
    row = contract["prior_rows"][site]
    folder = root / row["folder"]
    receipt = evidence.read(folder / "attempt.json", row["receipt"])
    manifest = evidence.read(folder / "run.json", row["report"])
    evidence.inventory(folder, receipt["files"])
    proof = parent_check["sites"][site]["attempts"][-1]
    verify(
        receipt["arms"] == row["arms"]
        and receipt["zero_control"]
        and receipt["status"] == "admitted"
        and proof["receipt"] == row["receipt"]
        and proof["zero"]["certified"]
        and tuple(row["arms"]["1.2"]) == tuple(ref.ARMS),
        "B27 B23 admitted zero and 1.20 labels",
    )
    source = manifest["original"]
    provenance = parent_audit.source_receipts(root, site, contract["inputs"][site], source, selection, evidence)
    return source, dict(
        b23_receipt=row["receipt"],
        b23_report=row["report"],
        b23_folder=row["folder"],
        b23_zero_control=receipt["zero_control"],
        b23_zero_exact=proof["zero"]["exact"],
        **{f"b23_120_{arm}": row["arms"]["1.2"][arm] for arm in ref.ARMS},
        arjv=source["arjv"],
        **dict(zip(prior.PARAMS, source["parameters"], strict=True)),
        **source["co2_flags"],
        **provenance,
    )


def row_status(name, recorded, independent):
    if name in recorded["failures"]:
        return recorded["failures"][name]["status"], recorded["failures"][name]["reason"]
    if name in recorded["unattempted"]:
        return "unattempted", None
    if name in recorded["unverified"] or independent.get("status") != "checked":
        return "unverified", independent.get("reason")
    return "checked", None


def arm_rows(site, attempt, recorded, run, checked, terminal):
    """Keep every registered trajectory, even if the attempt stopped before publication."""
    rows = []
    for factor, arm in ref.JOBS:
        key, name = prior.factor_key(factor), prior.arm_key(factor, arm)
        control = factor == 1.0
        independent = checked["zero"] if control else checked["arms"].get(key, {}).get(arm, {})
        status, reason = row_status(name, recorded, independent)
        row = dict(
            site=site,
            attempt=attempt["number"],
            terminal=terminal,
            factor=key,
            arm=arm,
            status=status,
            reason=reason,
            independent_status=independent.get("status"),
            report=attempt["report"],
        )
        fail = recorded["failures"].get(name, {})
        row.update(failure_phase=fail.get("phase"), arm_cpu_s=fail.get("cpu_s"), arm_wall_s=fail.get("wall_s"))
        detail = run.get("control") if control else run.get("arms", {}).get(name)
        raw = recorded["files"].get("c100-base-diagnostic.npz" if control else name + ".npz", {})
        row.update(new_payload=raw.get("sha"), new_payload_bytes=raw.get("bytes", 0))
        if detail is None:
            verify(status != "checked", "B27 checked trajectory has no manifest")
            rows.append(row)
            continue
        metrics = detail["metrics"] if control else detail
        proof = detail if control else run["readbacks"].get(name, {})
        if control:
            zero = detail["comparison"]
            labels_count = len(detail["actual_fields"])
            row.update(
                zero_max_abs=max((v["max_abs"] for v in zero["fields"].values() if "max_abs" in v), default=0.0),
                zero_mismatches=sum(v.get("mismatches", 0) for v in zero["fields"].values()),
                zero_exact_fields=sum(v["exact"] for v in zero["fields"].values()),
                readback_exact=zero["exact"],
            )
            if status == "checked":
                verify(
                    detail["certified"]
                    and independent["certified"]
                    and independent["exact"] == zero["exact"]
                    and not zero["failed"]
                    and not independent["failed"],
                    "B27 checked zero control",
                )
        else:
            labels_count = len(proof["fields"]) if proof else len(run["source_fields"])
            row["readback_exact"] = proof.get("exact")
            if status == "checked":
                verify(
                    proof["exact"]
                    and proof["sha"] == raw["sha"] == metrics["sha"] == attempt["arms"][key][arm] == independent["sha"]
                    and independent["report"] == attempt["report"]
                    and independent["fields"] == labels_count,
                    "B27 independent five-arm readback",
                )
        exposure = run["exposures"][key]
        verify(
            labels_count == FIELDS
            and metrics["factor"] == factor
            and metrics["arm"] == arm
            and metrics["exposure"] == exposure["physical"]["sha"] == exposure["network"]["sha"],
            "B27 label schema and actual concentration",
        )
        prior.check_metrics(metrics, run["original"], arm)
        annual, build = metrics["annual"], metrics["build"]
        row.update(
            fields=labels_count,
            original_case=run["original"]["origin"]["case"],
            original_label=run["original"]["ordinary"][arm]["sha"],
            derived_case=run["origin"]["case"],
            exposure=metrics["exposure"],
            arjv=metrics["arjv"],
            **dict(zip(prior.PARAMS, metrics["parameters"], strict=True)),
            **{f"scale_{k}": v for k, v in zip(prior.PARAMS, metrics["multipliers"], strict=True)},
            last_clock=metrics["last_clock"],
            active_steps=metrics["active"],
            zero_days=metrics["zero_days"],
            min_soil_K=metrics["min_soil_K"],
            **{f"closure_{k}": metrics["closure"][k] for k in prior.CLOSURES},
            build_reused=build["reused"],
            build_cpu_s=0.0 if build["reused"] else build["lower"]["cpu_s"] + build["compile"]["cpu_s"],
            execution_cpu_s=metrics["timing"]["cpu_s"],
            execution_wall_s=metrics["timing"]["wall_s"],
            arm_cpu_s=proof.get("cpu_s", fail.get("cpu_s")),
            arm_wall_s=proof.get("wall_s", fail.get("wall_s")),
            **{
                f"{k.lower()}_total": fsum(v["sums"][k] for v in annual)
                for k in ("GPP", "NPP", "resp_maint", "resp_growth")
            },
            final_AGB=annual[-1]["endpoint"]["AGB"],
            final_BGB=annual[-1]["endpoint"]["BGB"],
        )
        rows.append(row)
    return rows


def site_tables(root, teacher, contract, checked, selection, parent_check, evidence):
    tables = dict(sites=[], attempts=[], arms=[], exposure=[], zero_fields=[])
    for site, row in teacher["sites"].items():
        source, provenance = parent_site(root, site, contract, selection, parent_check, evidence)
        verified = checked["sites"][site]
        for attempt, independent in zip(row["attempts"], verified["attempts"], strict=True):
            folder = root / attempt["folder"]
            recorded = evidence.read(folder / "attempt.json", attempt["receipt"])
            evidence.inventory(folder, recorded["files"])
            terminal = attempt["number"] == row["number"]
            run = evidence.read(folder / "run.json", attempt["report"]) if attempt["report"] else {}
            verify(not run.get("original") or run["original"] == source, "B27 same original B23 inputs")
            arm_table = arm_rows(site, attempt, recorded, run, independent, terminal)
            tables["arms"].extend(arm_table)
            exposures = parent_audit.exposure_rows(site, "fit", run.get("exposures", {}), source)
            tables["exposure"].extend(dict(attempt=attempt["number"], terminal=terminal, **x) for x in exposures)
            control = run.get("control")
            if control:
                tables["zero_fields"].extend(
                    dict(attempt=attempt["number"], terminal=terminal, certified=recorded["zero_control"], **x)
                    for x in parent_audit.zero_rows(site, control)
                )
            item = dict(
                site=site,
                attempt=attempt["number"],
                terminal=terminal,
                status=attempt["status"],
                reason=attempt["reason"],
                interrupted=recorded["interrupted"],
                zero_control=attempt["zero_control"],
                zero_exact=control["comparison"]["exact"] if control else None,
                new_labels=len(attempt["arms"].get("1.1", {})),
                new_payload_bytes=sum(x["new_payload_bytes"] for x in arm_table),
                failure_arms=len(recorded["failures"]),
                unattempted=len(recorded["unattempted"]),
                unverified=len(recorded["unverified"]),
                receipt=attempt["receipt"],
                report=attempt["report"],
                folder=attempt["folder"],
                files=len(recorded["files"]) + 1,
                bytes=attempt["bytes"],
                **{k: attempt[k] for k in TIMES},
            )
            verify(item["bytes"] == recorded["bytes"] + (folder / "attempt.json").stat().st_size, "B27 attempt bytes")
            tables["attempts"].append(item)
            if terminal:
                tables["sites"].append(
                    dict(
                        **item,
                        attempts=len(row["attempts"]),
                        verification_cpu_s=verified["cpu_s"],
                        verification_wall_s=verified["wall_s"],
                        **provenance,
                    )
                )
    return tables


def worker_rows(root, teacher, evidence):
    result = []
    for slot, attempts in teacher["workers"].items():
        for number, item in enumerate(attempts, 1):
            folder = root / item["folder"]
            evidence.inventory(folder, item["files"])
            stamp = item["files"].get("run.json", {}).get("sha")
            run = evidence.read(folder / "run.json", stamp) if stamp else {}
            result.append(
                dict(
                    slot=slot,
                    attempt=number,
                    folder=item["folder"],
                    report=stamp,
                    status=item["status"],
                    reason=run.get("reason"),
                    cpu=run.get("cpu"),
                    git=run.get("git"),
                    sites=len(run.get("sites", {})),
                    files=len(item["files"]),
                    bytes=sum(x["bytes"] for x in item["files"].values()),
                    **{k: item[k] for k in TIMES},
                )
            )
    return result


def summarize_tables(tables, teacher):
    sites, arms, exposure, zero = (tables[k] for k in ("sites", "arms", "exposure", "zero_fields"))
    verify(
        list(x["site"] for x in sites) == list(ref.SITES)
        and len(arms) == len(tables["attempts"]) * len(ref.JOBS)
        and len({(x["site"], x["attempt"], x["factor"], x["arm"]) for x in arms}) == len(arms),
        "B27 complete registered trajectory roster",
    )
    terminals = [x for x in arms if x["terminal"]]
    checked = [x for x in terminals if x["status"] == "checked"]
    controls = [x for x in checked if x["factor"] == "1.0"]
    labels = [x for x in checked if x["factor"] == "1.1"]
    certified = [x for x in zero if x["terminal"] and x["certified"]]
    verify(
        Counter(x["site"] for x in certified) == Counter({x["site"]: FIELDS + 2 for x in controls})
        and all(x["max_abs"] is None or 0 <= x["max_abs"] <= prior.ATOL for x in certified)
        and all(x["mismatches"] is None or x["mismatches"] == 0 for x in certified)
        and len(controls) == teacher["summary"]["zero_controls"]
        and len(labels) == teacher["summary"]["new_labels"],
        "B27 complete zero and new-label receipts",
    )
    physical = [x for x in arms if "last_clock" in x]
    verify(
        all(
            x["fields"] == FIELDS
            and x["last_clock"] == ref.CLOCK + ref.DAYS * 48
            and all(0 <= x[f"closure_{k}"] < (1e-7 if k == "energy" else prior.ATOL) for k in prior.CLOSURES)
            for x in physical
        ),
        "B27 native closure and final clock",
    )
    concentration = {}
    for key in ("1.0", "1.1"):
        values = [x for x in exposure if x["factor"] == key]
        if values:
            fields = [f"{k}_{y}" for k in ("original", "actual") for y in prior.YEARS]
            common = {k: values[0][k] for k in fields}
            verify(
                all(
                    x["physical_sha"] == values[0]["physical_sha"] == x["network_sha"]
                    and x["source_sha"] == values[0]["source_sha"]
                    and x["other_operands_equal"]
                    and all(x[k] == v for k, v in common.items())
                    for x in values
                ),
                "B27 common actual concentration",
            )
            concentration[key] = common
    return dict(
        sites=len(sites),
        site_status=dict(Counter(x["status"] for x in sites)),
        registered_trajectories=len(sites) * len(ref.JOBS),
        trajectory_arms=len(checked),
        terminal_arm_status=dict(Counter(x["status"] for x in terminals)),
        attempts=len(tables["attempts"]),
        zero_controls=len(controls),
        exact_zero_controls=sum(x["readback_exact"] for x in controls),
        zero_comparisons=len(certified),
        zero_max_abs=max((x["max_abs"] or 0.0 for x in certified), default=0.0),
        zero_mismatches=sum(x["mismatches"] or 0 for x in certified),
        observed_zero_comparisons=len(zero),
        observed_zero_max_abs=max((x["max_abs"] or 0.0 for x in zero), default=0.0),
        observed_zero_mismatches=sum(x["mismatches"] or 0 for x in zero),
        new_labels=len(labels),
        factor_labels={"1.1": len(labels)},
        exposures=sum(x["terminal"] for x in exposure),
        trajectory_days=len(checked) * ref.DAYS,
        trajectory_half_hours=len(checked) * ref.DAYS * 48,
        maximum_closure={k: max((x[f"closure_{k}"] for x in physical), default=None) for k in prior.CLOSURES},
        minimum_soil_K=min((x["min_soil_K"] for x in physical), default=None),
        new_label_bytes=sum(x["new_payload_bytes"] for x in labels),
        control_diagnostic_bytes=sum(x["new_payload_bytes"] for x in controls),
        retained_payload_bytes=sum(x["new_payload_bytes"] for x in arms),
        concentration=concentration,
    )


def accounting(root, teacher, proof, tables, evidence):
    folder = ref.folder_of(root)
    attempts, workers, verification = (tables[k] for k in ("attempts", "workers", "verification"))
    stages = [
        dict(phase="collection", report=proof["teacher"], rows=workers),
        dict(phase="finalization", report=proof["teacher"], rows=[dict(status="complete", **teacher["finalization"])]),
        dict(phase="verification", report=proof["verification"], rows=verification),
    ]
    for stage in stages:
        rows = stage.pop("rows")
        stage.update(
            invocations=len(rows),
            incomplete=sum(x["status"] == "running" for x in rows),
            cpu_s=fsum(x["cpu_s"] or 0.0 for x in rows),
            wall_s=fsum(x["wall_s"] or 0.0 for x in rows),
            peak_mib=max((x["peak_mib"] or 0.0 for x in rows), default=0.0),
            private_mib=max((x["private_mib"] or 0.0 for x in rows), default=0.0),
        )
    collection = teacher["collection_costs"]
    for k, other in (
        ("cpu_s", "cpu_s"),
        ("wall_s", "worker_wall_s"),
        ("peak_mib", "peak_mib"),
        ("private_mib", "private_mib"),
    ):
        np.testing.assert_allclose(stages[0][k], collection[other], atol=1e-8, rtol=0)
    for k in ("cpu_s", "wall_s"):
        np.testing.assert_allclose(
            fsum(x[k] or 0.0 for x in attempts), teacher["summary"][f"attempt_{k}"], atol=1e-8, rtol=0
        )
    prefix = evidence.path(folder) + "/"
    entries = {p: x for p, x in evidence.files.items() if p.startswith(prefix)}
    verify(
        set(entries) == {evidence.path(p) for p in folder.rglob("*") if p.is_file()}, "B27 complete archive inventory"
    )
    storage = {}
    for group, prefixes in (
        ("sites", ("sites/",)),
        ("workers", ("workers/",)),
        ("contract", ("contract.json",)),
        ("finalization", ("run.json", "complete.json")),
        ("verification", ("verification/",)),
    ):
        items = [x for path, x in entries.items() if path.removeprefix(prefix).startswith(prefixes)]
        storage[group] = dict(files=len(items), bytes=sum(x["bytes"] for x in items))
    verify(
        storage["sites"]["bytes"] == teacher["summary"]["bytes"]
        and storage["workers"]["bytes"] == collection["bytes"]
        and sum(x["files"] for x in storage.values()) == len(entries),
        "B27 archive byte and file accounting",
    )
    storage["total"] = dict(files=len(entries), bytes=sum(x["bytes"] for x in entries.values()))
    stages[0].update(**{k: sum(storage[g][k] for g in ("sites", "workers", "contract")) for k in ("files", "bytes")})
    stages[1].update(**storage["finalization"])
    stages[2].update(**storage["verification"])
    totals = dict(
        cpu_s=fsum(x["cpu_s"] for x in stages),
        wall_s_sum=fsum(x["wall_s"] for x in stages),
        attempt_cpu_s=teacher["summary"]["attempt_cpu_s"],
        attempt_wall_s=teacher["summary"]["attempt_wall_s"],
        unknown_cost_attempts=teacher["summary"]["unknown_cost_attempts"],
        peak_mib=max(x["peak_mib"] for x in stages),
        private_mib=max(x["private_mib"] for x in stages),
        cost_complete=not any(x["incomplete"] for x in stages) and not teacher["summary"]["unknown_cost_attempts"],
    )
    return stages, totals, storage


def collect(root, ident, data):
    root = Path(root)
    evidence = Inputs(root)
    teacher, contract, proof, selection, parent_check = read_seals(root, ident, data, evidence)
    verification, checked = verification_rows(root, teacher, proof, evidence)
    tables = site_tables(root, teacher, contract, checked, selection, parent_check, evidence)
    tables["workers"] = worker_rows(root, teacher, evidence)
    tables["verification"] = verification
    summary = summarize_tables(tables, teacher)
    summary["all_admitted"] = proof["all_admitted"]
    if proof["all_admitted"]:
        verify(
            (
                summary["sites"],
                summary["trajectory_arms"],
                summary["new_labels"],
                summary["zero_comparisons"],
                summary["exposures"],
            )
            == (24, 144, 120, 1344, 48),
            "B27 full teacher totals",
        )
    tables["costs"], summary["costs"], summary["storage"] = accounting(root, teacher, proof, tables, evidence)
    summary.update(
        input_files=len(evidence.files), input_modes=dict(Counter(item["mode"] for item in evidence.files.values()))
    )
    tables["inputs"] = evidence.rows()
    tables["summary"] = parent_audit.flatten_summary(summary)
    return tables, summary, evidence, proof


def run(args):
    started = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    prior.trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == (args.root / BASE).resolve()
        and not args.output.exists()
        and sha(ref.PLAN) == ref.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B27 registered teacher audit scope",
    )
    source = scripts(SOURCES)
    data = prior.trace.inputs(args.root, ident)
    tables, summary, evidence, proof = collect(args.root, ident, data)
    evidence.unchanged()
    verify(source == scripts(SOURCES) and proc.cpu_affinity() == [args.cpu], "B27 audit source or CPU changed")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, rows in tables.items():
        path = args.output / f"BRIDGE_COVERAGE_TEACHER_{key.upper()}.tsv"
        files[key] = {**bridge_report.save(path, rows), "file": path.name, "bytes": path.stat().st_size}
    record = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        protocol=ref.PLAN_SHA,
        selection=proof["selection"],
        teacher=proof["teacher"],
        verification=proof["verification"],
        parent=proof["parent"],
        contract=proof["contract"],
        summary=summary,
        inputs=evidence.files,
        files=files,
        **ref.old.measurements(proc, started),
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), tables=len(files)))
    print(summary["trajectory_arms"], summary["costs"], summary["storage"], flush=True)
    return record


if __name__ == "__main__":
    run(cli)
