"""B23a: compact, read-only audit of the sealed CO2 teachers and their accounting."""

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

from . import bridge_enrich_reference as ref
from . import bridge_report
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = ref.BASE / "teacher-audit"
TEACHER = "2201abccaaa49194fd32859cfee0684c59c505b3906c73a4132c8e81500097ac"
VERIFICATION = "d62033be9091e63c677721d96cd5f7b97421600ef1e30f7b3fde975b598279f8"
SOURCES = tuple(dict.fromkeys((*ref.SOURCES, "bridge_report", "bridge_enrich_teacher_audit")))
TIMES = ("cpu_s", "wall_s", "peak_mib", "private_mib")
GROUPS = ("fit", "long", "short")
EXPECTED = dict(fit=38, long=8, short=12)
FIELDS = 54


class Inputs:
    """Hash the small manifests; bind raw scientific arrays to their prior readback proofs."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def path(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()

    def bind(self, path, stamp, mode, size=None):
        key = self.path(path)
        count = path.stat().st_size
        verify(size is None or size == count, (key, "file size changed"))
        item = dict(sha=stamp, bytes=count, mode=mode)
        verify(self.files.setdefault(key, item) == item, (key, "conflicting input receipt"))
        return stamp

    def read(self, path, stamp=None):
        expected = sha(path) if stamp is None else stamp
        record = read_json(path, expected)
        self.bind(path, expected, "metadata_sha256")
        return record

    def measured(self, path, stamp=None):
        actual = sha(path)
        verify(stamp is None or actual == stamp, "source file digest")
        return self.bind(path, actual, "metadata_sha256")

    def payload(self, path, stamp, size=None, *, teacher=False):
        mode = "independent_B23_readback_sha256" if teacher else "original_source_receipt_sha256"
        return self.bind(path, stamp, mode, size)

    def inventory(self, folder, files):
        for name, item in files.items():
            path = folder / name
            if name.endswith(".npz"):
                self.payload(path, item["sha"], item["bytes"], teacher=True)
            else:
                verify(path.stat().st_size == item["bytes"], "attempt metadata size")
                self.measured(path, item["sha"])

    def unchanged(self):
        for key, item in self.files.items():
            path = self.root / key
            verify(path.stat().st_size == item["bytes"], (key, "audit input size changed"))
            if item["mode"] == "metadata_sha256":
                verify(sha(path) == item["sha"], (key, "audit input digest changed"))

    def rows(self):
        return [dict(path=k, **v) for k, v in sorted(self.files.items())]


def measured(record):
    values = {key: record[key] for key in TIMES}
    verify(all(np.isfinite(v) and v >= 0.0 for v in values.values()), "complete process measurement")
    return values


def read_seals(root, ident, evidence):
    folder = ref.folder_of(root)
    selection_path = root / ref.plan.BASE / "selection"
    selection = evidence.read(selection_path / "run.json", ref.SELECTION)
    verify(
        evidence.read(selection_path / "complete.json") == dict(run=ref.SELECTION, new=46, diagnostic=8, fit=38),
        "B23 original station selection seal",
    )
    teacher = evidence.read(folder / "run.json", TEACHER)
    verify(evidence.read(folder / "complete.json") == dict(run=TEACHER, sites=58), "B23 teacher seal")
    contract = evidence.read(folder / "contract.json", teacher["contract"])
    checked = folder / "verification/attempt-0001"
    verification = evidence.read(checked / "run.json", VERIFICATION)
    verify(
        evidence.read(checked / "complete.json") == dict(run=VERIFICATION, sites=58)
        and not (checked / "failure.json").exists(),
        "B23 independent verification seal",
    )
    verify(
        teacher["selection"] == contract["selection"] == verification["selection"] == ref.SELECTION
        and teacher["contract"] == verification["contract"]
        and teacher["protocol"] == contract["protocol"] == verification["protocol"] == ref.PLAN_SHA
        and teacher["physics"] == contract["physics"] == verification["physics"] == ref.PHYSICS
        and selection["runtime"] == teacher["runtime"] == contract["runtime"] == verification["runtime"] == ident
        and teacher["source"] == contract["source"] == verification["source"] == scripts(ref.SOURCES)
        and teacher["backend"] == verification["backend"] == "cpu"
        and teacher["precision"] == verification["precision"] == "float64"
        and verification["teacher"] == TEACHER,
        "B23 frozen teacher and verifier identity",
    )
    fit = selection["fit"]
    diagnostic = sorted(set(selection["roster"]) - set(fit))
    long = selection["extended"]
    short = sorted(set(diagnostic) - set(long))
    verify(
        contract["fit"] == fit
        and contract["diagnostic"] == diagnostic
        and contract["long"] == long
        and contract["short"] == short
        and contract["sites"] == fit + diagnostic
        and contract["pilots"] == list(ref.PILOTS)
        and list(teacher["pilots"]) == list(ref.PILOTS)
        and list(teacher["sites"]) == list(verification["sites"]) == contract["sites"]
        and list(contract["inputs"]) == contract["sites"]
        and contract["arms"] == list(ref.ARMS)
        and contract["factors"] == ref.FACTORS
        and contract["multipliers"] == {k: list(ref.native.ARMS[k]) for k in ref.ARMS}
        and contract["parameter_axes"] == list(ref.PARAMS)
        and contract["days"] == ref.DAYS
        and contract["years"] == list(ref.YEARS)
        and contract["initial_clock"] == ref.CLOCK
        and contract["original"] == selection["selection"]
        and [len(fit), len(long), len(short)] == list(EXPECTED.values()),
        "B23 registered exposure partition",
    )
    verify(
        ref.verification_seal(root, teacher, TEACHER) == VERIFICATION
        and ref.summarize(teacher["sites"]) == teacher["summary"]
        and ref.old.worker_costs(teacher["workers"]) == teacher["collection_costs"],
        "B23 receipt or cost aggregate",
    )
    return selection, teacher, contract, verification


def source_receipts(root, site, declared, source, selection, evidence):
    """Reconcile the original manifests and sealed payload digests without loading target arrays."""
    row = selection["roster"][site]
    verify(
        all(row[k] == declared[k] for k in ("case_receipt", "case", "report", "arms"))
        and row["site"] == site
        and row["status"] == "admitted"
        and declared["base"] == declared["arms"]["base"],
        "B23 source station receipt",
    )
    case_folder = root / declared["case_folder"]
    labels_folder = root / declared["label_folder"] / "labels" / site
    admission = evidence.read(case_folder / "receipts" / f"{site}.json", declared["case_receipt"])
    case_folder = case_folder / "cases" / site
    case = evidence.read(case_folder / "case.json", declared["case"])
    origin = source["origin"]
    weather = evidence.read(case_folder / "weather/run.json", origin["weather"])
    labels = evidence.read(labels_folder / "run.json", declared["report"])
    bundle_folder = root / declared["case_folder"] / "bundles" / site
    bundle = evidence.read(bundle_folder / "manifest.json", case["native_manifest"])
    deck = bundle_folder / "used_run.def"
    evidence.measured(deck, bundle["deck"])
    from jax_orchidee.driver.init import parse_run_def_bool
    from jax_orchidee.driver.run_def_materialization import read_run_def_values

    values = read_run_def_values(deck)
    flags = {k: parse_run_def_bool(values[k]) for k in ("DOWNREGULATION_CO2", "RIVER_ROUTING")}
    flags["routing_active"] = False
    verify(
        origin == labels["origin"]
        and origin
        == dict(
            case=declared["case"],
            initial=case["initial"],
            weather=case["weather"],
            forcing=weather["forcing"],
            bundle=bundle,
            mode="control",
        )
        and case["bundle"] == bundle
        and bundle["physics"] == ref.PHYSICS
        and bundle["site_code"] == site
        and admission["status"] == "admitted"
        and admission["group"] == "train"
        and admission["site"] == site
        and admission["case_sha256"] == origin["case"]
        and admission["initial_sha256"] == origin["initial"]
        and admission["weather_sha256"] == origin["weather"]
        and admission["atmosphere_sha256"] == origin["forcing"]
        and admission["bundle_sha256"] == case["native_manifest"]
        and admission["selection_sha256"] == bundle["panel_selection"]
        and source["co2"] == [x["co2"] for x in weather["years"]]
        and weather["counts"] == [365] * len(ref.YEARS)
        and [x["year"] for x in weather["years"]] == list(ref.YEARS)
        and weather["inputs"] == {k: bundle[k] for k in ("physics", "deck", "config", "start")}
        and labels["days"] == ref.DAYS
        and labels["source"] == scripts(ref.old.PHYSICAL_SOURCE)
        and labels["script"] == scripts(("daily_labels",))
        and source["parameters"] == bundle["start"]["parameter_readback"] == admission["checks"]["parameters"]
        and source["arjv"] == admission["checks"]["arjv"]
        and bundle["start"]["site"] == site
        and source["co2_flags"] == flags
        and not flags["DOWNREGULATION_CO2"],
        "B23 original source provenance",
    )
    old_base = source["original"]
    verify(
        old_base["report"] == declared["report"]
        and old_base["daily"] == declared["base"]
        and old_base["name"] == "base"
        and old_base["parameters"] == source["parameters"]
        and old_base["annual"] == labels["arms"]["base"]["annual"],
        "B23 original base receipt",
    )
    evidence.payload(case_folder / "initial.npz", origin["initial"])
    evidence.payload(case_folder / "weather/atmosphere.npz", origin["forcing"], source["atmosphere_bytes"])
    for arm in ref.ARMS:
        original = labels["arms"][arm]
        detail = source["ordinary"][arm]
        verify(
            detail == {k: original[k] for k in ("sha", "parameters", "multipliers")}
            and detail["sha"] == declared["arms"][arm],
            (site, arm, "original ordinary label receipt"),
        )
        ref.check_parameters(dict(detail, arjv=source["arjv"]), source, arm)
        evidence.payload(labels_folder / (arm + ".npz"), detail["sha"], old_base["bytes"] if arm == "base" else None)
    return dict(
        source_pool=declared["pool"],
        source_case_folder=declared["case_folder"],
        source_label_folder=declared["label_folder"],
        source_case_receipt=declared["case_receipt"],
        source_case=origin["case"],
        source_initial=origin["initial"],
        source_weather=origin["weather"],
        source_forcing=origin["forcing"],
        source_bundle=case["native_manifest"],
        source_deck=bundle["deck"],
        source_config=bundle["config"],
        source_checkpoint=bundle["start"]["checkpoint_sha256"],
        source_report=declared["report"],
        **{f"source_{arm}": declared["arms"][arm] for arm in ref.ARMS},
        source_atmosphere_bytes=source["atmosphere_bytes"],
    )


def zero_rows(site, control):
    comparison = control["comparison"]
    actual, original = control["actual_fields"], control["original_fields"]
    verify(
        set(actual) == set(original)
        and len(actual) == FIELDS
        and set(comparison["fields"]) == set(actual) | {"zero_gpp_steps", "zero_gpp_days"},
        "B23 all zero-control fields and GPP masks",
    )
    result = []
    for name, check in comparison["fields"].items():
        a, b = actual.get(name), original.get(name)
        verify((a is None) == (b is None), "zero-control source layout")
        row = dict(
            site=site,
            field=name,
            exact=check["exact"],
            max_abs=check.get("max_abs"),
            mismatches=check.get("mismatches"),
        )
        if a is not None:
            verify(a["shape"] == b["shape"] and a["dtype"] == b["dtype"], "zero-control array layout")
            row.update(
                shape="x".join(map(str, a["shape"])), dtype=a["dtype"], actual_sha=a["sha"], original_sha=b["sha"]
            )
        result.append(row)
    return result


def exposure_rows(site, group, exposures, source):
    result = []
    for key, item in exposures.items():
        verify(item == ref.expected_exposure(source, ref.FACTORS[key]), "B23 exact physical and network CO2")
        result.append(
            dict(
                site=site,
                group=group,
                factor=key,
                days=ref.DAYS,
                steps=ref.DAYS * 48,
                source_sha=item["original_air"]["sha"],
                physical_sha=item["physical"]["sha"],
                network_sha=item["network"]["sha"],
                other_operands_equal=item["other_operands_equal"],
                **{f"original_{year}": val for year, val in zip(ref.YEARS, item["original"], strict=True)},
                **{f"actual_{year}": val for year, val in zip(ref.YEARS, item["actual"], strict=True)},
            )
        )
    return result


def arm_rows(site, row, manifest, attempt, checked):
    result = []
    for factor, arm in ref.expected_runs(row["role"]):
        key, name = ref.factor_key(factor), ref.arm_key(factor, arm)
        control = factor == 1.0
        if control:
            detail = manifest["control"]
            m = detail["metrics"]
            zero = detail["comparison"]
            recovered = checked["zero"]
            verify(
                detail["certified"]
                and recovered["status"] == "checked"
                and recovered["certified"]
                and recovered["exact"] == zero["exact"]
                and not zero["failed"]
                and not recovered["failed"],
                "B23 zero independent readback",
            )
            raw = attempt["files"].get("c100-base-diagnostic.npz", {})
            labels_count = len(detail["actual_fields"])
            proof = dict(exact=zero["exact"], cpu_s=detail["cpu_s"], wall_s=detail["wall_s"])
            zero_max = max((v["max_abs"] for v in zero["fields"].values() if "max_abs" in v), default=0.0)
            zero_mismatch = sum(v.get("mismatches", 0) for v in zero["fields"].values())
            exact_fields = sum(v["exact"] for v in zero["fields"].values())
        else:
            m = manifest["arms"][name]
            proof = manifest["readbacks"][name]
            recovered = checked["arms"][key][arm]
            raw = attempt["files"][name + ".npz"]
            labels_count = len(proof["fields"])
            verify(
                proof["exact"]
                and proof["sha"] == raw["sha"] == row["arms"][key][arm] == m["sha"] == recovered["sha"]
                and recovered["status"] == "checked"
                and recovered["report"] == row["report"]
                and recovered["fields"] == labels_count,
                "B23 independent new-label receipt",
            )
            zero_max, zero_mismatch, exact_fields = None, None, None
        exposure = manifest["exposures"][key]
        verify(
            labels_count == FIELDS
            and m["factor"] == factor
            and m["arm"] == arm
            and m["exposure"] == exposure["physical"]["sha"] == exposure["network"]["sha"],
            "B23 full label schema and concentration",
        )
        ref.check_metrics(m, manifest["original"], arm)
        annual = m["annual"]
        build = m["build"]
        result.append(
            dict(
                site=site,
                role=row["role"],
                group=row["group"],
                factor=key,
                arm=arm,
                status="checked",
                chargeable=False,
                original_case=manifest["original"]["origin"]["case"],
                original_label=manifest["original"]["ordinary"][arm]["sha"],
                derived_case=manifest["origin"]["case"],
                exposure=exposure["physical"]["sha"],
                arjv=m["arjv"],
                **dict(zip(ref.PARAMS, m["parameters"], strict=True)),
                **{f"scale_{k}": v for k, v in zip(ref.PARAMS, m["multipliers"], strict=True)},
                days=ref.DAYS,
                steps=ref.DAYS * 48,
                last_clock=m["last_clock"],
                fields=labels_count,
                active_steps=m["active"],
                zero_days=m["zero_days"],
                min_soil_K=m["min_soil_K"],
                **{f"closure_{k}": m["closure"][k] for k in ref.CLOSURES},
                zero_max_abs=zero_max,
                zero_mismatches=zero_mismatch,
                zero_exact_fields=exact_fields,
                readback_exact=proof["exact"],
                new_payload=raw.get("sha"),
                new_payload_bytes=raw.get("bytes", 0),
                build_reused=build["reused"],
                build_cpu_s=0.0 if build["reused"] else build["lower"]["cpu_s"] + build["compile"]["cpu_s"],
                execution_cpu_s=m["timing"]["cpu_s"],
                execution_wall_s=m["timing"]["wall_s"],
                arm_cpu_s=proof["cpu_s"],
                arm_wall_s=proof["wall_s"],
                gpp_total=fsum(v["sums"]["GPP"] for v in annual),
                npp_total=fsum(v["sums"]["NPP"] for v in annual),
                resp_maint_total=fsum(v["sums"]["resp_maint"] for v in annual),
                resp_growth_total=fsum(v["sums"]["resp_growth"] for v in annual),
                final_AGB=annual[-1]["endpoint"]["AGB"],
                final_BGB=annual[-1]["endpoint"]["BGB"],
                report=row["report"],
            )
        )
    return result


def site_rows(root, selection, teacher, contract, verification, evidence):
    tables = dict(sites=[], arms=[], exposure=[], zero_fields=[])
    for site, row in teacher["sites"].items():
        # This frozen run has one admitted attempt at every station. Earlier
        # external technical failure records do not belong to this seal.
        verify(
            row["status"] == "admitted"
            and row["zero_control"]
            and len(row["attempts"]) == row["number"] == 1
            and row["role"] == ref.role_of(contract, site)
            and row["group"] == ref.group_of(contract, site),
            "B23 current sealed station roster",
        )
        attempt = row["attempts"][0]
        folder = root / row["folder"]
        verify(folder.resolve().is_relative_to(ref.folder_of(root).resolve()), "B23 teacher attempt path")
        recorded = evidence.read(folder / "attempt.json", row["receipt"])
        run = evidence.read(folder / "run.json", row["report"])
        evidence.inventory(folder, recorded["files"])
        source = source_receipts(root, site, contract["inputs"][site], run["original"], selection, evidence)
        raw, stamp = ref.inspect_attempt(
            folder, ref.header(contract, teacher["contract"], site, 1), contract, run["original"], rehash=False
        )
        verify(
            raw == recorded
            and stamp == attempt["receipt"] == row["receipt"]
            and not recorded["failures"]
            and not recorded["unattempted"]
            and not recorded["unverified"]
            and not recorded["interrupted"]
            and all(row[k] == attempt[k] for k in attempt)
            and all(attempt[k] == recorded[k] for k in ("status", "report", "arms", "zero_control", "reason", *TIMES))
            and attempt["bytes"] == recorded["bytes"] + (folder / "attempt.json").stat().st_size,
            "B23 station attempt and stored bytes",
        )
        verified = verification["sites"][site]
        check = verified["attempts"][0]
        verify(
            len(verified["attempts"]) == 1
            and (verified["role"], verified["group"], verified["status"]) == (row["role"], row["group"], row["status"])
            and (check["receipt"], check["number"], check["status"]) == (row["receipt"], 1, row["status"]),
            "B23 station verification identity",
        )
        control = run["control"]
        a = arm_rows(site, row, run, recorded, check)
        z = zero_rows(site, control)
        e = exposure_rows(site, row["group"], run["exposures"], run["original"])
        tables["arms"].extend(a)
        tables["zero_fields"].extend(z)
        tables["exposure"].extend(e)
        tables["sites"].append(
            dict(
                site=site,
                group=row["group"],
                role=row["role"],
                status=row["status"],
                chargeable=False,
                attempt=1,
                zero_control=row["zero_control"],
                zero_exact=control["comparison"]["exact"],
                zero_max_abs=a[0]["zero_max_abs"],
                zero_mismatches=a[0]["zero_mismatches"],
                zero_fields=len(z),
                new_labels_110=len(row["arms"].get("1.1", {})),
                new_labels_120=len(row["arms"].get("1.2", {})),
                new_payload_bytes=sum(x["new_payload_bytes"] for x in a),
                receipt=row["receipt"],
                report=row["report"],
                folder=row["folder"],
                derived_case=run["origin"]["case"],
                arjv=run["original"]["arjv"],
                **dict(zip(ref.PARAMS, run["original"]["parameters"], strict=True)),
                **run["original"]["co2_flags"],
                **source,
                bytes=row["bytes"],
                files=len(recorded["files"]) + 1,
                **measured(row),
                verification_cpu_s=verified["cpu_s"],
                verification_wall_s=verified["wall_s"],
            )
        )
    return tables


def worker_rows(root, teacher, contract, evidence):
    verify(
        ref.worker_inventory(root, ref.folder_of(root), contract, teacher["contract"], teacher["sites"])
        == teacher["workers"],
        "B23 worker inventory",
    )
    result = []
    for slot, attempts in teacher["workers"].items():
        verify(len(attempts) == 1, "one invocation per frozen B23 worker")
        item = attempts[0]
        folder = root / item["folder"]
        evidence.inventory(folder, item["files"])
        stamp = item["files"]["run.json"]["sha"]
        run = evidence.read(folder / "run.json", stamp)
        verify(
            run["status"] == item["status"] == "complete"
            and list(run["sites"]) == run["scheduled"]
            and measured(run) == measured(item)
            and run["affinity"] == [run["cpu"]],
            "B23 complete collection worker",
        )
        result.append(
            dict(
                slot=slot,
                folder=item["folder"],
                report=stamp,
                status=item["status"],
                cpu=run["cpu"],
                git=run["git"],
                sites=len(run["sites"]),
                files=len(item["files"]),
                bytes=sum(x["bytes"] for x in item["files"].values()),
                chargeable=True,
                **measured(item),
            )
        )
    return result


def costs(teacher, verification, sites, workers, evidence, root):
    collection = teacher["collection_costs"]
    measure = teacher["finalization"]
    stages = [
        dict(
            phase="collection",
            report=TEACHER,
            invocations=len(workers),
            chargeable=True,
            cpu_s=collection["cpu_s"],
            wall_s=collection["worker_wall_s"],
            peak_mib=collection["peak_mib"],
            private_mib=collection["private_mib"],
        ),
        dict(
            phase="finalization",
            report=TEACHER,
            invocations=1,
            chargeable=True,
            cpu=teacher["cpu"],
            git=teacher["git"],
            **measured(measure),
        ),
        dict(
            phase="verification",
            report=VERIFICATION,
            invocations=1,
            chargeable=True,
            cpu=verification["cpu"],
            git=verification["git"],
            **measured(verification),
        ),
    ]
    verify(len(workers) == collection["invocations"] == 5 and not collection["incomplete"], "complete collection count")
    for name, key in (("cpu_s", "cpu_s"), ("wall_s", "worker_wall_s")):
        np.testing.assert_allclose(fsum(v[name] for v in workers), collection[key], atol=1e-9, rtol=0)
    verify(
        max(v["peak_mib"] for v in workers) == collection["peak_mib"]
        and max(v["private_mib"] for v in workers) == collection["private_mib"]
        and sum(v["bytes"] for v in workers) == collection["bytes"],
        "B23 worker cost and storage totals",
    )
    attempt_cpu = fsum(x["cpu_s"] for x in sites)
    attempt_wall = fsum(x["wall_s"] for x in sites)
    verify_cpu = fsum(x["verification_cpu_s"] for x in sites)
    verify_wall = fsum(x["verification_wall_s"] for x in sites)
    for actual, stated in (
        (attempt_cpu, teacher["summary"]["attempt_cpu_s"]),
        (attempt_wall, teacher["summary"]["attempt_wall_s"]),
    ):
        np.testing.assert_allclose(actual, stated, atol=1e-8, rtol=0)
    overhead = dict(
        collection_cpu_s=collection["cpu_s"] - attempt_cpu,
        collection_wall_s=collection["worker_wall_s"] - attempt_wall,
        verification_cpu_s=verification["cpu_s"] - verify_cpu,
        verification_wall_s=verification["wall_s"] - verify_wall,
    )
    verify(all(x >= -1e-8 for x in overhead.values()), "worker overhead double counting")
    totals = dict(
        cpu_s=fsum(x["cpu_s"] for x in stages),
        wall_s_sum=fsum(x["wall_s"] for x in stages),
        peak_mib=max(x["peak_mib"] for x in stages),
        private_mib=max(x["private_mib"] for x in stages),
        overhead=overhead,
        cost_complete=True,
    )
    folder = ref.folder_of(root)
    groups = dict(
        contract=[folder / "contract.json"],
        finalization=[folder / "run.json", folder / "complete.json"],
        verification=[folder / "verification/attempt-0001" / name for name in ("run.json", "complete.json")],
    )
    storage = {
        group: dict(files=len(paths), bytes=sum(evidence.files[evidence.path(p)]["bytes"] for p in paths))
        for group, paths in groups.items()
    }
    storage.update(
        sites=dict(files=sum(v["files"] for v in sites), bytes=sum(v["bytes"] for v in sites)),
        workers=dict(files=sum(v["files"] for v in workers), bytes=sum(v["bytes"] for v in workers)),
    )
    verify(storage["sites"]["bytes"] == teacher["summary"]["bytes"], "all B23 station archive bytes")
    storage["total"] = dict(
        files=sum(x["files"] for x in storage.values()), bytes=sum(x["bytes"] for x in storage.values())
    )
    prefix = evidence.path(folder) + "/"
    archive_entries = [item for path, item in evidence.files.items() if path.startswith(prefix)]
    verify(
        storage["total"] == dict(files=len(archive_entries), bytes=sum(x["bytes"] for x in archive_entries)),
        "B23 complete committed archive entries",
    )
    stages[0].update(**{k: sum(storage[g][k] for g in ("sites", "workers", "contract")) for k in ("files", "bytes")})
    stages[1].update(**storage["finalization"])
    stages[2].update(**storage["verification"])
    return stages, totals, storage


def summarize_tables(tables, expected=EXPECTED):
    sites, arms, exposure, zero = (tables[k] for k in ("sites", "arms", "exposure", "zero_fields"))
    verify(
        Counter(v["group"] for v in sites) == Counter(expected)
        and len({v["site"] for v in sites}) == len(sites)
        and all(x["status"] == "admitted" and x["zero_control"] for x in sites),
        "B23 complete site admission and groups",
    )
    group = {x["site"]: x["group"] for x in sites}
    expected_arms = {
        (s, ref.factor_key(f), k)
        for s, g in group.items()
        for f, k in ref.expected_runs("fit" if g == "fit" else "diagnostic")
    }
    expected_exposure = {(s, f) for s, f, _ in expected_arms}
    verify(
        len(arms) == len(expected_arms)
        and {(v["site"], v["factor"], v["arm"]) for v in arms} == expected_arms
        and len(exposure) == len(expected_exposure)
        and {(v["site"], v["factor"]) for v in exposure} == expected_exposure,
        "B23 complete native arm and exposure roster",
    )
    verify(
        Counter(x["site"] for x in zero) == Counter({s: FIELDS + 2 for s in group})
        and len({(x["site"], x["field"]) for x in zero}) == len(zero)
        and all(x["max_abs"] is None or 0 <= x["max_abs"] <= ref.ATOL for x in zero)
        and all(x["mismatches"] is None or x["mismatches"] == 0 for x in zero),
        "B23 every zero-control field and GPP mask",
    )
    maxima = {k: max(v[f"closure_{k}"] for v in arms) for k in ref.CLOSURES}
    verify(
        all(0 <= v[f"closure_{key}"] < (1e-7 if key == "energy" else ref.ATOL) for v in arms for key in ref.CLOSURES)
        and all(
            x["fields"] == FIELDS and x["last_clock"] == ref.CLOCK + ref.DAYS * 48 and x["status"] == "checked"
            for x in arms
        ),
        "B23 native physical closure, field coverage and final clock",
    )
    controls = [x for x in arms if x["factor"] == "1.0"]
    new = [x for x in arms if x["factor"] != "1.0"]
    concentrations = {}
    for key in ("1.0", "1.1", "1.2"):
        values = [x for x in exposure if x["factor"] == key]
        if not values:
            continue
        fields = [f"{k}_{y}" for k in ("original", "actual") for y in ref.YEARS]
        expected_values = {k: values[0][k] for k in fields}
        verify(
            all(
                x["physical_sha"] == values[0]["physical_sha"] == x["network_sha"]
                and x["source_sha"] == values[0]["source_sha"]
                and x["other_operands_equal"]
                and all(x[k] == v for k, v in expected_values.items())
                for x in values
            ),
            "B23 common annual concentration and identical physical/neural operands",
        )
        concentrations[key] = expected_values
    return dict(
        sites=len(sites),
        groups=dict(expected),
        trajectory_arms=len(arms),
        zero_controls=len(controls),
        exact_zero_controls=sum(x["readback_exact"] for x in controls),
        zero_comparisons=len(zero),
        zero_max_abs=max((x["max_abs"] for x in zero if x["max_abs"] is not None), default=0.0),
        zero_mismatches=sum(x["mismatches"] or 0 for x in zero),
        new_labels=len(new),
        factor_labels=dict(Counter(x["factor"] for x in new)),
        exposures=len(exposure),
        trajectory_days=len(arms) * ref.DAYS,
        trajectory_half_hours=len(arms) * ref.DAYS * 48,
        maximum_closure=maxima,
        minimum_soil_K=min(x["min_soil_K"] for x in arms),
        new_label_bytes=sum(x["new_payload_bytes"] for x in new),
        control_diagnostic_bytes=sum(x["new_payload_bytes"] for x in controls),
        concentration=concentrations,
    )


def flatten_summary(record, prefix=""):
    result = []
    for key, value in record.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.extend(flatten_summary(value, name))
        else:
            result.append(dict(metric=name, value=value))
    return result


def collect(root, ident):
    root = Path(root)
    evidence = Inputs(root)
    selection, teacher, contract, verification = read_seals(root, ident, evidence)
    tables = site_rows(root, selection, teacher, contract, verification, evidence)
    workers = worker_rows(root, teacher, contract, evidence)
    tables["workers"] = workers
    stages, totals, storage = costs(teacher, verification, tables["sites"], workers, evidence, root)
    tables["costs"] = stages
    summary = summarize_tables(tables)
    verify(
        (
            summary["sites"],
            summary["trajectory_arms"],
            summary["zero_controls"],
            summary["new_labels"],
            summary["exposures"],
        )
        == (58, 288, 58, 230, 136)
        and summary["factor_labels"] == teacher["summary"]["factor_labels"] == {"1.1": 20, "1.2": 210}
        and summary["zero_controls"] == teacher["summary"]["zero_controls"]
        and summary["new_labels"] == teacher["summary"]["new_labels"]
        and summary["new_label_bytes"] + summary["control_diagnostic_bytes"]
        == sum(v["new_payload_bytes"] for v in tables["sites"]),
        "B23 registered complete native label totals",
    )
    summary.update(
        costs=totals,
        storage=storage,
        input_files=len(evidence.files),
        input_modes=dict(Counter(item["mode"] for item in evidence.files.values())),
    )
    tables["inputs"] = evidence.rows()
    tables["summary"] = flatten_summary(summary)
    return tables, summary, evidence


def run(args):
    started = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    ref.trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == (args.root / BASE).resolve()
        and not args.output.exists()
        and sha(ref.PLAN) == ref.PLAN_SHA
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B23 registered audit scope",
    )
    source = scripts(SOURCES)
    tables, summary, evidence = collect(args.root, ident)
    evidence.unchanged()
    verify(source == scripts(SOURCES) and proc.cpu_affinity() == [args.cpu], "B23 audit source or CPU changed")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, rows in tables.items():
        path = args.output / f"BRIDGE_ENRICH_TEACHER_{key.upper()}.tsv"
        files[key] = {**bridge_report.save(path, rows), "file": path.name, "bytes": path.stat().st_size}
    record = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        source=source,
        protocol=ref.PLAN_SHA,
        selection=ref.SELECTION,
        teacher=TEACHER,
        verification=VERIFICATION,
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
