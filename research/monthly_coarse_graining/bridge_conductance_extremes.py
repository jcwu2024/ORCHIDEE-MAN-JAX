"""B11a post-hoc C3 GPP errors in the physically extreme conductance intervals."""

import argparse
import ctypes
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

CPU = 18
ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
LIMITS = (1.0, 100.0, 10000.0, 1000000.0)
BINS = ("le1", "gt1_le100", "gt100_le1e4", "gt1e4_le1e6", "gt1e6")
COMBOS = ("TT", "NN", "TN", "NT")
CACHE_SHA = "c6ff0f5f493a5f4d38830297ccb217483adfd5988eff36cb13cd272de003e7e7"


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(CPU,), required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import jax
import numpy as np

from . import bridge_conductance_cache as b11
from . import bridge_soil_archive as archive
from . import bridge_soil_eval as e
from . import bridge_soil_report as report
from . import bridge_trace as trace
from . import shared_data
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys((*b11.SOURCES, "bridge_conductance_extremes")))
STEPS = b11.DAYS * 48
H_FULL = 1 - e.GATE


def categories(gs):
    """Physical magnitude bins, with each upper bound included in that bin."""
    verify(np.isfinite(gs).all(), "finite physical gs")
    return np.searchsorted(LIMITS, abs(gs), side="left")


def sums(cat, values):
    return np.bincount(cat.ravel(), weights=np.asarray(values, dtype=np.float64).ravel(), minlength=len(BINS))


def frequencies(cat):
    return np.bincount(cat.ravel(), minlength=len(BINS))


def level_rows(key, cat, truth, result, h, q, true_h, true_q):
    counts = frequencies(cat)
    err = result.gpp - truth.gpp
    gs_cat = categories(result.gsmean)
    fields = dict(
        physical_abs=abs(truth.gpp),
        predicted_abs=abs(result.gpp),
        error_abs=abs(err),
        error_signed=err,
        source_active=truth.assimilate,
        predicted_active=result.assimilate,
        activity_miss=truth.assimilate != result.assimilate,
        gs_same_bin=cat == gs_cat,
        gs_above1=abs(result.gsmean) > 1,
        gs_above1e6=abs(result.gsmean) > 1e6,
        gs_negative=result.gsmean < 0,
        h=h,
        q_gkg=q * 1000,
        h_error_abs=abs(h - true_h),
        q_error_abs_gkg=abs(q - true_q) * 1000,
        h_wet=h > e.GATE,
        h_full=h >= H_FULL,
    )
    grouped = {k: sums(cat, v) for k, v in fields.items()}
    rows = []
    for i, label in enumerate(BINS):
        selected = gs_cat[cat == i]
        rows.append(
            dict(
                **key,
                bin=label,
                count=int(counts[i]),
                **{k: float(x[i]) for k, x in grouped.items()},
                predicted_gs_max=float(abs(result.gsmean[cat == i]).max(initial=0)),
                **{f"pred_bin_{j}": int((selected == j).sum()) for j in range(len(BINS))},
            )
        )
    return rows


def response_rows(key, truth, base_truth, result, base_result):
    cat = categories(np.maximum(abs(truth.gsmean), abs(base_truth.gsmean)))
    actual = truth.gpp - base_truth.gpp
    predicted = result.gpp - base_result.gpp
    error = predicted - actual
    gs_pair = np.maximum(abs(result.gsmean), abs(base_result.gsmean))
    gs_cat = categories(gs_pair)
    fields = dict(
        physical_abs=abs(actual),
        predicted_abs=abs(predicted),
        error_abs=abs(error),
        error_signed=error,
        source_active=truth.assimilate | base_truth.assimilate,
        predicted_active=result.assimilate | base_result.assimilate,
        activity_miss=(truth.assimilate != result.assimilate) | (base_truth.assimilate != base_result.assimilate),
        gs_same_bin=cat == gs_cat,
        gs_above1=gs_pair > 1,
        gs_above1e6=gs_pair > 1e6,
        both_physical_extreme=(abs(truth.gsmean) > 1) & (abs(base_truth.gsmean) > 1),
    )
    grouped = {k: sums(cat, v) for k, v in fields.items()}
    counts = frequencies(cat)
    return [
        dict(
            **key,
            bin=label,
            count=int(counts[i]),
            **{k: float(x[i]) for k, x in grouped.items()},
            predicted_gs_max=float(gs_pair[cat == i].max(initial=0)),
        )
        for i, label in enumerate(BINS)
    ]


def context_rows(key, cat, truth, h, q, qair, air, plant):
    """Unrepeated physical context and source-clock extent of each magnitude stratum."""
    clock = (b11.CLOCK + np.arange(1, STEPS + 1)).reshape(h.shape)
    fields = dict(
        h=h,
        q_gkg=q * 1000,
        qair_gkg=qair * 1000,
        q_minus_qair_gkg=(q - qair) * 1000,
        swdown=np.asarray(air.swdown),
        temp_air=np.asarray(air.temp_air),
        vcmax=np.broadcast_to(np.asarray(plant.vcmax)[:, None], h.shape),
        gs=truth.gsmean,
        gpp=truth.gpp,
    )
    rows = []
    for i, label in enumerate(BINS):
        mask = cat == i
        count = int(mask.sum())
        row = dict(
            **key,
            bin=label,
            count=count,
            active=int(truth.assimilate[mask].sum()),
            light=int((fields["swdown"][mask] > e.GATE).sum()),
            h_wet=int((h[mask] > e.GATE).sum()),
            h_full=int((h[mask] >= H_FULL).sum()),
            negative_gs=int((truth.gsmean[mask] < 0).sum()),
            clock_first=int(clock[mask].min()) if count else None,
            clock_last=int(clock[mask].max()) if count else None,
        )
        for name, values in fields.items():
            x = values[mask]
            row.update(
                {
                    name + "_sum": float(x.sum()),
                    name + "_min": float(x.min()) if count else None,
                    name + "_max": float(x.max()) if count else None,
                }
            )
        rows.append(row)
    return rows


def check_candidate(result, stored, receipt):
    delta = abs(result.gsmean - stored)
    transformed = abs(np.arctan(result.gsmean / b11.GS_SCALE) - np.arctan(stored / b11.GS_SCALE))
    verify(np.isfinite(result.gpp).all() and np.isfinite(result.gsmean).all(), "finite candidate C3")
    verify(
        delta.max() <= b11.ATOL
        and transformed.max() <= b11.ATOL
        and np.array_equal(categories(stored), categories(result.gsmean)),
        "B11 candidate gs reproduction",
    )
    verify(
        np.array_equal(stored == 0, result.gsmean == 0) and np.all(result.gsmean[~result.assimilate] == 0),
        "candidate zero gate",
    )
    verify(int(result.assimilate.sum()) == receipt["active"], "B11 candidate active count")
    reconstructible = receipt["zeros"] == receipt["steps"] - receipt["active"]
    if reconstructible:
        np.testing.assert_array_equal(result.assimilate, stored != 0)
    return dict(
        gs_max_abs=float(delta.max()),
        atan_max_abs=float(transformed.max()),
        active=int(result.assimilate.sum()),
        active_step_mask_checked=reconstructible,
        zero_gate_mismatch=0,
        bin_mismatch=0,
    )


def open_selected(path, record):
    """Authenticate only the scalar cache fields actually consumed by this diagnostic."""
    fields = {"shared": ("target_dq",), **{str(seed): ("h", "dq", "gs") for seed in b11.SEEDS}}
    selected = {}
    for group, keys in fields.items():
        for key in keys:
            proof = record["files"][group][key]
            file = path / proof["file"]
            verify(
                proof["file"] == b11.filename(group, key)
                and proof["shape"] == list(b11.SCHEMA[group][key])
                and proof["dtype"] == "float64"
                and file.stat().st_size == proof["bytes"]
                and sha(file) == proof["sha"],
                (group, key, "B11 scalar archive"),
            )
            selected[group, key] = (file, proof)
    return selected


def slice_field(selected, group, key, index):
    file, proof = selected[group, key]
    mapping = np.load(file, mmap_mode="r", allow_pickle=False)
    try:
        verify(
            list(mapping.shape) == proof["shape"] and mapping.dtype == np.float64 and not mapping.flags.writeable,
            "source scalar map",
        )
        return b11.numeric(key, np.array(mapping[index], copy=True), (b11.DAYS, 48))
    finally:
        archive.close_mapping(mapping)


def resource(proc):
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong)
            for n in (
                "total_phys",
                "avail_phys",
                "total_page",
                "avail_page",
                "total_virtual",
                "avail_virtual",
                "avail_extended",
            )
        ]

    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    verify(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)), "Windows free virtual memory")
    usage = proc.memory_info()
    return dict(
        free_virtual_mib=memory.avail_page / 2**20,
        private_mib=usage.private / 2**20,
        peak_commit_mib=usage.peak_pagefile / 2**20,
        peak_mib=usage.peak_wset / 2**20,
    )


def evaluate(kernel, case, plant, air, tide, h, q):
    result, timing = kernel(case.site, plant, air, tide, h, q)
    result = jax.device_get(result)
    verify(
        result.gpp.shape == result.gsmean.shape == result.assimilate.shape == h.shape
        and np.isfinite(result.gpp).all()
        and np.isfinite(result.gsmean).all()
        and np.all(result.gpp[~result.assimilate] == 0)
        and np.all(result.gsmean[~result.assimilate] == 0),
        "finite original C3 outputs",
    )
    return result, timing


def save(path, rows):
    from . import bridge_read

    return bridge_read.save(path, rows)


def reduce_rows(rows, expected_arms):
    """Pool additive half-hour sums, retaining denominators and complete-site counts."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"], row["combo"]].append(row)
    summaries = []
    for (seed, combo), part in groups.items():
        site_arm = defaultdict(set)
        for row in part:
            site_arm[row["site"]].add(row["arm"])
        total = sum(r["count"] for r in part)
        error = sum(r["error_abs"] for r in part)
        signals = sum(r["physical_abs"] for r in part)
        fields = [k for k in part[0] if k not in ("seed", "combo", "site", "arm", "bin", "count", "predicted_gs_max")]
        for label in (*BINS, "all"):
            chosen = part if label == "all" else [r for r in part if r["bin"] == label]
            n = sum(r["count"] for r in chosen)
            v = {k: sum(r[k] for r in chosen) for k in fields}
            summaries.append(
                dict(
                    seed=seed,
                    combo=combo,
                    bin=label,
                    sites=len(site_arm),
                    arms=sum(map(len, site_arm.values())),
                    complete_sites=sum(len(v) == expected_arms for v in site_arm.values()),
                    count=n,
                    total_count=total,
                    step_share=n / total,
                    absolute_error_share=v["error_abs"] / error if error else None,
                    signal_share=v["physical_abs"] / signals if signals else None,
                    contribution=v["error_abs"] / total,
                    conditional_mae=v["error_abs"] / n if n else None,
                    physical_abs_contribution=v["physical_abs"] / total,
                    predicted_gs_max=max(r["predicted_gs_max"] for r in chosen),
                    **v,
                )
            )
    return summaries


def reduce_context(rows):
    output = []
    for label in (*BINS, "all"):
        chosen = rows if label == "all" else [r for r in rows if r["bin"] == label]
        count = sum(r["count"] for r in chosen)
        fields = {}
        for k in chosen[0]:
            if k in ("site", "arm", "bin", "count"):
                continue
            values = [r[k] for r in chosen if r[k] is not None]
            fields[k] = (
                (
                    min(values)
                    if k.endswith("_min") or k == "clock_first"
                    else max(values)
                    if k.endswith("_max") or k == "clock_last"
                    else sum(values)
                )
                if values
                else None
            )
        output.append(dict(bin=label, count=count, **fields))
    return output


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    trace.batch_parents.check_runtime(args, ids)
    base = args.root / b11.BASE
    teacher_path = args.root / archive.BASE / "archive"
    cache_path = base / "cache"
    verify(
        args.cpu == CPU
        and proc.cpu_affinity() == [CPU]
        and args.output.resolve() == (base / "extremes").resolve()
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "registered local diagnostic",
    )
    initial_resource = resource(proc)
    verify(initial_resource["free_virtual_mib"] >= 3072, "free virtual memory below 3 GiB")
    record, digest = b11.sealed(cache_path)
    physical, physical_sha = archive.sealed(teacher_path)
    verify(
        digest == CACHE_SHA and record["archive"] == physical_sha and record["runtime"] == physical["runtime"] == ident,
        "B11 frozen input",
    )
    maps = archive.arrays(teacher_path, physical)
    for m in maps.values():
        archive.close_mapping(m)
    del maps
    selected = open_selected(cache_path, record)
    data = trace.inputs(args.root, ident)
    verify(
        sorted(data.rows) == physical["sites"] == record["sites"] and data.evidence == physical["selection"],
        "six-year training provenance",
    )
    jobs = {}
    for seed in b11.SEEDS:
        folder = args.root / archive.BASE / "eval" / "old" / str(seed)
        prior, proof = e.sealed(folder)
        verify(
            proof == record["old_jobs"][str(seed)]
            and prior["checkpoint"] == record["checkpoints"][str(seed)]
            and prior["archive"] == physical_sha
            and prior["sites"] == record["sites"],
            "old M48 provenance",
        )
        jobs[seed] = (folder, prior)
    args.output.mkdir(parents=True, exist_ok=False)
    source = scripts(SOURCES)
    builds = {}
    kernel = e.Kernel(b11.evaluate_days, "C3", builds)
    level, response, contexts, attempts, checks = [], [], [], [], []
    clocks = np.zeros((len(BINS), 6, 48), dtype=np.int64)
    maxima = {}
    private_peak = initial_resource["private_mib"]
    virtual_min = initial_resource["free_virtual_mib"]
    current = {}
    try:
        for i, site in enumerate(record["sites"]):
            payload = e.read_site(teacher_path, physical, i)
            case = data.case(site, 6)
            _, _, folder, row = data.paths[(site, 6)]
            proof = record["receipts"][site]
            ref = physical["receipts"][site]
            verify(
                proof["case"] == ref["case"] == row["case"] == case.origin["case"]
                and proof["report"] == ref["report"] == row["report"]
                and proof["reference"] == ref["reference"] == row["arms"],
                "B11 site receipt",
            )
            np.testing.assert_array_equal(case.days.end_clock, b11.CLOCK + 48 * np.arange(1, b11.DAYS + 1))
            np.testing.assert_array_equal(case.days.new_year, np.arange(b11.DAYS) % 365 == 0)
            np.testing.assert_array_equal(case.site.initial_roots, payload["reset"])
            np.testing.assert_array_equal(case.days.air.swdown, payload["swdown"])
            tickets = {}
            for seed, (location, prior) in jobs.items():
                ticket = read_json(location / site / "site.json", prior["receipts"][site])
                verify(
                    ticket["case"] == row["case"]
                    and ticket["teacher"] == row["report"]
                    and ticket["reference"] == row["arms"],
                    "old receipt",
                )
                tickets[seed] = ticket["conditions"]["free"]
            bases = {}
            for a, arm in enumerate(b11.ARMS):
                current = dict(site=site, arm=arm)
                params, z = shared_data.reference(folder, row, case, arm)
                arm_proof = proof["arms"][arm]
                np.testing.assert_array_equal(params, arm_proof["params"])
                np.testing.assert_array_equal(z["clock"], case.days.end_clock)
                sample = shared_data.fit.sample(case.site, case.state, case.days, z)
                plant, air, tide, h, q = b11.physical_inputs(case, z, sample, payload, a)
                qair = np.asarray(sample.qair)
                np.testing.assert_array_equal(
                    slice_field(selected, "shared", "target_dq", (i, a)),
                    (np.asarray(sample.target.qsurf) - qair) * 1000.0,
                )
                teacher, timing = evaluate(kernel, case, plant, air, tide, h, q)
                control = b11.c3_compare(z, teacher)
                verify(
                    control["pass_all"] and control["physical"]["above"] == arm_proof["control"]["physical"]["above"],
                    "original C3 label control",
                )
                checks.append(
                    dict(
                        site=site,
                        arm=arm,
                        seed=None,
                        combo="TT",
                        gpp_max_abs=control["gpp_max_abs"],
                        gs_max_abs=control["gs_max_abs"],
                        atan_max_abs=control["transformed_max_abs"],
                        active_mismatch=control["active_mismatch"],
                        active_step_mask_checked=True,
                        cpu_s=timing["cpu_s"],
                        wall_s=timing["wall_s"],
                    )
                )
                truth = teacher._replace(gpp=z["gpp"], gsmean=z["gsmean"], assimilate=z["active"])
                cat = categories(truth.gsmean)
                contexts.extend(context_rows(dict(site=site, arm=arm), cat, truth, h, q, qair, air, plant))
                for k in range(len(BINS)):
                    clocks[k] += (cat == k).reshape(6, 365, 48).sum(axis=1)
                locations = {}
                for k in range(len(BINS)):
                    mask = cat == k
                    if not mask.any():
                        continue
                    idx = np.unravel_index(np.argmax(np.where(mask, abs(truth.gsmean), -1)), h.shape)
                    value = float(abs(truth.gsmean[idx]))
                    if k not in maxima or value > maxima[k]["gs_abs"]:
                        di, slot = idx
                        maxima[k] = dict(
                            bin=BINS[k],
                            site=site,
                            arm=arm,
                            day=int(di + 1),
                            slot=int(slot + 1),
                            clock=b11.CLOCK + int(di) * 48 + int(slot) + 1,
                            gs_abs=value,
                            physical_gs=float(truth.gsmean[idx]),
                            physical_gpp=float(truth.gpp[idx]),
                            physical_h=float(h[idx]),
                            physical_q_gkg=float(q[idx] * 1000),
                            physical_active=bool(truth.assimilate[idx]),
                        )
                        locations[k] = idx
                for seed in b11.SEEDS:
                    current.update(seed=seed)
                    entry = tickets[seed][arm]
                    seed_proof = arm_proof["seeds"][str(seed)]
                    verify(
                        entry["status"] == "ok" and entry["raw"]["sha"] == seed_proof["old"], "B11 old replay receipt"
                    )
                    report.validate_control(entry["checks"])
                    raw = report.checked_payload(
                        jobs[seed][0] / site, entry["raw"], e.site_target(payload, a), old=True
                    )
                    cached_h = slice_field(selected, str(seed), "h", (i, a))
                    np.testing.assert_array_equal(cached_h, raw["h"])
                    del raw
                    dq = slice_field(selected, str(seed), "dq", (i, a))
                    stored_gs = slice_field(selected, str(seed), "gs", (i, a))
                    hn = b11.inlet(case.state.fast.humrel, cached_h)
                    qn = b11.inlet(case.state.fast.qsurf, qair + dq / 1000.0)
                    candidate, candidate_time = evaluate(kernel, case, plant, air, tide, hn, qn)
                    cmp = check_candidate(candidate, stored_gs, seed_proof["gs"])
                    checks.append(
                        dict(
                            site=site,
                            arm=arm,
                            seed=seed,
                            combo="NN",
                            gpp_max_abs=None,
                            gs_max_abs=cmp["gs_max_abs"],
                            atan_max_abs=cmp["atan_max_abs"],
                            active_mismatch=0,
                            active_step_mask_checked=cmp["active_step_mask_checked"],
                            cpu_s=candidate_time["cpu_s"],
                            wall_s=candidate_time["wall_s"],
                        )
                    )
                    variants = {"TT": teacher, "NN": candidate}
                    entry_fields = {"TT": (h, q), "NN": (hn, qn), "TN": (h, qn), "NT": (hn, q)}
                    status = {"TT": "", "NN": ""}
                    for combo in ("TN", "NT"):
                        current.update(combo=combo)
                        try:
                            chosen, cross_time = evaluate(kernel, case, plant, air, tide, *entry_fields[combo])
                            np.testing.assert_array_equal(
                                chosen.assimilate, teacher.assimilate if combo == "TN" else candidate.assimilate
                            )
                            variants[combo] = chosen
                            status[combo] = ""
                            checks.append(
                                dict(
                                    site=site,
                                    arm=arm,
                                    seed=seed,
                                    combo=combo,
                                    gpp_max_abs=None,
                                    gs_max_abs=None,
                                    atan_max_abs=None,
                                    active_mismatch=0,
                                    active_step_mask_checked=True,
                                    cpu_s=cross_time["cpu_s"],
                                    wall_s=cross_time["wall_s"],
                                )
                            )
                        except (ValueError, AssertionError, FloatingPointError) as exc:
                            status[combo] = repr(exc)
                    for combo in COMBOS:
                        key = dict(site=site, arm=arm, seed=seed, combo=combo)
                        available = combo in variants
                        base_available = arm == "base" or combo in bases[seed][1]
                        attempts.append(
                            dict(
                                **key,
                                status="ok" if available else "failed",
                                reason=status[combo],
                                response_status="base"
                                if arm == "base"
                                else "ok"
                                if available and base_available
                                else "failed",
                            )
                        )
                        if not available:
                            continue
                        result = variants[combo]
                        xh, xq = entry_fields[combo]
                        level.extend(level_rows(key, cat, truth, result, xh, xq, h, q))
                        if arm != "base" and base_available:
                            response.extend(response_rows(key, truth, bases[seed][0], result, bases[seed][1][combo]))
                        for k, idx in locations.items():
                            maxima[k].update(
                                {
                                    f"{seed}_{combo}_gs": float(result.gsmean[idx]),
                                    f"{seed}_{combo}_gpp": float(result.gpp[idx]),
                                    f"{seed}_{combo}_active": bool(result.assimilate[idx]),
                                    f"{seed}_{combo}_h": float(xh[idx]),
                                    f"{seed}_{combo}_q_gkg": float(xq[idx] * 1000.0),
                                }
                            )
                    if arm == "base":
                        bases[seed] = (truth, variants)
                del z, sample, teacher, truth
                r = resource(proc)
                private_peak = max(private_peak, r["private_mib"])
                virtual_min = min(virtual_min, r["free_virtual_mib"])
                verify(r["free_virtual_mib"] >= 3072, "free virtual memory below 3 GiB")
            r = resource(proc)
            private_peak = max(private_peak, r["private_mib"])
            virtual_min = min(virtual_min, r["free_virtual_mib"])
            verify(r["free_virtual_mib"] >= 3072, "free virtual memory below 3 GiB")
            verify(process_time() - cpu < 0.9 * 3600 and proc.cpu_affinity() == [CPU], "local CPU budget")
            if i % 5 == 4 or i == 57:
                print("site", i + 1, site, round(process_time() - cpu, 2), r, flush=True)
        verify(len(attempts) == 58 * 5 * 2 * 4 and len(contexts) == 58 * 5 * 5, "denominators")
        verify(
            scripts(SOURCES) == source
            and sha(cache_path / "run.json") == digest
            and sha(teacher_path / "run.json") == physical_sha,
            "unchanged source and archive",
        )
        clock_rows = [
            dict(bin=BINS[k], year=1963 + y, slot=t + 1, count=int(clocks[k, y, t]))
            for k in range(5)
            for y in range(6)
            for t in range(48)
        ]
        receipts = {
            name: save(args.output / (name + ".tsv"), rows)
            for name, rows in (
                ("level_entries", level),
                ("response_entries", response),
                ("context_entries", contexts),
                ("attempts", attempts),
                ("checks", checks),
                ("level", reduce_rows(level, 5)),
                ("response", reduce_rows(response, 4)),
                ("context", reduce_context(contexts)),
                ("clock", clock_rows),
            )
        }
        write(args.output / "maxima.json", maxima)
        result = dict(
            **ids,
            runtime=ident,
            source=source,
            protocol=b11.PROTOCOL,
            cache=digest,
            archive=physical_sha,
            selected={f"{g}/{k}": v[1]["sha"] for (g, k), v in selected.items()},
            old_jobs=record["old_jobs"],
            builds=builds,
            files=receipts,
            maxima=sha(args.output / "maxima.json"),
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            peak_commit_mib=resource(proc)["peak_commit_mib"],
            private_peak_sampled_mib=private_peak,
            free_virtual_min_mib=virtual_min,
        )
        write(args.output / "run.json", result)
        write(
            args.output / "complete.json",
            dict(
                run=sha(args.output / "run.json"),
                attempts=len(attempts),
                failures=sum(x["status"] != "ok" for x in attempts),
            ),
        )
        print("complete", result["cpu_s"], result["peak_mib"], flush=True)
    except Exception as exc:
        write(
            args.output / "failure.json",
            dict(current=current, reason=repr(exc), resource=resource(proc), cpu_s=process_time() - cpu),
        )
        raise


if __name__ == "__main__":
    run(cli)
