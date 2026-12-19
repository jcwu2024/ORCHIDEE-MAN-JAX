"""Offline audit of the trusted local 109 hybrid runner and its year restart."""

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np

from .delivery_capture import SLOW, digest_state, verify

FIELDS = (
    "GPP",
    "NPP",
    "AGB",
    "BGB",
    "resp_maint",
    "resp_growth",
    "biomass",
    "co2_to_bm",
    "bm_to_litter",
    "turnover_daily",
)
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
PACKAGE = "b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361"
SITE = "109.0-103.0"
START_CLOCK = 718320
STEPS = 48
ATOL = 1e-8
RTOL = 1e-10


@cache
def file_sha(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    verify((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), ("changed while read", path))
    return digest


def checked(path, expected):
    verify(file_sha(path) == expected, ("SHA256", str(path)))
    return expected


def manifest(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        verify(digest == expected, ("manifest SHA256", str(path)))
    return json.loads(raw), digest


def scripts_match(record):
    return {name: file_sha(Path(__file__).with_name(name + ".py")) == sha for name, sha in record.items()}


def daily_rows(path, digest, count, clock, *, exact_schema=False):
    raw = path.read_bytes()
    verify(hashlib.sha256(raw).hexdigest() == digest, ("daily SHA256", str(path)))
    rows = [json.loads(line) for line in raw.splitlines()]
    verify(len(rows) == count, ("daily count", path, count))
    keys = set(FIELDS) | {"day", "clock"}
    for day, row in enumerate(rows, 1):
        verify(keys <= set(row) and (not exact_schema or set(row) == keys), ("daily schema", path, day))
        verify(type(row["day"]) is int and type(row["clock"]) is int, ("clock type", day))
        verify(row["day"] == day and row["clock"] == clock + STEPS * day, ("daily clock", path, day))
        verify(all(np.isfinite(row[key]) for key in FIELDS), ("nonfinite daily data", path, day))
    return rows


def numeric_metrics(a, b):
    a, b = np.asarray(a), np.asarray(b)
    verify(a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)), "shape or NaN mask")
    verify(np.isfinite(a[~np.isnan(a)]).all() and np.isfinite(b[~np.isnan(b)]).all(), "nonfinite values")
    mask = ~np.isnan(a)
    delta = np.where(mask, a.astype(np.float64) - b.astype(np.float64), 0.0)
    error = np.abs(delta)
    index = np.unravel_index(error.argmax(), error.shape) if error.size else ()
    exact = bool(np.array_equal(a, b, equal_nan=True))
    close = exact if a.dtype.kind in "iub" else bool(np.allclose(a, b, atol=ATOL, rtol=RTOL, equal_nan=True))
    return dict(
        count=int(a.size),
        exact_elements=int(np.count_nonzero((a == b) | ~mask)),
        exact=exact,
        identical_bytes=a.dtype == b.dtype and a.tobytes() == b.tobytes(),
        max_abs=float(error.max(initial=0.0)),
        sum_signed=float(delta.sum()),
        max_index=[int(i) for i in index],
        close=close,
    )


def compare_daily(actual, reference):
    verify(len(actual) >= len(reference) > 0, "comparison interval")
    actual = actual[: len(reference)]
    verify(
        all((a["day"], a["clock"]) == (b["day"], b["clock"]) for a, b in zip(actual, reference, strict=True)),
        "daily comparison clock",
    )
    result = {}
    for key in FIELDS:
        a, b = (np.asarray([row[key] for row in table]) for table in (actual, reference))
        values = numeric_metrics(a, b)
        values["worst_day"] = values.pop("max_index")[0] + 1
        values.update(endpoint_diff=float(a[-1] - b[-1]), reference_sum=float(b.sum()), candidate_sum=float(a.sum()))
        result[key] = values
    return dict(days=len(reference), metrics=result, all_close=all(x["close"] for x in result.values()))


def clock_info(packet):
    from jax_orchidee.driver.source_clock import validate_source_clock_packet_cursor

    c = packet.source_clock_runtime
    verify(validate_source_clock_packet_cursor(packet) is c, "missing packet clock")
    return dict(
        tstep=int(packet.tstep),
        last_applied_istp=int(c.last_applied_istp),
        anchor_local_tstep=int(c.anchor_local_tstep),
        anchor_source_istp=int(c.anchor_source_istp),
        binding=json.loads(c.binding.to_json()),
        binding_key=c.binding_key,
    )


def compare_packets(actual, reference):
    """Compare by component and field, without depending on pickle or insertion order."""
    import jax

    left, right = actual.fields_by_component, reference.fields_by_component
    missing, mismatched, fields = [], [], {}
    named_fields = 0
    common = sorted(left.keys() & right.keys())
    for c in sorted(left.keys() ^ right.keys()):
        missing.append(c)
    for c in common:
        for k in sorted(left[c].keys() ^ right[c].keys()):
            missing.append(f"{c}/{k}")
        for k in sorted(left[c].keys() & right[c].keys()):
            name = f"{c}/{k}"
            named_fields += 1
            a_leaves, a_tree = jax.tree_util.tree_flatten_with_path(left[c][k])
            b_leaves, b_tree = jax.tree_util.tree_flatten_with_path(right[c][k])
            if a_tree != b_tree:
                mismatched.append(dict(field=name, candidate_tree=str(a_tree), reference_tree=str(b_tree)))
                continue
            for (a_path, a_leaf), (b_path, b_leaf) in zip(a_leaves, b_leaves, strict=True):
                verify(a_path == b_path, "structured packet leaf path")
                leaf = name + jax.tree_util.keystr(a_path)
                a, b = np.asarray(a_leaf), np.asarray(b_leaf)
                if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(np.isnan(a), np.isnan(b)):
                    mismatched.append(
                        dict(
                            field=leaf,
                            candidate_shape=list(a.shape),
                            reference_shape=list(b.shape),
                            candidate_dtype=str(a.dtype),
                            reference_dtype=str(b.dtype),
                        )
                    )
                    continue
                fields[leaf] = dict(shape=list(a.shape), dtype=str(a.dtype), **numeric_metrics(a, b))
    clock_left, clock_right = clock_info(actual), clock_info(reference)
    cursor_equal = all(
        clock_left[k] == clock_right[k]
        for k in ("tstep", "last_applied_istp", "anchor_local_tstep", "anchor_source_istp")
    )
    binding_equal_without_id = {k: v for k, v in clock_left["binding"].items() if k != "run_id"} == {
        k: v for k, v in clock_right["binding"].items() if k != "run_id"
    }
    provenance = actual.provenance_by_component == reference.provenance_by_component
    close = all(row["close"] for row in fields.values())
    exact = sum(row["exact"] for row in fields.values())
    return dict(
        components=len(common),
        named_fields=named_fields,
        compared_fields=len(fields),
        exact_fields=exact,
        differing_fields=len(fields) - exact,
        identical_bytes_fields=sum(row["identical_bytes"] for row in fields.values()),
        missing=missing,
        mismatched=mismatched,
        outside_tolerance=[name for name, row in fields.items() if not row["close"]],
        clock_equal=clock_left == clock_right,
        clock_candidate=clock_left,
        clock_reference=clock_right,
        cursor_equal=cursor_equal,
        binding_equal_without_id=binding_equal_without_id,
        provenance_equal=provenance,
        all_numeric_fields_close=not missing and not mismatched and close,
        full_close=not missing and not mismatched and close and clock_left == clock_right and provenance,
        fields=fields,
    )


def declared_run_identity(root, folder, year, packet, predecessor):
    """Reproduce the run_id recipe in source_clock.py:639–646 for a native run."""
    from jax_orchidee.driver.domain import forcing_file_for_year, load_case_config
    from jax_orchidee.driver.init import parse_run_def

    config = root / "configs/orchidee_man_250919.yaml"
    deck = (folder / "used_run.def").resolve()
    values = parse_run_def(deck)
    upper = {k.upper(): str(v).strip() for k, v in values.items()}
    verify(
        all(upper[k] == "NONE" for k in ("RESTART_FILEIN", "SECHIBA_RESTART_IN", "STOMATE_RESTART_FILEIN")),
        "memory-only run identity",
    )
    forcing = forcing_file_for_year(load_case_config(config), year)
    inputs = [str(config.resolve()), str(deck), str(forcing), None, sorted(values.items())]
    prev = predecessor.source_clock_runtime
    memory_inputs = [*inputs, [prev.binding.binding_key, int(prev.last_applied_istp)]]
    candidates = {
        name: "declared-input-" + hashlib.sha256(json.dumps(items).encode()).hexdigest()
        for name, items in (("prepared", inputs), ("memory_rebound", memory_inputs))
    }
    actual = packet.source_clock_runtime.binding.run_id
    verify(actual in candidates.values(), ("native declared-run identity", folder, actual, candidates))
    return dict(
        actual=actual,
        route=next(k for k, v in candidates.items() if v == actual),
        candidates=candidates,
        deck=str(deck),
    )


def annual_water_endpoint(path, packet):
    """Available final half-hour readouts of the physical capture, not its full packet."""
    h = packet.fields_by_component["hydrol_previous_step_state"]
    t = packet.fields_by_component["thermosoil_previous_step_state"]
    e = packet.fields_by_component["enerbil_previous_step_state"]
    actual = dict(
        final_mc=h["mc"][0, :, 3],
        liquid=h["mcl"][0, :, 3],
        roots=h["nroot"][0, 13],
        uptake=h["us"][0, 13, 3],
        store=h["qsintveg"][0, 13],
        end_humrel=h["humrel"][0, 13],
        limit_out=np.asarray(h["evap_bare_lim"]).reshape(()),
        ptn=t["ptn"][0],
        stempdiag=t["stempdiag"][0],
        soilflx=np.asarray(t["soilflx"]).reshape(()),
        soilcap=np.asarray(e["soilcap"]).reshape(()),
        end_q=np.asarray(e["qsurf"]).reshape(()),
    )
    with np.load(path, allow_pickle=False) as frames:
        metrics = {name: numeric_metrics(value, frames[name][-1, -1]) for name, value in actual.items()}
        # orchestration.py:6950 reads previous-step temp_sol for the STOMATE entry.
        # The saved ENERBIL packet (3818) has already copied the new temperature.
        unavailable = dict(
            surface_temp=dict(
                captured_inlet_k=float(frames["surface_temp"][-1, -1]),
                saved_outlet_k=float(np.asarray(e["temp_sol"]).reshape(())),
                reasons="capture is previous-step temperature; packet is next-step temperature",
            )
        )
        return dict(metrics=metrics, not_comparable=unavailable)


def source_packet(raw, year, clock, digest=None):
    from jax_orchidee.driver.orchestration import driver_year_handoff_state_gaps

    packet = pickle.loads(raw)  # Caller verifies a trusted local source digest first.
    if isinstance(packet, dict):
        verify(packet["landpoint_id"] == SITE and packet["end_year"] == year - 1, "initial archive site/year")
        packet = packet["state"]
    info = clock_info(packet)
    verify(info["last_applied_istp"] == clock, "packet clock")
    verify(not driver_year_handoff_state_gaps(packet), "packet handoff missing fields")
    actual = digest_state(packet)
    if digest is not None:
        verify(actual == digest, "packet field digest")
    return packet, actual, info


def load_bundle(root, folder, ident):
    meta, sha = manifest(folder / "manifest.json")
    origin, origin_sha = manifest(folder / "origin.json")
    start = meta["start"]
    verify(meta["format"] == 1 and meta["site_code"] == "109" and start["site"] == SITE, "bundle site")
    verify(start["year"] == 2002 and start["initial_clock"] == START_CLOCK, "bundle clock")
    verify(
        meta["package"] == ident["source_sha256"] == PACKAGE and meta["physics"] == origin["physics"] == PHYSICS,
        "bundle physical identity",
    )
    checked(root / "configs/orchidee_man_250919.yaml", meta["config"])
    checked(folder / "start.pkl", start["checkpoint_sha256"])
    checked(folder / "used_run.def", meta["deck"])
    original = root / "outputs/e8-17080612/results" / SITE / "compiled_checkpoints/paper_driver_2001_year_end_state.pkl"
    force = root / "data/forcing/cruncep_twodeg_2002.nc"
    receipt = root / "outputs/research/monthly_coarse_graining/threshold_20261218/control"
    for path, value in ((original, origin["restart"]), (force, origin["forcing"]), (receipt, origin["receipt"])):
        verify(path.resolve() == Path(value).resolve(), ("origin path", path))
    checked(original, start["checkpoint_sha256"])
    checked(force, start["forcing_sha256"])
    threshold, threshold_sha = manifest(receipt / "run.json")
    verify(
        threshold["checkpoint"] == start["checkpoint_sha256"] and threshold["forcing"] == start["forcing_sha256"],
        "threshold origin",
    )
    verify(
        threshold["parameters"] == start["parameter_readback"] and threshold["deck_sha256"] == meta["deck"],
        "threshold deck",
    )
    checked(receipt / "used_run.def", meta["deck"])
    checked(receipt / "days.jsonl", threshold["ledger"])
    verify(threshold["runtime"]["source_sha256"] == PACKAGE, "threshold source")
    fit_evidence = None
    if meta["mode"] == "feedback":
        verify(meta["name"] == "feedback_17_C" and meta["seed"] == 17, "selected fit")
        fit = root / "outputs/research/monthly_coarse_graining/horizon_20261219/matched/feedback"
        verify(Path(origin["fit"]).resolve() == fit.resolve(), "fit path")
        record, fit_sha = manifest(fit / "run.json", origin["fit_sha256"])
        trial = record["trials"][meta["name"]]
        verify(
            record["physics"] == PHYSICS
            and record["arm"] == "feedback"
            and trial["seed"] == 17
            and trial["group"] == "C",
            "fit identity",
        )
        verify(
            not trial["failed_at"] and trial["updates"] == record["updates"] > 0 and trial["final"] == meta["weights"],
            "fit completion",
        )
        checked(fit / (meta["name"] + ".npz"), meta["weights"])
        checked(folder / "weights.npz", meta["weights"])
        fit_evidence = dict(path=str(fit), run_sha256=fit_sha, final=trial["final"], updates=trial["updates"])
    else:
        verify(
            meta["mode"] == meta["name"] == "control"
            and "weights" not in meta
            and not (folder / "weights.npz").exists(),
            "control inputs",
        )
    packet, state_hash, clock = source_packet((folder / "start.pkl").read_bytes(), 2002, START_CLOCK)
    verify(clock["tstep"] == 365 * STEPS - 1, "bundle local clock")
    verify(file_sha(Path(__file__).with_name("hybrid_inputs.py")) == origin["exporter"], "exporter source")
    return (
        meta,
        packet,
        dict(
            path=str(folder),
            manifest=sha,
            origin=origin_sha,
            threshold=threshold_sha,
            exporter=origin["exporter"],
            fit=fit_evidence,
            state=state_hash,
            clock=clock,
            command=origin["command"],
        ),
    )


def closure(rows, previous_carbon):
    a = {k: np.asarray([row[k] for row in rows]) for k in FIELDS}
    npp = a["GPP"] - a["resp_maint"] - a["resp_growth"] - a["NPP"]
    old = np.r_[previous_carbon, a["biomass"][:-1]]
    live = a["biomass"] - old - a["co2_to_bm"] + a["bm_to_litter"] + a["turnover_daily"] - a["NPP"]
    return dict(npp_gC=float(np.abs(npp).max()), live_gC=float(np.abs(live).max()))


def load_roll(root, folder, bundle, init_packet, init_sha, years, block):
    from jax_orchidee.driver.domain import read_annual_co2

    meta, run_sha = manifest(folder / "run.json")
    contract = meta["contract"]
    verify(meta["manifest"] == bundle and contract["physics"] == meta["physics"] == PHYSICS, "runner contract")
    verify(contract["bundle"] == init_sha["manifest"] and contract["vcmax_scale"] == 1.0, "runner bundle/scale")
    verify(
        meta["runtime"]["source_sha256"] == PACKAGE and meta["runtime"]["x64"] and meta["runtime"]["backend"] == "cpu",
        "runner runtime",
    )
    match = scripts_match(contract["scripts"])
    verify(all(match.values()), ("runner script identity", [k for k, good in match.items() if not good]))
    verify(meta["block"] == block and set(meta["years"]) == {str(y) for y, _, _ in years}, "runner year ledger")
    predecessor = init_packet
    predecessor_state = digest_state(predecessor)
    evidence, rows_by_year, packets = {}, {}, {}
    for year, days, previous_sha in years:
        path = folder / str(year)
        record, year_sha = manifest(path / "year.json", meta["years"][str(year)])
        clock = START_CLOCK + (year - 2002) * 365 * STEPS
        verify(record["contract"] == contract and record["year"] == year and record["days"] == days, "year contract")
        verify(
            record["initial_clock"] == int(predecessor.source_clock_runtime.last_applied_istp) == clock,
            "year predecessor clock",
        )
        verify(record["last_clock"] == clock + STEPS * days, "year final clock")
        verify(
            record["previous_sha256"] == previous_sha and record["start_state"] == predecessor_state,
            "year predecessor identity",
        )
        verify(
            record["parameters"] == bundle["start"]["parameter_readback"] and record["deck_sha256"] == bundle["deck"],
            "year parameters",
        )
        checked(path / "used_run.def", bundle["deck"])
        forcing = root / f"data/forcing/cruncep_twodeg_{year}.nc"
        verify(Path(record["forcing_path"]).resolve() == forcing.resolve(), "year forcing path")
        checked(forcing, record["forcing_sha256"])
        verify(record["co2"] == read_annual_co2(root / "configs/orchidee_man_250919.yaml", year), "year CO2")
        if year == 2002:
            verify(record["forcing_sha256"] == bundle["start"]["forcing_sha256"], "initial forcing")
        rows = daily_rows(path / "days.jsonl", record["daily_sha256"], days, clock, exact_schema=True)
        carbon = float(np.asarray(predecessor.fields_by_component[SLOW]["biomass"])[0, 13].sum())
        verify(record["previous_carbon"] == carbon, "prior biomass")
        gaps = closure(rows, carbon)
        verify(max(gaps.values()) < ATOL and gaps == record["closure"], "independent carbon closure")
        checked(path / "final.pkl", record["restart_sha256"])
        packet, state_hash, packet_clock = source_packet(
            (path / "final.pkl").read_bytes(), year, record["last_clock"], record["last_state"]
        )
        verify(packet_clock["tstep"] == days * STEPS - 1, "final local counter")
        verify(
            float(np.asarray(packet.fields_by_component[SLOW]["biomass"])[0, 13].sum()) == rows[-1]["biomass"],
            "final biomass",
        )
        timings = {k: record[k] for k in ("prepare", "first_day", "wall_s", "cpu_s")}
        if block:
            timings.update({k: record[k] for k in ("admit", "transfer", "build", "calls")})
            offset = 1
            for call in record["calls"]:
                offset += call["days"]
                verify(call["through"] == offset and 1 <= call["days"] <= block, "block clock")
            verify(
                offset == days and set(record["build"]) == {str(x["days"]) for x in record["calls"]}, "block schedule"
            )
        elif days > 1:
            verify(len(record["native"]) == days - 1, "native schedule")
            timings["native"] = record["native"]
        evidence[str(year)] = dict(
            manifest=year_sha,
            **{
                k: record[k]
                for k in (
                    "previous_sha256",
                    "start_state",
                    "first_state",
                    "last_state",
                    "daily_sha256",
                    "restart_sha256",
                    "forcing_sha256",
                    "co2",
                    "first_forcing",
                    "sums",
                    "endpoint",
                    "gpp_zeros",
                )
            },
            clock=packet_clock,
            closure=gaps,
            timings=timings,
        )
        rows_by_year[year], packets[year] = rows, packet
        predecessor, predecessor_state = packet, state_hash
    return (
        dict(
            path=str(folder),
            manifest=run_sha,
            command=meta["command"],
            physics=meta["physics"],
            scripts=contract["scripts"],
            script_matches=match,
            environment=meta["environment"],
            cpu=meta["cpu"],
            block=block,
            runtime=meta["runtime"],
            timing={k: meta[k] for k in ("wall_s", "cpu_s", "peak_mib")},
            years=evidence,
        ),
        rows_by_year,
        packets,
    )


def reference_rows(folder, bundle, days, frame_name, *, run_sha=None):
    info, sha = manifest(folder / "run.json", run_sha)
    start = bundle["start"]
    for a, b in (
        ("site", "site"),
        ("year", "year"),
        ("initial_clock", "initial_clock"),
        ("checkpoint_sha256", "checkpoint_sha256"),
        ("forcing_sha256", "forcing_sha256"),
        ("parameters", "parameter_readback"),
    ):
        verify(info[a] == start[b], ("reference identity", a))
    verify(
        info["days"] == days and info["physics"] == PHYSICS and info["runtime"]["source_sha256"] == PACKAGE,
        "reference runtime",
    )
    verify(info["runtime"]["x64"] and info["runtime"]["backend"] == "cpu", "reference precision")
    verify(info["deck_sha256"] == bundle["deck"], "reference deck")
    checked(folder / "used_run.def", info["deck_sha256"])
    checked(folder / frame_name, info["frames"])
    rows = daily_rows(folder / "days.jsonl", info["daily"], days, START_CLOCK)
    with np.load(folder / frame_name, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["istp"].ravel(), START_CLOCK + np.arange(1, STEPS * days + 1))
    return (
        info,
        rows,
        dict(
            path=str(folder),
            manifest=sha,
            daily=info["daily"],
            frames=info["frames"],
            deck=info["deck_sha256"],
            cpu=info["cpu"],
            timing={k: info[k] for k in ("wall_s", "cpu_s", "peak_mib")},
        ),
    )


def run(root, output):
    import jax
    import psutil

    import jax_orchidee
    from jax_orchidee.runners.run_identity import runtime_identity

    started = perf_counter()
    ident = runtime_identity()
    proc = psutil.Process()
    checkout = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()).resolve()
    verify(
        Path(jax_orchidee.__file__).resolve().parents[1] == checkout and "ORCJAX" in Path(sys.executable).parts,
        "audit checkout/environment",
    )
    verify(
        ident["source_sha256"] == PACKAGE
        and ident["backend"] == "cpu"
        and ident["x64"]
        and proc.cpu_affinity() == [16],
        "audit runtime",
    )
    base = root / "outputs/research/monthly_coarse_graining"
    roll = base / "roll_20261219"
    control, control_start, control_bundle = load_bundle(root, roll / "bundles/109-control", ident)
    feedback, feedback_start, feedback_bundle = load_bundle(root, roll / "bundles/109-feedback_17_C", ident)
    verify(
        control_bundle["state"] == feedback_bundle["state"] and control_bundle["clock"] == feedback_bundle["clock"],
        "same initial restart",
    )
    control_info, control_rows, control_packets = load_roll(
        root,
        roll / "B28-109-control",
        control,
        control_start,
        control_bundle,
        [(2002, 365, control["start"]["checkpoint_sha256"])],
        28,
    )
    fb_folder = roll / "B28-109-feedback_17_C-v2"
    fb_2002, _ = manifest(fb_folder / "2002/year.json")
    feedback_info, feedback_rows, packets = load_roll(
        root,
        fb_folder,
        feedback,
        feedback_start,
        feedback_bundle,
        [(2002, 365, feedback["start"]["checkpoint_sha256"]), (2003, 29, fb_2002["restart_sha256"])],
        28,
    )
    resume_info, resume_rows, resume_packets = load_roll(
        root,
        roll / "native-109-feedback_17_C-resume",
        feedback,
        packets[2002],
        feedback_bundle,
        [(2003, 29, fb_2002["restart_sha256"])],
        0,
    )
    annual, annual_daily, annual_info = reference_rows(
        base / "annual_horizon_20261219/109-boundary", control, 365, "stages.npz"
    )
    verify(annual["matched_fields"] == 42 and not annual["readout_differences"], "annual original capture")
    raw_control = Path(annual["control"]) / "days.jsonl"
    original_control = daily_rows(raw_control, annual["ledger"], 365, START_CLOCK)
    verify(
        all(
            a == {k: v for k, v in b.items() if k != "mask"}
            for a, b in zip(annual_daily, original_control, strict=True)
        ),
        "annual original daily readout",
    )
    batch_path = base / "coupled_horizon_20261219/verified/109-feedback"
    batch, batch_sha = manifest(batch_path / "batch.json")
    plan_path = base / "coupled_horizon_20261219/verified/feedback_plan.json"
    verify(Path(batch["plan"]).resolve() == plan_path.resolve(), "reference plan path")
    plan, plan_sha = manifest(plan_path, batch["contract"]["plan_sha256"])
    trial = batch["trials"][feedback["name"]]
    verify(trial["status"] == "complete" and trial["directory"] == feedback["name"], "reference batch status")
    verify(
        batch["contract"]["site"] == "109"
        and batch["contract"]["days"] == 101
        and batch["contract"]["mode"] == "feedback"
        and batch["contract"]["source_sha256"] == PACKAGE,
        "reference batch contract",
    )
    selected = next(t for t in plan["trials"] if t["name"] == feedback["name"])
    verify(
        selected["weights_sha"] == feedback["weights"] and plan["fit_sha256"] == feedback_bundle["fit"]["run_sha256"],
        "reference fitted weights",
    )
    coupled, coupled_daily, coupled_info = reference_rows(
        batch_path / trial["directory"], feedback, 101, "coupled.npz", run_sha=trial["manifest"]
    )
    verify(
        coupled["mode"] == "feedback"
        and coupled["weights_sha"] == feedback["weights"]
        and coupled["seed"] == feedback["seed"]
        and not coupled["fresh"],
        "reference trained decoder",
    )
    verify(
        coupled["vcmax_scale"] == 1.0
        and coupled["rain"] == [1.0, 1, 1]
        and all(scripts_match(coupled["scripts"]).values()),
        "reference settings",
    )
    bc = feedback_info["years"]["2003"]
    nc = resume_info["years"]["2003"]
    resume_command = resume_info["command"]
    verify(
        Path(resume_command[resume_command.index("--resume") + 1]).resolve() == (fb_folder / "2002").resolve(),
        "explicit resume source",
    )
    for k in ("previous_sha256", "start_state", "first_state", "forcing_sha256", "co2", "first_forcing"):
        verify(bc[k] == nc[k], ("restart comparison", k))
    verify(control_info["years"]["2002"]["first_state"] == annual_daily[0]["state_sha256"], "control day one state")
    verify(feedback_info["years"]["2002"]["first_state"] == coupled_daily[0]["state_sha256"], "feedback day one state")
    comparisons = dict(
        control=compare_daily(control_rows[2002], annual_daily),
        feedback=compare_daily(feedback_rows[2002], coupled_daily),
        resume=compare_daily(feedback_rows[2003], resume_rows[2003]),
        resume_packets=compare_packets(packets[2003], resume_packets[2003]),
        control_annual_water_endpoint=annual_water_endpoint(
            base / "annual_horizon_20261219/109-boundary/stages.npz", control_packets[2002]
        ),
    )
    restart = comparisons["resume_packets"]
    restart["declared_run_id"] = dict(
        candidate=declared_run_identity(root, fb_folder / "2003", 2003, packets[2003], packets[2002]),
        reference=declared_run_identity(
            root, roll / "native-109-feedback_17_C-resume/2003", 2003, resume_packets[2003], packets[2002]
        ),
    )
    old_folder = roll / "B28-109-feedback_17_C"
    old, old_sha = manifest(old_folder / "run.json")
    verify(
        not old["years"] and not any(old_folder.glob("*/final.pkl")) and not any(old_folder.glob("*/days.jsonl")),
        "prior incomplete attempt",
    )
    result = dict(
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        jax=jax.__version__,
        cpu=proc.cpu_affinity(),
        code=file_sha(Path(__file__)),
        checkout_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        runtime=ident,
        environment={
            k: os.getenv(k) for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        tolerances=dict(atol=ATOL, rtol=RTOL),
        bundles=dict(control=control_bundle, feedback=feedback_bundle),
        roll=dict(control=control_info, feedback=feedback_info, resume=resume_info),
        references=dict(annual=annual_info, coupled=dict(coupled_info, batch_sha=batch_sha, plan_sha=plan_sha)),
        comparisons=comparisons,
        incomplete=dict(
            path=str(old_folder),
            manifest=old_sha,
            years=old["years"],
            command=old["command"],
            scripts=old["contract"]["scripts"],
            reason="no completed year ledger or restart",
        ),
        audit_wall_s=perf_counter() - started,
        audit_peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import psutil

    os.environ.update(
        PJRT_NPROC="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    psutil.Process().cpu_affinity([16])
    report = run(args.root, args.output)
    print(
        json.dumps(
            {
                "audit_peak_mib": report["audit_peak_mib"],
                "daily": {k: report["comparisons"][k]["all_close"] for k in ("control", "feedback", "resume")},
                "restart_fields": report["comparisons"]["resume_packets"]["compared_fields"],
                "restart_close": report["comparisons"]["resume_packets"]["full_close"],
            },
            indent=2,
        )
    )
