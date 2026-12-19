"""Re-run a fixed confirmation case to 2010 from its original 1962 end state.

Two public paths receive the same numerical case and physical coordinates.
Labels are used for checking the first six years, never to overwrite state.
Independent station/arm receipts allow separately timed batches.
"""

import argparse
import os
import traceback
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import compact_run, confirm_inverse, confirm_summary, forward_inputs, rooted_assess, shared_inverse
from .compact_audit import check_file, npz, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .shared_data import Case

PLAN = Path(__file__).with_name("FORWARD_PROTOCOL.md")
PLAN_SHA = "a0b454be4935356c3695b8c8bdcec3f31ac2cfc84f2a7b66a2addbf33432d878"
LABEL_SHA = "c24f4aae8e3a00a3d6e9e86f24170c52ee311b4bbcfbf1152a0fa8b1919dd346"
N = forward_inputs.DAYS
CLOCK = forward_inputs.CLOCK + 48 * np.arange(1, N + 1)
SOURCES = tuple(
    dict.fromkeys(
        forward_inputs.SOURCES
        + confirm_inverse.SOURCES
        + confirm_summary.SOURCES
        + rooted_assess.Rooted.sources
        + ("forward_run",)
    )
)
ARMS = ("base", "truth", "main", "metric")
FITTED = ARMS[2:]
KINDS = ("reference", *FITTED)


def design(index):
    if not 0 <= index < 16:
        raise ValueError("fixed confirmation site index")
    name = f"mix{index % 4 + 1}"
    return name, name + "-noise1"


def choose_slots(slots):
    if not slots or list(slots) != sorted(set(slots)) or min(slots) < 1 or max(slots) > 16:
        raise ValueError("ordered unique slots from 1 to 16")
    return [v - 1 for v in slots]


def context(args, kind):
    verify(kind in KINDS and sha(PLAN) == PLAN_SHA, "forward protocol changed")
    if kind in FITTED:
        estimate, digest = confirm_summary.read_run(args, args.panel.parent / kind, kind)
        contract = estimate["contract"]
    else:
        estimate, digest = None, None
        controls = SimpleNamespace(**{**vars(args), "kind": "main"})
        contract = confirm_inverse.contract(controls, forward_inputs.PHYSICS)
    verify(
        contract["selection"] == forward_inputs.SELECTION
        and contract["inputs"] == forward_inputs.INPUTS
        and contract["labels"] == LABEL_SHA
        and contract["candidate"]["backend"] == "rooted"
        and contract["candidate"]["fit"]["step"] == 730
        and len(contract["roster"]["rows"]) == 16,
        "frozen confirmation cohort",
    )
    proof = dict(
        protocol=PLAN_SHA,
        physics=forward_inputs.PHYSICS,
        selection=contract["selection"],
        inputs=contract["inputs"],
        labels=contract["labels"],
        fit=contract["candidate"]["fit"],
        freeze=contract["freeze"],
        metric=contract["metric"],
        kind=kind,
        inverse=digest,
        source=scripts(SOURCES),
    )
    return contract, estimate, proof


def trial_packet(contract, estimate, index, arm):
    """Take the predeclared original, controlled or returned multipliers, with no refitting."""
    mixed, tag = design(index)
    row = contract["roster"]["rows"][index]
    code = row["site"]
    trial = contract["trials"][code]
    verify(arm in ARMS, "unknown forward arm")
    if row["status"] != "admitted":
        return dict(unavailable="six_year_" + row["status"], reason=row["reason"])
    channel = "base" if arm == "base" else mixed
    expected = trial["multipliers"][channel]
    if arm not in FITTED:
        return dict(channel=channel, q=expected, archive=row["arms"][channel])
    verify(estimate is not None and contract["method"] == arm, "wrong confirmation estimator")
    source = estimate["sites"][code]
    result = source["results"][tag]
    if result["status"] != "ok":
        return dict(unavailable="inverse_failed", reason=result["reason"])
    q = np.asarray(result["diagnostics"]["q"])
    verify(
        q.shape == (4,) and np.all(q >= confirm_inverse.inv.LOWER) and np.all(q <= confirm_inverse.inv.UPPER),
        "estimated bounds",
    )
    verify(
        source["case"] == row["case"]
        and result["arm"] == mixed
        and result["noise"] == 1
        and result["seed"] == trial["seeds"][mixed]
        and result["expected"] == expected,
        "estimated target changed",
    )
    np.testing.assert_array_equal(q * np.asarray(source["baseline"]), result["physical_parameters"])
    return dict(
        channel=channel, tag=tag, q=q.tolist(), parameters=result["physical_parameters"], archive=result["archive"]
    )


def reference(args, site, arm, packet):
    if arm in FITTED:
        path = args.panel.parent / arm / site / (packet["tag"] + ".npz")
        return confirm_summary.read_daily(
            path, packet["archive"], replay=dict(physical_parameters=packet["parameters"], multipliers=packet["q"])
        )
    path = args.panel / "labels" / site / (packet["channel"] + ".npz")
    return confirm_summary.read_daily(path, packet["archive"])


def prefix(observations, checked):
    verify(
        checked.shape == (2190, 6) and observations.shape == (N, 6) and np.isfinite(observations).all(),
        "finite physical interval",
    )
    a = observations[:2190]
    np.testing.assert_allclose(a, checked, atol=1e-8, rtol=0.0)
    np.testing.assert_array_equal(a[:, 0] == 0.0, checked[:, 0] == 0.0)
    return dict(days=len(a), max_abs=np.max(abs(a - checked), axis=0).tolist(), zeros=int((a[:, 0] == 0.0).sum()))


def case_data(args, record, ident):
    folder = args.inputs / "cases" / record["site"]
    (site, column, params, days, weights, normal), origin, met = package.load(folder, ident, forward_inputs.PHYSICS)
    verify(
        weights is None
        and normal is None
        and origin["mode"] == "control"
        and origin["case"] == record["case"]
        and origin["bundle"]["site_code"] == record["site"]
        and origin["initial"] == record["initial"]
        and origin["forcing"] == record["atmosphere"]
        and origin["weather"] == record["weather"]
        and [s["year"] for s in met["years"]] == list(forward_inputs.YEARS),
        "physical case identity",
    )
    verify(int(column.clock) == forward_inputs.CLOCK, "start state")
    np.testing.assert_array_equal(params, record["parameters"])
    np.testing.assert_array_equal(site.arjv, record["arjv"])
    np.testing.assert_array_equal(days.end_clock, CLOCK)
    return Case(site, column, params, days, origin)


def public_physics(args, site, output, case, packet, params, observations):
    opts = SimpleNamespace(
        root=args.root,
        cache=args.cache,
        cpu=args.cpu,
        case=args.inputs / "cases" / site,
        days=N,
        scale=packet["q"],
        output=output,
        repeats=1,
        learned=False,
        resume=None,
    )
    compact_run.run(opts)
    metadata = read_json(output / "run.json")
    verify(
        metadata["days"] == N
        and metadata["offset"] == 0
        and metadata["origin"] == case.origin
        and metadata["last_clock"] == forward_inputs.LAST_CLOCK
        and metadata["contract"]["mode"] == "control",
        "public physical trajectory",
    )
    np.testing.assert_array_equal(metadata["multipliers"], packet["q"])
    np.testing.assert_array_equal([metadata["contract"]["parameters"][k] for k in compact_run.PARAMS], params)
    fields = npz(output / "daily.npz", metadata["daily"])
    np.testing.assert_array_equal(fields["clock"], CLOCK)
    check_file(output / "final.npz", metadata["final"])
    return dict(
        report=sha(output / "run.json"),
        daily=metadata["daily"],
        final=metadata["final"],
        prefix=prefix(fields["obs"], observations),
        closure=metadata["closure"],
        sample=metadata["samples"][0],
        build=metadata["build"],
    )


def public_hybrid(predictor, output, case, params):
    end, fields, audit = predictor(case, params)
    np.testing.assert_array_equal(fields["clock"], CLOCK)
    verify(int(end.clock) == forward_inputs.LAST_CLOCK and audit["segments"] == 16, "hybrid continuity")
    output.mkdir(exist_ok=False)
    return dict(
        audit=audit,
        sample=audit["samples"][0],
        closure=audit["closure"],
        daily=package.save_npz(output / "daily.npz", fields),
        final=package.save_npz(output / "final.npz", package.flatten(dict(column=end))),
    )


def launch(proc, fn, *values):
    from jax.experimental.checkify import JaxRuntimeError

    t, c = perf_counter(), process_time()
    try:
        row = dict(status="ok", **fn(*values))
    except (JaxRuntimeError, ValueError, AssertionError, FloatingPointError) as exc:
        row = dict(status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    row.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    return row


def bind(proof, index, site, arm, receipt, receipt_sha, packet):
    return dict(
        **proof,
        index=index,
        slot=index + 1,
        site=site,
        arm=arm,
        receipt=receipt_sha,
        long_case=receipt.get("case"),
        short_case=receipt["parent_case"],
        packet=packet,
    )


def sealed(folder, contract):
    digest = read_json(folder / "complete.json")["run"]
    row = read_json(folder / "run.json", digest)
    verify(row["contract"] == contract and row["complete"] is True, "changed forecast case or code")
    if row["status"] == "unavailable":
        verify(bool(row["reason"]) and "physical" not in row and "hybrid" not in row, "invalid unavailable record")
    else:
        status = "ok"
        for name in ("physical", "hybrid"):
            info = row[name]
            verify(info["status"] in ("ok", "failed"), "unknown trajectory status")
            if info["status"] == "ok":
                for field in ("daily", "final"):
                    check_file(folder / name / (field + ".npz"), info[field])
                if name == "physical":
                    check_file(folder / name / "run.json", info["report"])
            else:
                verify(bool(info["reason"]), "missing trajectory failure")
                status = "partial" if row["physical"]["status"] != row["hybrid"]["status"] else "failed"
        verify(row["status"] == status, "trajectory status")
    return row, digest


def skip_reason(receipt, packet):
    if receipt["status"] != "admitted":
        return dict(stage="long_input_" + receipt["status"], reason=receipt["reason"])
    if "unavailable" in packet:
        return dict(stage=packet["unavailable"], reason=packet["reason"])
    return None


def simulate(args, index, proc, record, info, predictor, receipt, receipt_sha, case):
    contract, estimate, proof = info
    origin = contract["roster"]["rows"][index]
    site = origin["site"]
    verify(receipt["site"] == site and receipt["parent_case"] == origin["case"], "station origin")
    arms = ARMS[:2] if args.kind == "reference" else (args.kind,)
    for arm in arms:
        packet = trial_packet(contract, estimate, index, arm)
        bound = bind(proof, index, site, arm, receipt, receipt_sha, packet)
        dest = args.output / arm / site
        if (dest / "complete.json").is_file():
            sealed(dest, bound)
            print(site, arm, "verified earlier run", flush=True)
            continue
        t, c = perf_counter(), process_time()
        dest.mkdir(exist_ok=False, parents=True)
        row = dict(**record, contract=bound, complete=False)
        write(dest / "started.json", row)
        skipped = skip_reason(receipt, packet)
        if skipped:
            row.update(status="unavailable", **skipped)
        else:
            params = case.params * np.asarray(packet["q"])
            if arm in FITTED:
                np.testing.assert_array_equal(params, packet["parameters"])
            observed = reference(args, site, arm, packet)
            row.update(parameters=params.tolist(), baseline=case.params.tolist(), origin=case.origin)
            print(site, arm, "physical", params.tolist(), flush=True)
            row["physical"] = launch(
                proc, public_physics, args, site, dest / "physical", case, packet, params, observed
            )
            write(dest / "physical-step.json", row)
            print(site, arm, "hybrid", flush=True)
            row["hybrid"] = launch(proc, public_hybrid, predictor, dest / "hybrid", case, params)
            states = [row[k]["status"] for k in ("physical", "hybrid")]
            row["status"] = states[0] if states[0] == states[1] else "partial"
        verify(scripts(SOURCES) == proof["source"] and sha(PLAN) == proof["protocol"], "forward source changed")
        check_file(args.inputs / "receipts" / (site + ".json"), receipt_sha)
        if args.kind in FITTED:
            check_file(args.panel.parent / args.kind / "run.json", proof["inverse"])
        row.update(
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            complete=True,
        )
        write(dest / "run.json", row)
        write(dest / "complete.json", dict(run=sha(dest / "run.json")))
        sealed(dest, bound)
        print(site, arm, row["status"], row["cpu_s"], row["peak_mib"], flush=True)


def run(args):
    t, c = perf_counter(), process_time()
    indexes = choose_slots(args.slots)
    verify(shared_inverse.available_virtual() > 6 * 2**30, "available system memory")
    proc, ident = runtime(args)
    verify(
        all(
            os.environ.get(k) == "1"
            for k in ("PJRT_NPROC", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        "single thread",
    )
    entry = dict(**identity(args), runtime=ident, environment={k: os.getenv(k) for k in compact_run.ENV})
    verify(entry["physics"] == forward_inputs.PHYSICS, "unchanged physical model")
    info = context(args, args.kind)
    parent = forward_inputs.parent_inputs(args.panel)
    predictor = rooted_assess.Rooted(args.fit, info[0]["candidate"]["fit"])
    which = "-".join(map(str, args.slots))
    batch = args.output / "batches" / (args.kind + "-" + which)
    batch.mkdir(parents=True, exist_ok=False)
    shared_inverse.memory_watch(proc, batch, limit_mib=3200)
    costs = {}
    for index in indexes:
        site = info[0]["roster"]["rows"][index]["site"]
        start, cpu = perf_counter(), process_time()
        receipt, digest = forward_inputs.read_site_from(parent, args.inputs, site)
        case = case_data(args, receipt, ident) if receipt["status"] == "admitted" else None
        costs[site] = dict(read_cpu_s=process_time() - cpu, read_wall_s=perf_counter() - start)
        simulate(args, index, proc, entry, info, predictor, receipt, digest, case)
        del case
        costs[site].update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
        write(
            batch / "run.json",
            dict(
                **entry,
                sites=costs,
                proof=info[-1],
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
                peak_mib=proc.memory_info().peak_wset / 2**20,
            ),
        )
    verify(context(args, args.kind)[-1] == info[-1], "provenance changed")
    write(batch / "complete.json", dict(run=sha(batch / "run.json")))


def inputs(parser):
    for name in ("root", "panel", "training-panel", "fit", "freeze", "metric", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser


if __name__ == "__main__":
    parser = inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--slots", type=int, nargs="+", required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    run(parser.parse_args())
