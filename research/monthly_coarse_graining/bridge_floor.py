"""B6b: enforce the source step-end humidity floor in an otherwise autonomous trajectory."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_read, bridge_trace, bridge_wide, shared_data, signed_audit
from . import bridge_swap as b
from . import compact_package as package
from .compact_audit import read_json
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_HUMIDITY_PROTOCOL.md")
PLAN_SHA = "3447660fcc1c7766a57a502a64d3badb989672d971322e0bb1a9e307e070fc00"
HUMIDITY_RECEIPT = "7dca7a77b020b201f9487b40dd6e28a864257143cb31637d52734da350b21175"
SOURCES = tuple(
    dict.fromkeys(b.SOURCES + bridge_trace.SOURCES + ("bridge_read", "bridge_metrics", "bridge_wide", "bridge_floor"))
)
QATOL = 1e-12


def apply_floor(ends, qair, enabled):
    """The current atmospheric driver bounds only the current END humidity."""
    import jax.numpy as jnp

    return ends._replace(qsurf=jnp.where(enabled, jnp.maximum(ends.qsurf, qair), ends.qsurf))


def floor_trace(site, column, params, days, p, norm, enabled):
    """No label operand. The corrected final qsurf becomes next day's first inlet."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import architecture_model, daily_boundary, signed_rooted

    model = signed_rooted.model
    encoded = model.encode(p, norm, days)
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )

    def step(old, day):
        state, memory, pred, _, _, _ = signed_rooted.forcing_at_dawn(site, old, day, p, norm)
        y = apply_floor(pred.end, day.air.qair, enabled)
        checkify.check(
            jnp.all(jnp.isfinite(y.qsurf)) & jnp.all(~enabled | (y.qsurf >= day.air.qair)),
            "humidity floor at {clock}",
            clock=day.end_clock,
        )
        fields = daily_boundary.inlet(y, state.humrel, state.qsurf)
        plant, daily, canopy = architecture_model.signed_living(site, state, params, day, fields)
        new = model.State(plant, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, pred.roots)
        return new, (daily, y, pred.roots, canopy.gpp, canopy.assimilate)

    final, (daily, y, roots, gpp, active) = jax.lax.scan(jax.checkpoint(step), model.begin(p, column), encoded)
    return final, daily, y, roots, gpp, active


class Compiler(signed_audit.Compiler):
    def __init__(self, record):
        super().__init__(record)
        self.enabled = False

    def run(self, name, fn, *values):
        if name == "trace":
            return super().run("floor_trace", floor_trace, *values, np.asarray(self.enabled, dtype=bool))
        return super().run(name, fn, *values)


def gate_receipt(folder, seed, trace_digest):
    seal = read_json(folder / "complete.json")
    record = read_json(folder / "run.json", seal["run"])
    gate = record["gate"]
    verify(
        seal["run"] == HUMIDITY_RECEIPT
        and record["protocol"] == PLAN_SHA
        and record["physics"] == b.training_replay.PHYSICS
        and record["evidence"][f"extended/{seed}"] == trace_digest
        and gate["sites"] == 58
        and len(record["common"]) == 58
        and not record["failures"]
        and gate["run_floor"] is True
        and np.isfinite([gate["below"], gate["relative_gain"]]).all()
        and (gate["below"] >= 0.01 or gate["relative_gain"] >= 0.01)
        and record["max_physical_deficit"] <= QATOL,
        "B6a registered gate",
    )
    for name, proof in record["files"].items():
        raw = (folder / f"BRIDGE_HUMIDITY_{name}.tsv").read_bytes()
        verify(sha(raw) == proof["sha"], "B6a table identity")
    return dict(report=seal["run"], gate=gate, max_physical_deficit=record["max_physical_deficit"])


def b3_site(dataset, site, trace_folder, trace_record):
    case = dataset.case(site, 6)
    _, _, folder, row = dataset.paths[(site, 6)]
    ticket = read_json(trace_folder / site / "site.json", trace_record["receipts"][site])
    verify(
        ticket["site"] == site
        and ticket["case"] == row["case"]
        and ticket["report"] == row["report"]
        and ticket["reference"] == row["arms"]
        and tuple(ticket["arms"]) == b.ARMS,
        "B3 site identity",
    )
    return case, folder, row, ticket


def trace_payload(pred, terminal, physical, arm, base):
    """Same process array and profile-moment schema as the frozen B3 control."""
    payload = {k: v for k, v in pred.items() if k not in bridge_trace.PROFILES}
    payload.update(terminal)
    for key in bridge_trace.PROFILES:
        delta = pred[key] - physical[key]
        payload[key] = bridge_trace.layer_sums(delta)
        if arm == "base":
            base[key] = delta
        elif key in base:
            payload[key + "_delta"] = bridge_trace.layer_sums(delta - base[key])
    payload["profile_switch"] = ((pred["shumdiag"] > 0) != (physical["shumdiag"] > 0)).sum(1).astype(np.uint8)
    return payload


def zero_control(args, dataset, trace_folder, trace_record, compiler, p, norm, record, proc):
    site = bridge_trace.REFERENCE
    case, folder, row, ticket = b3_site(dataset, site, trace_folder, trace_record)
    output = args.output / "control"
    output.mkdir(exist_ok=False)
    base = {}
    result = dict(site=site, source=row, arms={})
    for arm in b.ARMS:
        try:
            params = case.params * np.asarray(shared_data.ARMS[arm])
            pred, terminal, audit = bridge_trace.autonomous(compiler, case, params, p, norm, check=True)
            actual, z = shared_data.reference(folder, row, case, arm)
            np.testing.assert_array_equal(actual, params)
            old_arm = ticket["arms"][arm]
            verify(old_arm["status"] == "ok", "B3 zero reference")
            np.testing.assert_array_equal(actual, old_arm["params"])
            old = bridge_read.load_forecast(trace_folder / site / f"{arm}.npz", old_arm, case)
            payload = trace_payload(pred, terminal, z, arm, base)
            verify(set(payload) == set(old), "zero control trace schema")
            comparison = {k: b.compare(old[k], v) for k, v in payload.items()}
            failures = [k for k, r in comparison.items() if r["mismatch"]]
            archive = package.save_npz(output / f"{arm}.npz", payload)
            result["arms"][arm] = dict(
                status="ok" if not failures else "failed",
                B3=old_arm["sha"],
                archive=archive,
                comparison=comparison,
                failed_fields=failures,
                **audit,
            )
        except Exception as exc:
            result["arms"][arm] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
        record["control"] = result
        write(output / "run.json", result)
        write(args.output / "run.json", record)
        print("zero", args.seed, arm, result["arms"][arm]["status"], flush=True)
        verify(proc.memory_info().peak_wset < 1.8 * 2**30, "control resource bound")
        verify(result["arms"][arm]["status"] == "ok", "zero control failed")
    write(output / "complete.json", dict(run=sha((output / "run.json").read_bytes()), arms=len(b.ARMS)))
    return result


def step_ends(qin, final):
    qin = np.asarray(qin)
    verify(qin.ndim == 2 and qin.shape[1] == 48 and np.ndim(final) == 0, "step-end humidity")
    return np.r_[qin.ravel()[1:], final].reshape(qin.shape)


def floor_check(qin, final, qair, initial):
    qin, qair = np.asarray(qin), np.asarray(qair)
    np.testing.assert_array_equal(qin[0, 0], initial)
    ends = step_ends(qin, final)
    verify(ends.shape == qair.shape and np.isfinite(ends).all() and np.isfinite(qair).all(), "weather floor dimensions")
    delta = ends - qair
    maximum = float(max(0.0, -delta.min()))
    return dict(
        steps=int(delta.size),
        negative=int((delta < 0).sum()),
        below=int((delta < -QATOL).sum()),
        max_deficit=maximum,
        at_floor=int((np.abs(delta) <= QATOL).sum()),
        initial_q=float(qin[0, 0]),
        last_q=float(final),
        floor_air_sha=b.digest_array(qair),
    )


def q_errors(physical, before, after, sw):
    """Comparable C3 entries, light mask of the current step, and physical supply."""
    valid = np.ones(physical["qsurf"].shape, dtype=bool)
    valid[0, 0] = False
    lit = valid & (sw > 1e-8)
    wet = lit & (physical["humrel"] > 1e-8)
    result = {}
    for name, select in (("all", valid), ("light", lit), ("light_wet", wet)):
        moments = dict(steps=int(select.sum()))
        for label, q in (("before", before), ("floor", after)):
            residual = (q - physical["qsurf"])[select] * 1000
            moments[label + "_bias"] = float(residual.mean()) if residual.size else None
            moments[label + "_mae"] = float(np.abs(residual).mean()) if residual.size else None
        result[name] = moments
    return result


def run_site(args, dataset, site, trace_folder, trace_record, old_score, compiler, p, norm, proc):
    case, folder, row, ticket = b3_site(dataset, site, trace_folder, trace_record)
    sw, qair = np.asarray(case.days.air.swdown), np.asarray(case.days.air.qair)
    archive = {"clock": np.asarray(case.days.end_clock), "qair": qair}
    physical, before, after, results = {}, {}, {}, {}
    for arm in b.ARMS:
        params = case.params * np.asarray(shared_data.ARMS[arm])
        predicted = None
        try:
            predicted = bridge_trace.autonomous(compiler, case, params, p, norm, check=False)
        except Exception as exc:
            results[arm] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
        actual, z = shared_data.reference(folder, row, case, arm)
        np.testing.assert_array_equal(actual, params)
        verify(z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < b.ATOL, "teacher carbon")
        physical[arm] = archive[f"physical.{arm}.obs"] = z["obs"]
        old_arm = ticket["arms"][arm]
        old = None
        if old_arm["status"] == "ok":
            np.testing.assert_array_equal(actual, old_arm["params"])
            old = bridge_read.load_forecast(trace_folder / site / f"{arm}.npz", old_arm, case)
            before[arm] = old["obs"]
        if predicted is not None:
            pred, terminal, audit = predicted
            proof = floor_check(pred["qsurf"], terminal["column.qsurf"], qair, case.state.fast.qsurf)
            passed = proof["negative"] == 0 and proof["max_deficit"] == 0
            after[arm] = archive[f"floor.{arm}.obs"] = pred["obs"]
            for k in ("qsurf", "gpp", "active"):
                archive[f"floor.{arm}.{k}"] = pred[k]
            archive.update({f"floor.{arm}.{k}": v for k, v in terminal.items()})
            results[arm] = dict(
                status="ok" if passed else "failed",
                B3=old_arm.get("sha"),
                lower=proof,
                q=q_errors(z, old["qsurf"], pred["qsurf"], sw) if old is not None else None,
                params=params.tolist(),
                **audit,
            )
            if not passed:
                results[arm]["reason"] = "step-end humidity below meteorological floor"
        verify(proc.memory_info().peak_wset < 1.8 * 2**30, "1.8 GiB ceiling")
        del predicted, z, old
    old, new = None, None
    if set(before) == set(b.ARMS):
        old = b.error_channels(physical, before)
    if set(after) == set(b.ARMS) and all(v["status"] == "ok" for v in results.values()):
        new = b.error_channels(physical, after)
    score_control = (
        {k: b.compare(old_score[k], old["metrics"][k]) for k in ("A", "D")}
        if old_score is not None and old is not None
        else {}
    )
    complete = (
        old is not None
        and new is not None
        and len(score_control) == 2
        and not any(r["mismatch"] for r in score_control.values())
    )
    digest = package.save_npz(args.output / f"{site}.npz", archive)
    return dict(
        status="ok" if complete else "incomplete",
        source=row,
        cohort="long8" if site in dataset.extended else "other50",
        B3_ticket=trace_record["receipts"][site],
        arms=results,
        baseline_score=old,
        floor_score=new,
        score_control=score_control,
        npz_sha=digest,
        array_sha={k: b.digest_array(v) for k, v in archive.items()},
    )


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    verify(
        args.cpu == {43: 10, 71: 14}[args.seed] and all(os.getenv(k) == v for k, v in b.training_replay.ENV.items()),
        "CPU or precision",
    )
    bridge_trace.batch_parents.check_runtime(args, ids)
    verify(sha(PLAN.read_bytes()) == PLAN_SHA, "B6 protocol")
    dataset = bridge_trace.inputs(args.root, ident)
    p, norm, checkpoint = bridge_trace.weights(args.root, ident, dataset, "extended", args.seed)
    trace_folder = args.trace / "extended" / str(args.seed)
    trace_record, trace_digest = bridge_read.trace_receipt(trace_folder, ident, dataset, "extended", args.seed, False)
    verify(trace_record["checkpoint"] == checkpoint, "B3 checkpoint")
    gate = gate_receipt(args.humidity, args.seed, trace_digest)
    scores, metric = bridge_wide.metric_receipt(args.metrics, args.seed, trace_digest, checkpoint)
    sites = list(trace_record["sites"])
    verify(len(sites) == 58 and set(sites) == set(dataset.rows), "training roster")
    record = dict(
        **ids,
        runtime=ident,
        protocol=PLAN_SHA,
        source=scripts(SOURCES),
        checkpoint=checkpoint,
        selection=dataset.evidence,
        seed=args.seed,
        sites=sites,
        arms=b.ARMS,
        gate=gate,
        B3=metric,
        control={},
        builds={},
        results={},
    )
    compiler = Compiler(record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)
    zero_control(args, dataset, trace_folder, trace_record, compiler, p, norm, record, proc)
    verify(proc.memory_info().peak_wset < 1.8 * 2**30, "control resource bound")
    compiler.enabled = True
    for site in sites:
        result = run_site(args, dataset, site, trace_folder, trace_record, scores.get(site), compiler, p, norm, proc)
        record["results"][site] = result
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", record)
        failures = [(arm, value.get("reason")) for arm, value in result["arms"].items() if value["status"] != "ok"]
        print(
            args.seed,
            len(record["results"]),
            site,
            result["status"],
            failures,
            record["cpu_s"],
            record["peak_mib"],
            flush=True,
        )
    verify(record["source"] == scripts(SOURCES) and sha(PLAN.read_bytes()) == PLAN_SHA, "changed source")
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), sites=len(sites)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "trace", "metrics", "humidity", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=b.SEEDS, required=True)
    parser.add_argument("--cpu", type=int, choices=(10, 14), required=True)
    run(parser.parse_args())
