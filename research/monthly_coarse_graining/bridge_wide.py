"""Repeat the registered W/Q replacements over the other fifty training stations."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_read, bridge_trace, daily_fit, daily_run, shared_data
from . import bridge_swap as b
from . import compact_package as package
from .compact_audit import read_json
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("BRIDGE_WIDE_PROTOCOL.md")
MASKS = (0, 1, 2, 3)
SOURCES = tuple(dict.fromkeys(b.SOURCES + bridge_trace.SOURCES + ("bridge_read", "bridge_metrics", "bridge_wide")))


def factorial(errors):
    """Two-factor W/Q decomposition conditional on predicted T throughout."""
    verify(set(errors) == set(MASKS) and np.isfinite(list(errors.values())).all(), "complete W/Q factorial")
    v_w = errors[0] - errors[1]
    v_q = errors[0] - errors[2]
    v_joint = errors[0] - errors[3]
    interaction = v_joint - v_w - v_q
    phi_w = v_w + interaction / 2
    phi_q = v_q + interaction / 2
    verify(np.isclose(phi_w + phi_q, v_joint, atol=1e-10, rtol=1e-11), "Shapley efficiency")
    return dict(
        errors=errors,
        W=float(v_w),
        Q=float(v_q),
        joint=float(v_joint),
        interaction=float(interaction),
        shapley_W=float(phi_w),
        shapley_Q=float(phi_q),
    )


def chosen_sites(data):
    long_sites = set(data.extended)
    verify(len(long_sites) == 8 and {s.split(".")[0] for s in long_sites} == set(b.SITES), "B4 existing sites")
    sites = [site for site in data.rows if site not in long_sites]
    verify(len(sites) == 50 and len(set(sites)) == 50, "remaining training roster")
    return sites


def metric_receipt(folder, seed, trace_digest, checkpoint):
    seal = read_json(folder / "complete.json")
    m = read_json(folder / "run.json", seal["run"])
    verify(
        m["source"] == scripts(("bridge_read", "bridge_metrics"))
        and m["protocol"] == bridge_trace.PLAN_SHA
        and m["physics"] == b.training_replay.PHYSICS
        and m["pilot"] is False,
        "B3 metrics provenance",
    )
    evidence = m["evidence"][f"extended{seed}"]
    verify(evidence["report"] == trace_digest and evidence["checkpoint"] == checkpoint, "B3 trace identity")
    raw = (folder / "scores.tsv").read_bytes()
    verify(sha(raw) == m["files"]["scores"]["sha"], "B3 score table hash")
    with (folder / "scores.tsv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    verify(len(records) == m["files"]["scores"]["count"], "B3 score rows")
    scores = {
        r["site"]: dict(A=float(r["A"]), D=float(r["D"]))
        for r in records
        if r["mode"] == "extended" and int(r["seed"]) == seed
    }
    return scores, dict(report=seal["run"], scores=m["files"]["scores"], trace=trace_digest)


def base_control(reference, z, end, out, arm, base_errors):
    daily, fields, _, _, roots, _, _, _, canopy = out
    actual = dict(
        clock=daily.clock,
        obs=daily.obs,
        humrel=fields.humrel,
        qsurf=fields.qsurf,
        growth=fields.growth,
        roots=roots,
        gpp=canopy.gpp,
        active=canopy.assimilate,
    )
    actual.update(package.flatten(dict(column=end)))
    for name in bridge_trace.PROFILES:
        err = getattr(fields, name) - z[name]
        actual[name] = bridge_trace.layer_sums(err)
        if arm == "base":
            base_errors[name] = err
        elif name in base_errors:
            actual[name + "_delta"] = bridge_trace.layer_sums(err - base_errors[name])
    actual["profile_switch"] = ((fields.shumdiag > 0) != (z["shumdiag"] > 0)).sum(1).astype(np.uint8)
    comparisons = {k: b.compare(reference[k], v) for k, v in actual.items()}
    missing = sorted(set(reference) - set(actual))
    verify(not (set(actual) - set(reference)), "B3 trace fields")
    return comparisons, missing


def intervention_control(z, out, bits):
    """Any teacher-supplied boundary must reproduce its source field and timing."""
    _, fields, h, q, roots, us, _, _, _ = out
    pairs = {}
    if bits & 1:
        pairs.update({k: (z[k], getattr(fields, k)) for k in ("shumdiag", "humrel", "growth")})
        pairs.update(
            next_humrel=(z["next_humrel"], h),
            roots=(z["roots"], roots),
            us=(z["us"], us),
            root_support=(z["roots"] != 0, roots != 0),
            uptake_support=(z["us"] != 0, us != 0),
            humrel_zero=(z["humrel"] == 0, fields.humrel == 0),
            humrel_gate=(z["humrel"] > b.ATOL, fields.humrel > b.ATOL),
            growth_zero=(z["growth"] == 0, fields.growth == 0),
        )
    if bits & 2:
        pairs.update(qsurf=(z["qsurf"], fields.qsurf), next_qsurf=(z["next_qsurf"], q))
    return {k: b.compare(a, v) for k, (a, v) in pairs.items()}


def evaluate_site(args, data, site, p, norm, trace_folder, trace_record, old_score, proc, cache):
    import jax

    from . import rooted_model

    case = data.case(site, 6)
    _, _, folder, row = data.paths[(site, 6)]
    ticket_path = trace_folder / site / "site.json"
    ticket = read_json(ticket_path, trace_record["receipts"][site])
    verify(
        ticket["site"] == site
        and ticket["case"] == row["case"]
        and ticket["report"] == row["report"]
        and ticket["reference"] == row["arms"]
        and tuple(ticket["arms"]) == b.ARMS,
        "B3 site identity",
    )
    physical = {}
    forecasts = {bits: {} for bits in MASKS}
    results = {bits: {} for bits in MASKS}
    archived = {"clock": np.asarray(case.days.end_clock)}
    base_errors = {}
    initial = jax.device_get(rooted_model.begin(p, case.state))
    for arm in b.ARMS:
        params, z = shared_data.reference(folder, row, case, arm)
        verify(
            z["obs"].shape == (2190, 6) and z["carbon.valid"].all() and np.abs(z["carbon.balance"]).max() < b.ATOL,
            "invalid physical target",
        )
        for field in ("humrel", "qsurf"):
            np.testing.assert_array_equal(z[field][0, 0], getattr(case.state.fast, field))
            np.testing.assert_array_equal(z[field][1:, 0], z["next_" + field][:-1])
        physical[arm] = archived[f"physical.{arm}.obs"] = z["obs"]
        truth = daily_fit.sample(case.site, case.state, case.days, z).target
        old_arm = ticket["arms"][arm]
        ref = None
        if old_arm["status"] == "ok":
            np.testing.assert_array_equal(params, old_arm["params"])
            ref = bridge_read.load_forecast(trace_folder / site / (arm + ".npz"), old_arm, case)
        values = jax.block_until_ready(jax.device_put((case.site, case.state, params, case.days, p, norm, truth)))
        example = values + (b.mask(0),)
        leaves, spec = jax.tree.flatten(example)
        key = (spec, tuple((x.shape, x.dtype, getattr(x, "weak_type", False)) for x in leaves))
        build = None
        if key not in cache:
            cache[key], build = compile_checked(b.integrate, *example)
            print("compiled", build, flush=True)
        for bits in MASKS:
            try:
                (end, out), timing = execute(cache[key], *values, b.mask(bits))
                end, out = jax.device_get((end, out))
                daily = package.flatten(out[0])
                audit = daily_run.audit(daily, initial, end)
                if bits == 0:
                    control, missing = (
                        base_control(ref, z, end, out, arm, base_errors)
                        if ref is not None
                        else ({}, ["B3:" + old_arm.get("reason", "failed")])
                    )
                else:
                    control, missing = intervention_control(z, out, bits), []
                failed = [k for k, r in control.items() if r["mismatch"]]
                result = dict(
                    status="ok",
                    timing=timing,
                    build=build if bits == 0 else None,
                    audit=audit,
                    control=control,
                    failed_fields=failed,
                    missing_fields=missing,
                    gate=not (failed or missing),
                )
                forecasts[bits][arm] = archived[f"{bits}.{arm}.obs"] = daily["obs"]
                archived.update({f"{bits}.{arm}.{k}": v for k, v in package.flatten(dict(end=end)).items()})
                del end, out, daily
            except Exception as exc:
                result = dict(status="failed", reason=f"{type(exc).__name__}: {exc}", gate=False)
            results[bits][arm] = result
        verify(proc.memory_info().peak_wset < 3 * 2**30, "3 GiB ceiling")
        del ref, truth, values, example, z
    scores = {bits: b.error_channels(physical, pred) for bits, pred in forecasts.items() if set(pred) == set(b.ARMS)}
    score_control = (
        {metric: b.compare(old_score[metric], scores[0]["metrics"][metric]) for metric in ("A", "D")}
        if old_score is not None and 0 in scores
        else {}
    )
    complete = set(scores) == set(MASKS)
    gated = complete and len(score_control) == 2 and all(not v["mismatch"] for v in score_control.values())
    gated = gated and all(r["gate"] for result in results.values() for r in result.values())
    attribution = (
        {k: factorial({bits: v["metrics"][k] for bits, v in scores.items()}) for k in scores[0]["metrics"]}
        if gated
        else None
    )
    digest = package.save_npz(args.output / (site + ".npz"), archived)
    array_sha = {k: b.digest_array(a) for k, a in archived.items()}
    return dict(
        status="ok" if gated else "incomplete",
        source=row,
        B3_ticket=trace_record["receipts"][site],
        complete=complete,
        gated=gated,
        scores=scores,
        attribution=attribution,
        masks=results,
        score_control=score_control,
        arrays=array_sha,
        npz_sha=digest,
    )


def run(args):
    wall, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    verify(
        args.cpu == {43: 10, 71: 14}[args.seed] and all(os.getenv(k) == v for k, v in b.training_replay.ENV.items()),
        "CPU or precision",
    )
    bridge_trace.batch_parents.check_runtime(args, ids)
    protocol = sha(PLAN.read_bytes())
    data = bridge_trace.inputs(args.root, ident)
    sites = chosen_sites(data)
    p, norm, checkpoint = bridge_trace.weights(args.root, ident, data, "extended", args.seed)
    trace_folder = args.trace / "extended" / str(args.seed)
    trace_record, trace_digest = bridge_read.trace_receipt(trace_folder, ident, data, "extended", args.seed, False)
    verify(checkpoint == trace_record["checkpoint"], "B3 checkpoint")
    old_scores, metric = metric_receipt(args.metrics, args.seed, trace_digest, checkpoint)
    report = dict(
        **ids,
        runtime=ident,
        protocol=protocol,
        source=scripts(SOURCES),
        checkpoint=checkpoint,
        selection=data.evidence,
        B3=metric,
        sites=sites,
        seed=args.seed,
        mask_order=MASKS,
        arms=b.ARMS,
        results={},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    cache = {}
    for site in sites:
        result = evaluate_site(args, data, site, p, norm, trace_folder, trace_record, old_scores.get(site), proc, cache)
        report["results"][site] = result
        report.update(
            wall_s=perf_counter() - wall, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", report)
        failed = [
            (bits, arm, r.get("reason") or r.get("failed_fields") or r.get("missing_fields"))
            for bits, group in result["masks"].items()
            for arm, r in group.items()
            if not r["gate"]
        ]
        print(
            args.seed,
            len(report["results"]),
            site,
            result["status"],
            failed,
            report["cpu_s"],
            report["peak_mib"],
            flush=True,
        )
    verify(report["source"] == scripts(SOURCES) and protocol == sha(PLAN.read_bytes()), "changed code")
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), sites=len(sites)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "trace", "metrics", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=b.SEEDS, required=True)
    parser.add_argument("--cpu", type=int, choices=(10, 14), required=True)
    run(parser.parse_args())
