"""D1 readback. Both time origins, complete-denominator tests and separate signed diagnostics."""

import argparse
import json
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import bridge_cold_results as prior
from . import bridge_origin_ad as ad
from . import bridge_origin_audit as audit
from . import bridge_origin_data as data
from . import bridge_origin_eval as ev
from . import bridge_origin_score as score
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = (
    *ad.SOURCES,
    "bridge_cold_results",
    "response_choices",
    "shared_score",
    "window_assess",
    "bridge_origin_score",
    "bridge_origin_audit",
    "bridge_origin_report",
)
NAMES = ("base", *ev.t.PROBES)


def yearly(tables, group, mode, site, origin, obs):
    start = data.START[origin]
    x = score.annual(obs)
    verify(len(x) == 2011 - start, "calendar")
    for i, values in enumerate(x.tolist()):
        tables["annual"].append(
            dict(
                site=site,
                group=group,
                mode=mode,
                start=start,
                year=start + i,
                **dict(zip(score.FIELDS, values, strict=True)),
            )
        )
    return x


def pair(tables, group, mode, site, obs, refs):
    curves, ref, results = {}, {}, {}
    for origin, start in data.START.items():
        original = refs[origin]["obs"]
        ref[origin] = score.annual(original)
        z = obs.get(origin)
        results[origin] = r = None
        if z is not None:
            curves[origin] = yearly(tables, group, mode, site, origin, z)
            results[origin] = r = score.trajectory(z, original, start)
        for k in score.FIELDS:
            tables["scores"].append(
                dict(
                    site=site,
                    group=group,
                    mode=mode,
                    start=start,
                    variable=k,
                    error1962=r["error_1962"][k] if r and start == 1961 else None,
                    mean1986_2010=r[k + "_refmean"] if r else None,
                    mae=r[k + "_mae"] if r else None,
                    bias=r[k + "_bias"] if r else None,
                    error2010=r[k + "_last"] if r else None,
                )
            )
    if len(curves) == 2:
        # Same weights, cold minus warm on common years, then remove the physical difference.
        diff = curves["cold"][2:] - curves["warm"]
        gap = ref["cold"][2:] - ref["warm"]
        for first in (1963, 1986):
            start = first - 1963
            for i, k in enumerate(score.FIELDS):
                d = diff[start:, i]
                g = gap[start:, i]
                tables["gaps"].append(
                    dict(
                        site=site,
                        group=group,
                        mode=mode,
                        variable=k,
                        first=first,
                        abs_model_gap=float(abs(d).mean()),
                        abs_physics_gap=float(abs(g).mean()),
                        abs_excess_gap=float(abs(d - g).mean()),
                        model_gap2010=float(d[-1]),
                        physics_gap2010=float(g[-1]),
                    )
                )
    return results


def decision(rows):
    base = [r for r in rows if r["target"] == "base"]
    moved = [r for r in rows if r["target"] != "base"]
    verify(len(base) == 3 and len(moved) == 6, "fixed three-station denominator")
    result = {}
    for method in ("own", "shared"):
        known = [r for r in moved if r[method] not in (None, "tie")]
        valid = [r for r in base if r[method] not in (None, "tie")]
        result[method] = dict(
            base_judged=len(valid),
            false_moves=sum(r[method] != "base" for r in valid),
            changed_judged=len(known),
            correct=sum(r[method] == r["target"] for r in known),
            future_better=sum(r[method + "_future_delta"] < 0 for r in known),
            future_worse=sum(r[method + "_future_delta"] > 0 for r in known),
        )
    return result


def diagnose(tables, group, mode, site, physical, responses):
    result = None
    if len(responses) == 3:
        result = score.response(physical, responses)
        verify(all(r["physical"] == r["target"] for r in result["choices"]), "physical ambiguity")
        tables["terms"].extend(dict(group=group, mode=mode, site=site, **r) for r in result["terms"])
        for arm, signals in result["score"]["signals"].items():
            for variable, row in signals.items():
                tables["responses"].append(
                    dict(
                        group=group,
                        mode=mode,
                        site=site,
                        arm=arm,
                        variable=variable,
                        error=result["score"]["response"][arm][variable],
                        **row,
                    )
                )
    for i, target in enumerate(NAMES):
        row = result["choices"][i] if result else {}
        verify(row.get("target", target) == target, "choice order")
        fields = (
            "physical",
            "own",
            "shared",
            "own_fit_delta",
            "own_future_delta",
            "shared_fit_delta",
            "shared_future_delta",
        )
        tables["choices"].append(
            dict(
                group=group,
                mode=mode,
                site=site,
                target=target,
                D=result["score"]["D"] if result else None,
                **{k: row.get(k) for k in fields},
            )
        )
    return result


def forecast(tables, folder, report, site, group, mode, refs, phys):
    obs, probes = {}, {}
    fields = {}
    for label, row in report["attempts"].items():
        if (row["site"], row["mode"]) != (site, mode):
            continue
        z = audit.result(folder, row, label)
        origin, arm = row["origin"], row["arm"]
        tables["attempts"].append(
            dict(
                group=group,
                site=site,
                mode=mode,
                start=data.START[origin],
                years=row["years"],
                arm=arm,
                status=row["status"],
                error=row.get("error"),
                negative_days=row.get("negative_days"),
                live_residual=row.get("audit", {}).get("closure", {}).get("live_gC"),
                npp_residual=row.get("audit", {}).get("closure", {}).get("npp_gC"),
                wall_s=row["wall_s"],
                daily=row.get("daily"),
                final=row.get("final"),
            )
        )
        if z is None:
            continue
        fields[label] = z
        if row["years"] == 6:
            probes[arm] = z["obs"]
        else:
            obs[origin] = z["obs"]
    key = (site, mode, "cold")
    prefix = None
    if "base" in probes and "cold" in obs:
        prefix = ev.t.compare(
            fields[ev.name(*key, 6, "base")], {k: v[:2190] for k, v in fields[ev.name(*key, 50, "base")].items()}
        )
    result = diagnose(tables, group, mode, site, phys, probes)
    return dict(
        scores=pair(tables, group, mode, site, obs, refs),
        prefix=prefix,
        D=result["score"]["D"] if result else None,
        A=result["score"]["A"] if result else None,
    )


def aggregate(tables, details):
    summary = {}
    for mode in ev.MODES:
        both = {g: {s: details[g][mode][s]["scores"]["cold"] for s in data.SITES} for g in data.START}
        v = score.verdict(**both)
        summary[mode] = dict(biomass=v, parameter={})
        for group in data.START:
            entries = [r for r in tables["choices"] if r["mode"] == mode and r["group"] == group]
            stats = decision(entries)
            ds = [r["D"] for r in entries if r["target"] == "base" and r["D"] is not None]
            stats.update(D=float(np.mean(ds)) if len(ds) == 3 else None, complete=len(ds))
            summary[mode]["parameter"][group] = stats
    return summary


def analyze(root, ident, r, tables):
    out = root / ev.t.OUT
    r["teachers"] = audit.teachers(root, ident, tables)
    r["training"] = audit.check_training(root, ident, tables)
    control, r["control"] = ev.sealed(out / "control01", "control")
    tables["cost"].append(audit.cost(control, "B15", "control"))
    for label, row in control["attempts"].items():
        z = audit.result(out / "control01", row, label)
        verify(row["zero_change"] == ev.t.compare(z, ev.old_daily(root, row["site"], row["origin"])), "B15 replay")
    r["evaluation"] = {}
    reports = {}
    details = r["details"] = {g: {m: {} for m in ev.MODES} for g in data.START}
    for g in data.START:
        reports[g], r["evaluation"][g] = ev.sealed(out / g / "eval01", g)
        verify(
            reports[g]["model"] == r["training"][g]["joint"]
            and reports[g]["runtime"] == ident
            and reports[g]["control"] == r["control"],
            "actual forecast weights",
        )
        tables["cost"].append(audit.cost(reports[g], g, "eval"))
    for site in data.SITES:
        refs = {o: ev.reference(root, site, o) for o in data.START}
        for origin, z in refs.items():
            yearly(tables, "physical", "control", site, origin, z["obs"])
        old = {o: ev.old_daily(root, site, o)["obs"] for o in data.START}
        pair(tables, "B15", "strict", site, old, refs)
        probes, receipt = ev.probe_data(root, site, refs["cold"])
        verify(r["teachers"][site]["response"] == receipt, "physical response model")
        for g in data.START:
            for mode in ev.MODES:
                details[g][mode][site] = forecast(tables, out / g / "eval01", reports[g], site, g, mode, refs, probes)
    verify(len(tables["attempts"]) == 60 and len(tables["choices"]) == 36, "full denominator")
    r["verdict"] = aggregate(tables, details)
    sensitivity, r["adjoint"] = ev.history.sealed(out / "ad01")
    verify(
        sensitivity["source"] == scripts(ad.SOURCES)
        and sensitivity["forecast"] == r["evaluation"]["cold"]
        and sensitivity["fit"] == r["training"]["cold"]["joint"]
        and sensitivity["runtime"] == ident,
        "timing lineage",
    )
    if "arrays" in sensitivity:
        z = ev.pkg.read_npz(out / "ad01/sensitivity.npz", sensitivity["arrays"])
        verify(ad.align(z["jacobian"], z["projection"], z["gradient"]) == sensitivity["duality"], "duality readback")
    r["sensitivity"] = {
        k: sensitivity[k]
        for k in ("status", "duality", "forward", "vjp", "fd", "relative_l2", "step_sizes")
        if k in sensitivity
    }
    tables["cost"].append(audit.cost(sensitivity, "cold", "ad"))
    r["total_cpu_h"] = sum(row["cpu_s"] for row in tables["cost"]) / 3600


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    r = dict(protocol=ev.t.PROTOCOL, source=scripts(SOURCES))
    try:
        _, ident = runtime(args)
        r.update(identity(args), runtime=ident)
        verify(r["physics"] == ev.t.native.PHYSICS, "reference")
        tables = defaultdict(list)
        analyze(args.root, ident, r, tables)
        verify(scripts(SOURCES) == r["source"], "report source changed")
        r["tables"] = {k: prior.export(args.output, k, v) for k, v in tables.items() if v}
        write(args.output / "run.json", r)
        write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
        print(json.dumps(r["verdict"], indent=2), r["total_cpu_h"], flush=True)
    except Exception:
        r["error"] = traceback.format_exc()
        write(args.output / "failure.json", r)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
