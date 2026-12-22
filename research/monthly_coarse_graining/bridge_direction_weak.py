"""B18 autonomous eleven-arm weak-direction forecasts on the three frozen training groups."""

import argparse
import os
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
ROOT = Path("E:/ORCHIDEE-MAN-JAX")
BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/direction")
PLAN = Path(__file__).with_name("BRIDGE_DIRECTION_PROTOCOL.md")
PLAN_SHA = "1285986ab17703ad4fcd30bd7790a3c680d6d364fff51845f4aab0abeaf337b7"
KINDS = ("joint", "rotate")
SEEDS = (43, 71)
GROUPS = {"diagnostic": 8, "training": 38, "legacy": 8}
REQUIRED = {"diagnostic": 8, "training": 38, "legacy": 7}
OLD_FAILURE = "219.0-109.0"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args(argv)


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from . import bridge_weak as b16
from . import compact_package as package
from . import (
    daily_fit,
    panel_directions,
    rooted_assess,
    scale_base_weak,
    seed_assess,
    shared_assess,
    shared_data,
    signed_audit,
    training_secants,
)
from . import independent_response as independent
from . import weak_directions as weak
from .compact_audit import read_json
from .compact_run import OBS, PARAMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import digest

ARMS = tuple(arm for arm in independent.ARM_NAMES if arm not in panel_directions.LINKED)
PAIRS = {axis: pair for axis, pair in independent.PAIRS.items() if axis != "vc_linked"}
SUPPLEMENT = ("base", "resp_minus", "resp_plus", "alloc_minus", "alloc_plus", "residence_minus", "residence_plus")
BACKENDS = weak.BACKENDS
MAIN = "weighted_half_contrast_l2_error"


def protocol_digest():
    value = sha(PLAN.read_bytes())
    verify(value == PLAN_SHA, "registered B18 protocol")
    return value


def forecast_path(root, kind, seed):
    verify(kind in KINDS and seed in SEEDS, "registered B18 model")
    return Path(root) / BASE / "weak" / kind / str(seed)


def source_ids(kind):
    from . import bridge_direction_reference, bridge_trace

    names = tuple(
        dict.fromkeys(
            bridge_trace.SOURCES
            + weak.SOURCES
            + (
                "bridge_direction_plan",
                "bridge_direction_reference",
                "bridge_direction_weak",
                "training_catalog",
            )
        )
    )
    source = b16.source_ids("joint") | scripts(names)
    source |= scripts(bridge_direction_reference.SOURCES)
    if kind == "rotate":
        from . import bridge_direction_fit

        source |= scripts(bridge_direction_fit.SOURCES)
    return source


def group_rosters(selection, entries, teacher):
    originals = {row["site"]: entry for entry, row in entries}
    old_good = [site for site, entry in originals.items() if entry["status"] == "admitted"]
    groups = dict(diagnostic=selection["diagnostic"], training=selection["fit"], legacy=list(originals))
    all_sites = [site for group in groups.values() for site in group]
    verify(
        {k: len(v) for k, v in groups.items()} == GROUPS
        and len(set(all_sites)) == sum(GROUPS.values())
        and groups["diagnostic"] + groups["training"] == selection["new"]
        and set(old_good) == set(selection["legacy"])
        and len(old_good) == len(selection["legacy"]) == 7
        and set(originals) - set(old_good) == {OLD_FAILURE}
        and set(teacher) == set(selection["new"])
        and all(teacher[s]["role"] == "diagnostic" for s in groups["diagnostic"])
        and all(teacher[s]["role"] == "fit" for s in groups["training"]),
        "B18 frozen groups, source failure and 46 new direction slots",
    )
    return groups


def load_inputs(root, ident):
    from . import bridge_direction_plan as plan
    from . import bridge_direction_reference as reference
    from . import bridge_trace

    verify(plan.BASE == BASE and plan.PLAN_SHA == protocol_digest() and tuple(plan.ARMS) == SUPPLEMENT, "B18 plan")
    data = bridge_trace.inputs(root, ident)
    selection, selection_digest = plan.selection(root, ident, data)
    teacher, teacher_digest = reference.sealed(root, ident, data)
    compact, directions, train, entries, old_proof = scale_base_weak.inputs(root)
    groups = group_rosters(selection, entries, teacher["sites"])
    verify(
        set(selection["new"]).isdisjoint(data.extended)
        and set(selection["new"]) | set(selection["legacy"]) | set(data.extended) == data.rows.keys(),
        "B18 scope inside the original training cohort",
    )
    return dict(
        data=data,
        selection=selection,
        teacher=teacher["sites"],
        train=train,
        groups=groups,
        compact=compact,
        directions=directions,
        legacy={row["site"]: (entry, row) for entry, row in entries},
        proof=dict(selection=selection_digest, teacher=teacher_digest, legacy=old_proof),
    )


def fit_identity(root, context, ident, physics, kind, seed):
    joint_fit, joint, old, strict, signed = b16.fit_proof(root, context["train"], physics, ident, "joint", seed)
    if kind == "joint":
        return joint_fit, joint, old, strict, signed
    from . import bridge_direction_fit

    verify(kind == "rotate", "B18 rotation")
    fit = (Path(root) / BASE / "fit" / str(seed)).resolve()
    meta = bridge_direction_fit.verify_fit(root, fit)
    ck = shared_assess.provenance(fit, 232, meta["roster"])
    contract = meta["contract"]
    rotated = [s for s in context["groups"]["training"] if context["teacher"][s]["status"] == "admitted"]
    verify(
        meta["rotation"] == contract["rotation"] == "rotate"
        and contract["protocol"] == PLAN_SHA
        and contract["joint"] == old["fit"]["report"]
        and contract["selection"] == context["proof"]["selection"]
        and contract["teacher"] == context["proof"]["teacher"]
        and len(contract["rotated_sites"]) == len(rotated)
        and set(contract["rotated_sites"]) == set(rotated)
        and meta["objective"] == joint["objective"] == "joint"
        and meta["physics"] == joint["physics"] == physics
        and meta["runtime"] == joint["runtime"] == ident
        and meta["initial"] == joint["initial"]
        and contract["original_schedule"] == joint["contract"]["schedule"]
        and contract["updates"] == joint["contract"]["updates"] == 232
        and contract["normalization_years"] == joint["contract"]["normalization_years"] == 6
        and all(
            meta[k] == joint[k]
            for k in (
                "roster",
                "starting",
                "network",
                "arms",
                "task",
                "mode",
                "variant",
                "parameters",
                "epochs",
                "rate",
                "batch",
            )
        )
        and all(contract[k] == joint["contract"][k] for k in ("years", "total_years", "coefficients"))
        and contract["total_years"] == 9840
        and meta["completed"] == ck["step"] == 232
        and ck["network"] == old["fit"]["network"]
        and digest(fit / meta["checkpoints"]["232"]["file"]) == ck["weights"],
        "B18 final rotated checkpoint, identical B10 training exposure and reference identities",
    )
    active = set(context["data"].rows)
    proof = b16.training_proof(meta, ck, active, context["train"], "joint", seed)
    proof.update(kind="rotate", joint=old["fit"], receipt=digest(fit / "complete.json"))
    strict = shared_assess.fingerprint("rooted", ck, physics, scripts(rooted_assess.Rooted.sources))
    signed = shared_assess.fingerprint("signed_rooted", ck, physics, scripts(signed_audit.SOURCES))
    shared_assess.guard("train", strict, None)
    return fit, meta, proof, strict, signed


def physical_entry(context, group, site):
    if group == "legacy":
        entry, row = context["legacy"][site]
        return entry, row
    return context["teacher"][site], context["data"].rows[site]


def admitted_status(context, group, site):
    entry, row = physical_entry(context, group, site)
    if entry["status"] == "admitted":
        verify(row["status"] == "admitted", "B18 admitted physical site")
        return "physically_admitted"
    return entry["status"]


def failure(context, group, site):
    entry, row = physical_entry(context, group, site)
    return dict(
        group=group, status=entry["status"], reason=entry.get("reason") or entry["status"], prior=row, receipt=entry
    )


def case_for(context, group, site):
    data = context["data"]
    case = data.case(site, 6)
    if group == "legacy":
        _, row = context["legacy"][site]
        verify(all(data.rows[site].get(k) == v for k, v in row.items()), "B18 legacy compact case identity")
    verify(int(case.state.clock) == 35040 and len(case.days.end_clock) == 2190, "B18 six-year restart and clock")
    return case


def ordinary_labels(context, site, case):
    _, _, folder, row = context["data"].paths[(site, 6)]
    actual, configs, proof = {}, {}, {}
    for arm in daily_fit.FIT_ARMS:
        params, z = shared_data.reference(folder, row, case, arm)
        _, expected, config = training_secants.intervention(case, arm)
        np.testing.assert_array_equal(params, expected)
        actual[arm] = np.asarray(z["obs"])
        configs[arm] = config
        proof[arm] = dict(report=row["report"], daily=row["arms"][arm], parameters=params.tolist())
    return actual, configs, proof


def supplement_location(root, context, group, site, proof):
    entry, _ = physical_entry(context, group, site)
    if group == "legacy":
        folder = context["directions"] / site
        verify(read_json(folder / "receipt.json") == entry, "B18 legacy direction receipt")
        report_digest = entry["run_sha256"]
        report = read_json(folder / "run.json", report_digest)
        verify(
            report["directions"]["base"]["report"] == proof["base"]["report"]
            and report["directions"]["base"]["daily"] == proof["base"]["daily"]
            and report["arms"]["base"]["readout_control"]["exact"]
            and not report["failures"],
            "B18 legacy ordinary zero-control",
        )
    else:
        folder = (Path(root) / entry["folder"]).resolve()
        verify(folder.is_relative_to((Path(root) / BASE).resolve()), "B18 teacher directory")
        report_digest = entry["report"]
        report = read_json(folder / "run.json", report_digest)
        verify(set(entry["arms"]) == set(SUPPLEMENT), "B18 teacher seven admitted arms")
    return folder, report_digest, report, entry


def read_labels(root, context, group, site, case):
    """Read the original ordinary case and the six supplemental single-parameter arms."""
    actual, configs, proof = ordinary_labels(context, site, case)
    folder, report_digest, report, entry = supplement_location(root, context, group, site, proof)
    for arm in SUPPLEMENT:
        changed, parameters, config = training_secants.intervention(case, arm)
        if group == "legacy":
            z, receipt = daily_fit.labels(folder, case.origin, arm, case.days)
            verify(
                receipt["report"] == report_digest and receipt["daily"] == entry["arms"][arm],
                "B18 legacy label receipt",
            )
        else:
            from . import bridge_direction_reference as reference

            actual_params, z = reference.read(root, {"sites": context["teacher"]}, site, arm, case)
            receipt = dict(report=report_digest, daily=entry["arms"][arm], name=arm, parameters=actual_params.tolist())
        np.testing.assert_array_equal(parameters, receipt["parameters"])
        np.testing.assert_array_equal(changed.site.arjv, case.site.arjv)
        np.testing.assert_array_equal(changed.site.arjv, report["arms"][arm]["arjv"])
        if arm == "base":
            # Keep the original ordinary baseline used by B16 after the new
            # physical replay has passed its registered consistency gate.
            np.testing.assert_allclose(z["obs"], actual["base"], atol=0.0 if group == "legacy" else 1e-8, rtol=0)
            np.testing.assert_array_equal(z["obs"][:, 0] == 0, actual["base"][:, 0] == 0)
            proof["supplement_base"] = receipt
        else:
            actual[arm] = np.asarray(z["obs"])
            configs[arm] = config
            proof[arm] = receipt
    verify(
        set(actual) == set(configs) == set(ARMS)
        and all(x.shape == (2190, 6) and np.isfinite(x).all() for x in actual.values()),
        "B18 eleven six-year physical configurations",
    )
    return actual, configs, proof


def evaluate_forecasts(case, predictors, folder):
    predicted = {b: {} for b in BACKENDS}
    attempts, configs = {}, {}
    for backend in BACKENDS:
        (folder / backend).mkdir(parents=True)
    for arm in ARMS:
        changed, params, configs[arm] = training_secants.intervention(case, arm)
        outcomes, entry = {}, {}
        for backend in BACKENDS:
            outcomes[backend] = fields, final, result = weak.attempt(predictors[backend], changed, params)
            entry[backend] = result
            weak.persist(folder / backend, arm, fields, final, result)
            if fields is not None:
                predicted[backend][arm] = fields["obs"]
        entry["comparison"] = weak.overlap(**outcomes)
        attempts[arm] = entry
    return predicted, attempts, configs


def metrics(actual, predicted):
    """B16's weighted central secants and half-contrasts, restricted to the eleven-arm design."""
    verify(set(actual) == set(ARMS) and set(predicted) <= set(ARMS), "B18 configured observation roster")
    physical = independent.project(actual, complete=False)
    forecast = independent.project(predicted, complete=False)
    central, norms, arrays = {}, {}, {}
    for window in independent.WINDOWS:
        a, b = physical[window], forecast[window]
        sigma = independent.normalize(a["base"])
        central[window], norms[window] = {}, {}
        arrays[window + ".sigma"] = sigma
        for label, observations in (("physical", a), ("forecast", b)):
            arrays.update({f"{window}.{label}.{arm}": values for arm, values in observations.items()})
        for axis, (minus, plus, h) in PAIRS.items():
            ref = (a[plus] - a[minus]) / (2 * h * sigma)
            norms[window][axis] = float(np.linalg.norm(ref))
            arrays[f"{window}.physical.secant.{axis}"] = ref
            if not {minus, plus} <= b.keys():
                continue
            pred = (b[plus] - b[minus]) / (2 * h * sigma)
            error = float(np.linalg.norm(pred - ref))
            central[window][axis] = dict(
                weighted_l2_error=error,
                weighted_half_contrast_l2_error=h * error,
                physical_norm=norms[window][axis],
                forecast_norm=float(np.linalg.norm(pred)),
                **independent.contrast(ref, pred),
            )
            arrays[f"{window}.forecast.secant.{axis}"] = pred
    arrays.update({"physical.daily." + arm: value for arm, value in actual.items()})
    arrays.update({"forecast.daily." + arm: value for arm, value in predicted.items()})
    return dict(
        status="admitted" if set(predicted) == set(ARMS) else "model_failed",
        central=central,
        physical_norm=norms,
        channels=training_secants.channel_responses(actual, predicted),
    ), arrays


def score(actual, predicted, dest):
    result, arrays = metrics(actual, predicted)
    return dict(**result, archive=package.save_npz(dest, arrays))


def record_site(args, context, group, site, predictors):
    if admitted_status(context, group, site) != "physically_admitted":
        return failure(context, group, site)
    case = case_for(context, group, site)
    folder = args.output / site
    predicted, attempts, configs = evaluate_forecasts(case, predictors, folder)
    actual, checked, proof = read_labels(args.root, context, group, site, case)
    verify(configs == checked, "B18 forecast and physical configuration identities")
    item = dict(
        group=group,
        status="physically_admitted",
        case=case.origin["case"],
        initial=case.origin["initial"],
        forcing=case.origin["forcing"],
        reference=proof,
        configuration=checked,
        arms=attempts,
    )
    for backend in BACKENDS:
        item[backend] = score(actual, predicted[backend], folder / f"{backend}-response.npz")
    print(group, site, *(f"{b}={len(predicted[b])}/11" for b in BACKENDS), flush=True)
    return item


def check_scope(record, context):
    verify(record["groups"] == context["groups"] and record["inputs"] == context["proof"], "B18 sealed inputs")
    expected = {site: group for group, sites in context["groups"].items() for site in sites}
    verify(set(record["sites"]) == set(expected), "B18 complete planned slots")
    for site, group in expected.items():
        item = record["sites"][site]
        verify(item["group"] == group, "B18 frozen group")
        if admitted_status(context, group, site) == "physically_admitted":
            verify(item["status"] == "physically_admitted" and set(item["arms"]) == set(ARMS), "B18 admitted arm set")
        else:
            verify(item == failure(context, group, site), "B18 inherited physical failure")


def summary(record):
    output = {}
    for group, sites in record["groups"].items():
        items = [record["sites"][s] for s in sites]
        admitted = [r for r in items if r["status"] == "physically_admitted"]
        group_summary = output[group] = dict(planned=len(items), physically_admitted=len(admitted))
        for backend in BACKENDS:
            attempts = [entry[backend] for item in admitted for entry in item["arms"].values()]
            group_summary[backend] = dict(
                complete_sites=sum(r[backend]["status"] == "admitted" for r in admitted),
                attempted=len(attempts),
                ok=sum(a["status"] == "ok" for a in attempts),
                failed=sum(a["status"] == "failed" for a in attempts),
                negative_days=sum(len(a.get("negative", [])) for a in attempts),
            )
    return output


def seal(kind, seed, report_digest):
    return dict(run=report_digest, group="train", kind=kind, seed=seed)


def run(args):
    wall, cpu = perf_counter(), process_time()
    verify(
        args.output.resolve() == forecast_path(args.root, args.kind, args.seed).resolve() and not args.output.exists(),
        "registered fresh B18 forecast",
    )
    proc, ident, worktree = b16.environment(args)
    context = load_inputs(args.root, ident)
    source = source_ids(args.kind)
    record = dict(
        **identity(args),
        format=1,
        group="train",
        kind=args.kind,
        seed=args.seed,
        environment=ENV,
        runtime=ident,
        worktree=worktree,
        source=source,
        plan=protocol_digest(),
        inputs=context["proof"],
        groups=context["groups"],
        parameters=list(PARAMS),
        channels=list(OBS),
        arms=list(ARMS),
        sites={},
        builds={},
    )
    fit, meta, proof, strict, signed = fit_identity(args.root, context, ident, record["physics"], args.kind, args.seed)
    record.update(fit_path=str(fit), training=proof, candidate=strict, signed_candidate=signed)
    predictors = seed_assess.predictors(fit, meta, strict["fit"], record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    for group, sites in context["groups"].items():
        for site in sites:
            record["sites"][site] = record_site(args, context, group, site, predictors)
            record.update(
                cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, peak_mib=proc.memory_info().peak_wset / 2**20
            )
            verify(record["peak_mib"] < 3072, "B18 3 GiB evaluation memory limit")
            write(args.output / "run.json", record)
    check_scope(record, context)
    final = load_inputs(args.root, ident)
    verify(
        final["proof"] == context["proof"]
        and final["groups"] == context["groups"]
        and fit_identity(args.root, final, ident, record["physics"], args.kind, args.seed)
        == (fit, meta, proof, strict, signed)
        and source_ids(args.kind) == source
        and protocol_digest() == record["plan"],
        "B18 forecast inputs, source, model or plan changed",
    )
    record.update(summary=summary(record), cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)
    write(args.output / "run.json", record)
    write(args.output / "complete.json", seal(args.kind, args.seed, digest(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
