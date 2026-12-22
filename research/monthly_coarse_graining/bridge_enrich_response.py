"""B23 three independent six-year CO2 forecasts at the frozen twenty training stations."""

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
BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/enrich")
PLAN = Path(__file__).with_name("BRIDGE_ENRICH_PROTOCOL.md")
PLAN_SHA = "8102b1fcb59ff4dee5eefcdca68acc6e873963a18b6a1f93042d1ea141e37a5d"
SELECTION = "94f0dd993bf1ebf3a209e199ee5477faaf60851e8f23ea9f66632be2413e4416"
KINDS = ("joint", "enrich")
SEEDS = (43, 71)
GROUPS = {"long": 8, "short": 12}
FACTORS = ("1.0", "1.1", "1.2")
YEARS = tuple(range(1963, 1969))
DAYS = 2190


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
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

from . import bridge_pair_assess as pair
from . import bridge_weak as b16
from . import compact_package as package
from . import seed_assess, shared_assess, shared_data, shared_score, training_secants
from . import weak_directions as weak
from .compact_audit import array_sha
from .compact_run import OBS, PARAMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import digest

BACKENDS = weak.BACKENDS
STOCK = shared_score.STOCK
UNITS = {name: "Mg dry matter ha-1" if i in STOCK else "g C m-2 yr-1" for i, name in enumerate(OBS)}


def protocol_digest():
    value = sha(PLAN.read_bytes())
    verify(value == PLAN_SHA, "registered B23 protocol")
    return value


def forecast_path(root, kind, seed):
    verify(kind in KINDS and seed in SEEDS, "B23 registered forecast")
    return Path(root) / BASE / "response" / kind / str(seed)


def source_ids(kind):
    from . import bridge_direction_plan, bridge_trace
    from . import bridge_enrich_reference as teacher

    source = pair.source_ids() | scripts(
        tuple(
            dict.fromkeys(
                (
                    *weak.SOURCES,
                    *teacher.SOURCES,
                    *bridge_trace.SOURCES,
                    *bridge_direction_plan.SOURCES,
                    "bridge_enrich_response",
                )
            )
        )
    )
    if kind == "enrich":
        from . import bridge_enrich_fit

        source |= scripts(bridge_enrich_fit.SOURCES)
    return source


def group_rosters(sites, extended, fit, teacher):
    all_sites, long, trained = set(sites), set(extended), set(fit)
    verify(
        len(all_sites) == len(sites) == 58
        and len(long) == len(extended) == 8
        and len(trained) == len(fit) == 38
        and trained.isdisjoint(long)
        and trained | long <= all_sites
        and set(teacher) == all_sites,
        "B23 frozen ordinary training and diagnostic roster",
    )
    groups = dict(long=list(extended), short=sorted(all_sites - long - trained))
    verify(
        {k: len(v) for k, v in groups.items()} == GROUPS
        and all(
            teacher[s]["site"] == s and teacher[s]["role"] == "fit" and teacher[s]["group"] == "fit" for s in trained
        )
        and all(
            teacher[s]["site"] == s and teacher[s]["role"] == "diagnostic" and teacher[s]["group"] == g
            for g, members in groups.items()
            for s in members
        ),
        "B23 twenty diagnostic sites have not seen enriched CO2",
    )
    return groups


def load_inputs(root, ident):
    from . import bridge_enrich_reference as teacher
    from . import bridge_trace

    verify(teacher.BASE == BASE and teacher.PLAN_SHA == protocol_digest(), "B23 teacher plan")
    data = bridge_trace.inputs(root, ident)
    roster, selected = teacher.selection(root, ident, data)
    sites, proof = teacher.sealed(root, ident, data)
    groups = group_rosters(data.rows, roster["long"], roster["fit"], sites)
    verify(
        selected == proof["selection"] == SELECTION
        and set(roster["long"]) == set(data.extended)
        and groups["short"] == roster["short"]
        and set(proof) >= {"selection", "teacher", "verification"},
        "B23 frozen B18 roster and independently verified teacher",
    )
    return dict(data=data, groups=groups, fit_sites=roster["fit"], sites=sites, proof=proof, b18=selected)


def matched_training(meta, joint, ck, joint_ck, context, ident, physics, seed):
    contract, before = meta["contract"], joint["contract"]
    admitted = [s for s in context["fit_sites"] if context["sites"][s]["status"] == "admitted"]
    verify(
        meta["rotation"] == contract["rotation"] == "enrich"
        and contract["protocol"] == PLAN_SHA
        and contract["joint"] == joint_ck["report"]
        and contract["joint_protocol"] == before["protocol"]
        and all(contract[key] == context["proof"][key] for key in ("selection", "teacher", "verification"))
        and contract["rotated_sites"] == admitted
        and meta["runtime"] == joint["runtime"] == ident
        and meta["physics"] == joint["physics"] == physics
        and meta["completed"] == joint["completed"] == ck["step"] == joint_ck["step"] == 232
        and meta["control"] is joint["control"] is False
        and meta["objective"] == joint["objective"] == "joint"
        and meta["initial"] == joint["initial"]
        and all(
            meta[key] == joint[key]
            for key in (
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
        and all(
            contract[key] == before[key]
            for key in ("years", "total_years", "coefficients", "updates", "normalization_years", "seed")
        )
        and contract["seed"] == seed
        and contract["total_years"] == 9840
        and contract["schedule"] == contract["original_schedule"] == before["schedule"]
        and ck["network"] == joint_ck["network"] == meta["network"],
        "B23 same B10 training budget, concentration assignment and checkpoint",
    )


def fit_identity(root, context, ident, physics, kind, seed):
    fit = (Path(root) / pair.BASE / "fit/joint" / str(seed)).resolve()
    joint, active, joint_ck = pair.verified_fit(root, fit, "validation")
    verify(
        joint["runtime"] == ident
        and joint["physics"] == physics
        and joint["roster"]["rows"] == list(context["data"].rows.values())
        and active == context["data"].rows.keys()
        and digest(fit / joint["checkpoints"]["232"]["file"]) == joint_ck["weights"],
        "B23 original full B10 training roster and runtime",
    )
    meta, ck = joint, joint_ck
    if kind == "enrich":
        from . import bridge_enrich_fit

        fit = bridge_enrich_fit.location(root, "fit", seed).resolve()
        verify(fit == (Path(root) / BASE / "fit" / str(seed)).resolve(), "B23 enriched final fit location")
        meta = bridge_enrich_fit.verify_fit(root, fit)
        ck = shared_assess.provenance(fit, 232, meta["roster"])
        matched_training(meta, joint, ck, joint_ck, context, ident, physics, seed)
        verify(digest(fit / meta["checkpoints"]["232"]["file"]) == ck["weights"], "B23 enriched checkpoint bytes")
    else:
        verify(kind == "joint", "B23 B10 or enriched")
    proof = dict(
        fit=ck,
        receipt=digest(fit / "complete.json"),
        joint=joint_ck,
        roster=meta["roster"],
        starting=meta["starting"],
        contract=meta["contract"],
        source=meta["source"],
    )
    return fit, meta, ck, proof


def case_for(context, site):
    case = context["data"].case(site, 6)
    verify(int(case.state.clock) == 35040 and len(case.days.end_clock) == DAYS, "B23 original six-year restart")
    return case


def changed_cases(case, change_days):
    """Build the three independent cases and prove that only atmospheric CO2 changes."""
    import jax

    original = np.asarray(case.days.air.ccanopy)
    verify(original.shape == (DAYS, 48) and np.isfinite(original).all() and (original > 0).all(), "B23 native CO2 grid")
    cases, configs = {}, {}
    for key in FACTORS:
        factor = float(key)
        days = case.days if factor == 1.0 else change_days(case.days, factor)
        cc = np.asarray(days.air.ccanopy)
        np.testing.assert_array_equal(cc, original * factor)
        restored = days._replace(air=days.air._replace(ccanopy=case.days.air.ccanopy))
        jax.tree.map(np.testing.assert_array_equal, restored, case.days)
        seasonal = cc.reshape(len(YEARS), 365, 48)
        annual = seasonal[:, 0, 0]
        np.testing.assert_array_equal(seasonal, np.broadcast_to(annual[:, None, None], seasonal.shape))
        cases[key] = case._replace(days=days)
        configs[key] = dict(
            factor=factor,
            parameters=np.asarray(case.params).tolist(),
            arjv=float(case.site.arjv),
            co2_annual_ppm=annual.tolist(),
            co2_sha=array_sha(cc),
            clock_sha=array_sha(days.end_clock),
        )
    return cases, configs


def evaluate_forecasts(cases, predictors, folder):
    """All planned cases start independently; target labels are unavailable here."""
    verify(set(cases) == set(FACTORS), "B23 forecast concentration roster")
    predictions = {backend: {} for backend in BACKENDS}
    attempts = {}
    for backend in BACKENDS:
        (folder / backend).mkdir(parents=True)
    for key in FACTORS:
        case = cases[key]
        outcomes = {}
        entry = attempts[key] = {}
        for backend in BACKENDS:
            start, wall = process_time(), perf_counter()
            outcomes[backend] = fields, final, result = weak.attempt(predictors[backend], case, case.params)
            result.update(attempt_cpu_s=process_time() - start, attempt_wall_s=perf_counter() - wall)
            entry[backend] = result
            weak.persist(folder / backend, key, fields, final, result)
            if fields is not None:
                predictions[backend][key] = fields["obs"]
        entry["comparison"] = weak.overlap(**outcomes)
    return predictions, attempts


def read_labels(root, context, site, case):
    """Read the original base plus only independently available high-concentration labels."""
    from . import bridge_enrich_reference as teacher

    _, _, folder, original = context["data"].paths[(site, 6)]
    params, z = shared_data.reference(folder, original, case, "base")
    np.testing.assert_array_equal(params, case.params)
    np.testing.assert_array_equal(z["clock"], case.days.end_clock)
    verify(z["carbon.valid"].all(), "B23 original physical carbon")
    actual = {"1.0": np.asarray(z["obs"])}
    references = {"1.0": dict(status="admitted", report=original["report"], daily=original["arms"]["base"])}
    row = context["sites"][site]
    verify(original["status"] == "admitted" and row["role"] == "diagnostic", "B23 original diagnostic base")
    for key in FACTORS[1:]:
        arms = row["arms"].get(key, {})
        if "base" not in arms:
            references[key] = dict(status=row["status"], reason=row.get("reason") or "missing " + key + " base")
            continue
        params, z = teacher.read(root, row, case, float(key), "base")
        np.testing.assert_array_equal(params, case.params)
        np.testing.assert_array_equal(z["clock"], case.days.end_clock)
        verify(z["carbon.valid"].all(), "B23 verified high-CO2 physical carbon")
        actual[key] = np.asarray(z["obs"])
        references[key] = dict(status="admitted", report=row["report"], daily=arms["base"])
    verify(
        all(x.shape == (DAYS, len(OBS)) and np.isfinite(x).all() for x in actual.values())
        and (row["status"] != "admitted" or set(actual) == set(FACTORS) and row["zero_control"]),
        "B23 physical label and zero-control completeness",
    )
    return actual, references


def annual_values(obs):
    a = np.asarray(obs)
    verify(a.shape == (DAYS, len(OBS)) and np.isfinite(a).all(), "B23 six-year annual series")
    annual = a.reshape(len(YEARS), 365, len(OBS))
    return np.column_stack([annual[:, -1, i] if i in STOCK else annual[:, :, i].sum(1) for i in range(len(OBS))])


def annual_threshold(base):
    """B16 informative-response convention in annual flux and year-end stock units."""
    floor = np.array([v if i in STOCK else 365 * v for i, v in enumerate(shared_score.FLOOR)])
    return training_secants.SIGN_THRESHOLD * np.maximum(np.sqrt(np.mean(base**2, axis=0)), floor)


def error_stats(delta):
    if delta is None:
        return dict(mae=None, bias=None, rmse=None)
    return dict(mae=float(np.abs(delta).mean()), bias=float(delta.mean()), rmse=float(np.sqrt(np.mean(delta**2))))


def channel_score(actual, predicted, actual_change, predicted_change, threshold):
    """Annual absolute and response errors in the original unit, with undefineds preserved."""
    absolute = error_stats(predicted - actual if actual is not None and predicted is not None else None)
    response = error_stats(
        predicted_change - actual_change if actual_change is not None and predicted_change is not None else None
    )
    informative = None if actual_change is None else np.abs(actual_change) >= threshold
    same = (
        None if informative is None or predicted_change is None else np.sign(actual_change) == np.sign(predicted_change)
    )
    return dict(
        **{"absolute_" + k: v for k, v in absolute.items()},
        **{"response_" + k: v for k, v in response.items()},
        zero_mae=float(np.abs(actual_change).mean()) if actual_change is not None else None,
        physical_change=float(actual_change.mean()) if actual_change is not None else None,
        forecast_change=float(predicted_change.mean()) if predicted_change is not None else None,
        threshold=float(threshold),
        informative_years=int(informative.sum()) if informative is not None else None,
        small_change_years=int((~informative).sum()) if informative is not None else None,
        correct_years=int((informative & same).sum()) if same is not None else None,
        reversal_years=int((informative & (actual_change * predicted_change < 0)).sum()) if same is not None else None,
        zero_predicted_years=int((informative & (predicted_change == 0)).sum()) if same is not None else None,
    )


def scores(actual, forecast):
    verify(
        "1.0" in actual and set(actual) <= set(FACTORS) and set(forecast) <= set(FACTORS), "B23 scored concentrations"
    )
    physical = {k: annual_values(v) for k, v in actual.items()}
    modeled = {k: annual_values(v) for k, v in forecast.items()}
    threshold = annual_threshold(physical["1.0"])
    arrays = {"threshold": threshold}
    for label, daily, annual in (("physical", actual, physical), ("forecast", forecast, modeled)):
        arrays.update({f"{label}.daily.{key}": value for key, value in daily.items()})
        arrays.update({f"{label}.annual.{key}": value for key, value in annual.items()})
        if "1.0" in annual:
            arrays.update(
                {f"{label}.response.{key}": annual[key] - annual["1.0"] for key in FACTORS[1:] if key in annual}
            )
    result = {}
    for key in FACTORS:
        a, p = physical.get(key), modeled.get(key)
        d, q = arrays.get("physical.response." + key), arrays.get("forecast.response." + key)
        result[key] = {
            name: channel_score(
                None if a is None else a[:, i],
                None if p is None else p[:, i],
                None if d is None else d[:, i],
                None if q is None else q[:, i],
                threshold[i],
            )
            for i, name in enumerate(OBS)
        }
    return result, arrays


def record_site(args, context, group, site, predictors, change_days):
    case = case_for(context, site)
    cases, configs = changed_cases(case, change_days)
    start, wall = process_time(), perf_counter()
    folder = args.output / site
    predictions, attempts = evaluate_forecasts(cases, predictors, folder)
    actual, references = read_labels(args.root, context, site, case)
    receipt = context["sites"][site]
    result = dict(
        group=group,
        case=case.origin["case"],
        initial=case.origin["initial"],
        forcing=case.origin["forcing"],
        configuration=configs,
        teacher=receipt,
        zero_control=receipt["zero_control"],
        reference=references,
        attempts=attempts,
    )
    for backend in BACKENDS:
        metrics, arrays = scores(actual, predictions[backend])
        result[backend] = dict(metrics=metrics, archive=package.save_npz(folder / f"{backend}-response.npz", arrays))
    result.update(cpu_s=process_time() - start, wall_s=perf_counter() - wall)
    print(group, site, *(f"{b}={len(predictions[b])}/3" for b in BACKENDS), flush=True)
    return result


def check_scope(record, context):
    verify(
        record["groups"] == context["groups"]
        and record["inputs"] == context["proof"]
        and record["b18"] == context["b18"],
        "B23 concentration and source identity",
    )
    sites = {s: g for g, members in context["groups"].items() for s in members}
    verify(set(record["sites"]) == set(sites), "B23 all twenty planned sites")
    for site, group in sites.items():
        item, teacher = record["sites"][site], context["sites"][site]
        verify(
            item["group"] == group
            and item["teacher"] == teacher
            and item["zero_control"] == teacher["zero_control"]
            and set(item["configuration"]) == set(item["reference"]) == set(item["attempts"]) == set(FACTORS),
            "B23 frozen station and concentration slots",
        )


def summary(record):
    return {
        group: {
            backend: dict(
                planned_sites=len(sites),
                attempted=len(sites) * len(FACTORS),
                complete_sites=sum(
                    all(record["sites"][s]["attempts"][key][backend]["status"] == "ok" for key in FACTORS)
                    for s in sites
                ),
                arms_ok=sum(
                    record["sites"][s]["attempts"][key][backend]["status"] == "ok" for s in sites for key in FACTORS
                ),
                physical_complete=sum(record["sites"][s]["teacher"]["status"] == "admitted" for s in sites),
            )
            for backend in BACKENDS
        }
        for group, sites in record["groups"].items()
    }


def seal(kind, seed, run_digest):
    return dict(run=run_digest, group="train", kind=kind, seed=seed)


def storage(folder):
    paths = list(folder.rglob("*.npz"))
    return dict(files=len(paths), bytes=sum(p.stat().st_size for p in paths))


def run(args):
    from . import bridge_enrich_reference as teacher

    start, wall = process_time(), perf_counter()
    verify(
        args.output.resolve() == forecast_path(args.root, args.kind, args.seed).resolve() and not args.output.exists(),
        "registered fresh B23 forecast",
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
        runtime=ident,
        worktree=worktree,
        environment=ENV,
        source=source,
        plan=protocol_digest(),
        inputs=context["proof"],
        b18=context["b18"],
        groups=context["groups"],
        factors=list(FACTORS),
        years=list(YEARS),
        parameters=list(PARAMS),
        channels=list(OBS),
        sites={},
        builds={},
    )
    fit, meta, ck, proof = fit_identity(args.root, context, ident, record["physics"], args.kind, args.seed)
    record.update(fit_path=str(fit), training=proof, **seed_assess.fingerprints(ck, record["physics"]))
    predictors = seed_assess.predictors(fit, meta, ck, record["builds"])
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    for group, members in context["groups"].items():
        for site in members:
            record["sites"][site] = record_site(args, context, group, site, predictors, teacher.changed_days)
            record.update(
                cpu_s=process_time() - start,
                wall_s=perf_counter() - wall,
                peak_mib=proc.memory_info().peak_wset / 2**20,
            )
            write(args.output / "run.json", record)
    check_scope(record, context)
    final = load_inputs(args.root, ident)
    verify(
        final["proof"] == context["proof"]
        and final["groups"] == context["groups"]
        and fit_identity(args.root, final, ident, record["physics"], args.kind, args.seed) == (fit, meta, ck, proof)
        and source_ids(args.kind) == source
        and protocol_digest() == record["plan"],
        "B23 input, source or checkpoint changed",
    )
    record.update(
        summary=summary(record),
        storage=storage(args.output),
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", seal(args.kind, args.seed, digest(args.output / "run.json")))
    return record


if __name__ == "__main__":
    run(cli)
