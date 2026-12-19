"""Retrospective local projection of the archived clean no-change residual.

This is a small NumPy diagnostic of saved predictions/Jacobians. It does not
call either model, run an inversion, or select parameters for a new run.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import scipy

from . import confirm_protocol as protocol
from . import daily_inverse as inverse
from . import error_metric as metric
from . import shared_transfer as transfer
from .compact_audit import PARAMS, read_json, require, sha
from .confirm_summary import read_daily
from .fit_horizon import write

# Published identities in CONFIRM_RESULTS.md and the original frozen protocol.
TAG = "base-noise0"
SELECTION = "3ef8b59ee1f550097f663d0090fb8af2c668799e855dd7a62c5f0e23f1aa11b6"
LABELS = "c24f4aae8e3a00a3d6e9e86f24170c52ee311b4bbcfbf1152a0fa8b1919dd346"
INPUTS = "3fee8dffe27ae9315044a42b0fae5f9a7d1dea7d261e1c8953f237581d9cf9a4"
RUN = {
    "main": "618c8de9c9ae11c9fad79b66ca8159e969ecf6ee7bd0b3add89ee9871cdb706e",
    "metric": "93c42e8cc740878a7f533b7ea846ae553a9e3cb912d004f352953d77ef52a046",
}
AUDIT = "a6f3ebbcdaeb6e8e7dde786a066cac80b7912f73c15593aae7b918351ac7049b"
AUDIT_METHOD = {"main": "main", "metric": "metric_estimator"}


def energy(vector):
    return float(vector @ vector)


def reduction_fraction(before, after):
    return None if before == 0.0 else 1.0 - after / before


def cosine(left, right):
    length = np.linalg.norm(left) * np.linalg.norm(right)
    return None if length == 0.0 else float(np.clip(left @ right / length, -1.0, 1.0))


def local_projection(residual, design, final_delta, bounds):
    """Orthogonal projection and minimum-norm least squares in multiplier coordinates."""
    residual = np.asarray(residual, dtype=np.float64)
    design = np.asarray(design, dtype=np.float64)
    require(
        residual.ndim == 1
        and design.shape == (len(residual), 4)
        and np.isfinite(residual).all()
        and np.isfinite(design).all(),
        "local projection dimensions or values",
    )
    u, singular, vh = np.linalg.svd(design, full_matrices=False)
    rank = int(np.count_nonzero(singular > np.finfo(np.float64).eps * max(design.shape) * singular[0]))
    coefficients = u[:, :rank].T @ residual
    delta = -(vh[:rank].T @ (coefficients / singular[:rank]))
    projected = design @ delta
    remainder = residual + projected
    total = energy(residual)
    explained = energy(projected)
    remaining = energy(remainder)
    np.testing.assert_allclose(explained + remaining, total, rtol=1e-10, atol=1e-12)
    final_energy = energy(residual + design @ final_delta)
    return dict(
        rank=rank,
        singular_values=singular.tolist(),
        condition=float(singular[0] / singular[-1]) if rank == 4 else None,
        initial_energy=total,
        projected_energy=explained,
        remaining_energy=remaining,
        explained_fraction=None if total == 0.0 else explained / total,
        initial_half_squared_cost=total / 2,
        initial_gradient_inf=float(abs(design.T @ residual).max()),
        linear_delta=delta.tolist(),
        linear_delta_norm=float(np.linalg.norm(delta)),
        linear_max_abs_percent=float(np.max(abs(delta)) * 100),
        linear_q_within_bounds=bool(np.all((1 + delta >= bounds[0]) & (1 + delta <= bounds[1]))),
        cosine_linear_to_final=cosine(delta, final_delta),
        linearized_reduction_at_archived_final_delta=reduction_fraction(total, final_energy),
    )


def diagnose(predicted, jacobian, target, sigma, final_deltas, lower, prior, bounds):
    """Nominal and whitened observation projections, plus the actual augmented objective."""
    predicted = np.asarray(predicted, dtype=np.float64)
    jacobian = np.asarray(jacobian, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    require(
        predicted.shape == target.shape == sigma.shape == (78,)
        and jacobian.shape == (78, 4)
        and np.isfinite(sigma).all()
        and np.all(sigma > 0),
        "confirmation projection shape or scales",
    )
    r = (predicted - target) / sigma
    a = jacobian / sigma[:, None]
    rw, aw = metric.whiten(predicted, jacobian, target, sigma, lower)
    augmented_r = np.r_[rw, np.zeros(4)]
    augmented_a = np.vstack((aw, np.diag(1 / prior)))
    ordinary = local_projection(r, a, final_deltas["main"], bounds)
    whitened_only = local_projection(rw, aw, final_deltas["metric"], bounds)
    augmented = local_projection(augmented_r, augmented_a, final_deltas["metric"], bounds)
    regularized_delta = np.asarray(augmented["linear_delta"])
    return dict(
        nominal=ordinary,
        whitened_observation_only=whitened_only,
        whitened_with_prior=augmented,
        nominal_initial_rms_in_sigma=float(np.linalg.norm(r) / np.sqrt(len(r))),
        whitened_initial_rms=float(np.linalg.norm(rw) / np.sqrt(len(rw))),
        observation_energy_reduction_at_augmented_delta=dict(
            nominal=reduction_fraction(energy(r), energy(r + a @ regularized_delta)),
            whitened=reduction_fraction(energy(rw), energy(rw + aw @ regularized_delta)),
        ),
    )


def completed(folder, method):
    record = read_json(folder / "run.json", RUN[method])
    receipt = read_json(folder / "complete.json")
    require(receipt == dict(run=RUN[method], group="confirm") and record["complete"] is True, "completion")
    require(
        record["contract"]["method"] == method
        and record["physics"] == protocol.PHYSICS
        and record["parameter_names"] == list(PARAMS)
        and record["channels"] == list(inverse.CHANNELS)
        and record["runtime"]["backend"] == "cpu"
        and record["runtime"]["x64"] is True,
        "archived inverse identity",
    )
    return record


def frozen_contract(runs, audit):
    main, weighted = (runs[k]["contract"] for k in RUN)
    differing = {"method", "prior", "cpu"}
    require(
        {k: v for k, v in main.items() if k not in differing}
        == {k: v for k, v in weighted.items() if k not in differing},
        "different archived contracts",
    )
    require(
        main["group"] == "confirm"
        and main["winner"] == "roots_joint"
        and main["selection"] == audit["selection"] == SELECTION
        and main["labels"] == audit["labels"] == LABELS
        and main["inputs"] == audit["inputs"] == INPUTS
        and main["freeze"] == audit["frozen"] == protocol.FREEZE
        and main["metric"] == audit["metric"] == protocol.MOMENT
        and main["candidate"] == audit["candidate"]
        and main["candidate"]["fit"]["weights"] == protocol.WEIGHTS
        and main["candidate"]["fit"]["step"] == 730
        and main["trials"] == audit["plan"]
        and main["prior"] is None
        and weighted["prior"] == metric.PRIOR.tolist()
        and main["bounds"] == [inverse.LOWER.tolist(), inverse.UPPER.tolist()]
        and main["days"] == transfer.DAYS == 1095
        and main["check_days"] == transfer.CHECK == 2190
        and main["budget"] == 40
        and TAG in main["tags"],
        "frozen confirmation identity",
    )
    roster = main["roster"]["rows"]
    sites = [r["site"] for r in roster]
    admitted = [r["site"] for r in roster if r["status"] == "admitted"]
    require(
        len(sites) == len(set(sites)) == audit["physical"]["scheduled_sites"] == 16
        and sites == list(main["trials"]) == [r["site"] for r in audit["physical"]["sites"]]
        and admitted == main["sites"]
        and len(admitted) == audit["physical"]["admitted_sites"] == 15,
        "confirmation denominator",
    )
    for method, key in AUDIT_METHOD.items():
        require(
            sites == list(runs[method]["sites"])
            and audit[key]["run"] == RUN[method]
            and audit[key]["contract"] == runs[method]["contract"],
            "original audit/run linkage",
        )
    for name, digest in audit["source"]["scripts"].items():
        require(sha(Path(__file__).with_name(name + ".py")) == digest, f"original audit source: {name}")
    for name in ("daily_inverse", "error_metric", "confirm_protocol", "confirm_inverse"):
        require(
            sha(Path(__file__).with_name(name + ".py")) == main["source"][name],
            f"original inverse source: {name}",
        )
    return main


def clean_label(panel, row, trial, entries):
    """Read only the admitted base label and its existing provenance receipts."""
    site = row["site"]
    folder = panel / "labels" / site
    meta = read_json(folder / "run.json", row["run"])
    receipt = read_json(panel / "receipts" / f"{site}.json", row["case_receipt"])
    params = np.asarray(receipt["checks"]["parameters"])
    np.testing.assert_array_equal(trial["multipliers"]["base"], np.ones(4))
    np.testing.assert_array_equal(meta["arms"]["base"]["parameters"], params)
    np.testing.assert_array_equal(meta["arms"]["base"]["multipliers"], np.ones(4))
    require(
        meta["origin"]["case"] == row["case"] and meta["arms"]["base"]["sha"] == row["arms"]["base"],
        "base label provenance",
    )
    reference = dict(report=row["run"], daily=row["arms"]["base"], name="base", parameters=params.tolist())
    for entry in entries.values():
        require(
            entry["base_reference"] == reference
            and entry["case"] == meta["origin"]["case"]
            and entry["initial"] == meta["origin"]["initial"]
            and entry["weather"] == meta["origin"]["weather"],
            "paired baseline case provenance",
        )
        np.testing.assert_array_equal(entry["baseline"], params)
    daily = read_daily(folder / "base.npz", row["arms"]["base"])
    return transfer.project(daily[: transfer.DAYS]), params, reference


def audit_target(entry, row, audit, trial, clean, params, reference, method):
    observation = row["observations"]
    sigma = row["sigma"]
    require(
        row["status"] == audit["status"] == "ok"
        and row["arm"] == audit["arm"] == "base"
        and row["noise"] == audit["noise"] == 0
        and row["seed"] == trial["seeds"]["base"]
        and row["reference"] == audit["reference"] == reference
        and row["archive"] == audit["archive"]
        and row["baseline_physical"]["objective"] == audit["baseline"]["objective"] == 0.0,
        "clean no-change target",
    )
    np.testing.assert_allclose(observation, clean, atol=transfer.ATOL, rtol=transfer.RTOL)
    np.testing.assert_allclose(sigma, inverse.normalize(clean), atol=transfer.ATOL, rtol=transfer.RTOL)
    q = np.asarray(row["diagnostics"]["q"])
    np.testing.assert_array_equal(row["expected"], np.ones(4))
    np.testing.assert_array_equal(q, audit["q"])
    np.testing.assert_array_equal(row["physical_parameters"], q * params)
    np.testing.assert_array_equal(row["relative_error_percent"], (q - 1) * 100)
    np.testing.assert_allclose(
        row["fitted_physical"]["objective"], audit["fitted"]["objective"], rtol=transfer.RTOL, atol=transfer.ATOL
    )
    require(
        np.all(q >= inverse.LOWER)
        and np.all(q <= inverse.UPPER)
        and entry["status"] == "ok"
        and row["diagnostics"]["cost"] == audit["solver"]["final_cost"],
        f"{method} archived final parameters",
    )
    return q - 1


def initial_check(result, item, audit):
    first = item["diagnostics"]["history"][0]
    np.testing.assert_array_equal(first["q"], np.ones(4))
    calc = np.array([result["initial_half_squared_cost"], result["initial_gradient_inf"]])
    saved = np.array([first["cost"], first["grad_inf"]])
    np.testing.assert_allclose(calc, saved, rtol=1e-10, atol=1e-10)
    require(first["cost"] == audit["solver"]["initial_cost"], "original initial cost")
    return dict(
        saved_cost=first["cost"],
        saved_grad_inf=first["grad_inf"],
        absolute_cost_difference=float(abs(calc[0] - saved[0])),
        absolute_grad_inf_difference=float(abs(calc[1] - saved[1])),
    )


def station(panel, roster, contract, entries, audited, lower):
    site = roster["site"]
    if roster["status"] != "admitted":
        for method in RUN:
            require(
                entries[method]["status"] == "physical_" + roster["status"]
                and not entries[method].get("results")
                and audited[method]["status"] == "physical_unavailable"
                and roster["reason"] == entries[method]["reason"] == audited[method]["reason"],
                "retained physical failure",
            )
        return dict(site=site, status="physical_unavailable", physical_status=roster["status"], reason=roster["reason"])
    trial = contract["trials"][site]
    clean, params, reference = clean_label(panel, roster, trial, entries)
    items = {method: entries[method]["results"][TAG] for method in RUN}
    final = {
        method: audit_target(entries[method], items[method], audited[method], trial, clean, params, reference, method)
        for method in RUN
    }
    for name in ("initial_projection", "initial_jacobian"):
        np.testing.assert_array_equal(entries["main"][name], entries["metric"][name])
    for name in ("observations", "sigma"):
        np.testing.assert_array_equal(items["main"][name], items["metric"][name])
    result = diagnose(
        entries["main"]["initial_projection"],
        entries["main"]["initial_jacobian"],
        items["main"]["observations"],
        items["main"]["sigma"],
        final,
        lower,
        metric.PRIOR,
        np.asarray(contract["bounds"]),
    )
    objective = {"main": "nominal", "metric": "whitened_with_prior"}
    for method, key in objective.items():
        result[key]["initial_check"] = initial_check(result[key], items[method], audited[method])
        first = items[method]["diagnostics"]["history"][0]["diagnostic"]
        data = result[key] if method == "main" else result["whitened_observation_only"]
        np.testing.assert_allclose(data["singular_values"], first["singular"], rtol=1e-10, atol=1e-10)
        require(data["rank"] == first["rank"], "initial Jacobian rank check")
    result["archived_final"] = {
        method: dict(
            delta=delta.tolist(),
            delta_norm=float(np.linalg.norm(delta)),
            max_abs_parameter_deviation_percent=float(np.max(abs(delta)) * 100),
            active_bounds=items[method]["diagnostics"]["at_bound"],
            internal_cost=items[method]["diagnostics"]["cost"],
            clean_physical_cost=audited[method]["fitted"]["objective"],
        )
        for method, delta in final.items()
    }
    return dict(site=site, status="ok", base_reference=reference, case_receipt_sha256=roster["case_receipt"], **result)


def distribution(values):
    data = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if len(data) == 0:
        return dict(n=0)
    return dict(
        n=len(data),
        min=float(data.min()),
        p10=float(np.quantile(data, 0.1)),
        median=float(np.median(data)),
        p90=float(np.quantile(data, 0.9)),
        max=float(data.max()),
    )


def summarize(rows):
    admitted = [r for r in rows if r["status"] == "ok"]
    summary = dict(
        scheduled=len(rows),
        diagnosed=len(admitted),
        nominal_initial_rms_in_sigma=distribution(r["nominal_initial_rms_in_sigma"] for r in admitted),
        whitened_initial_rms=distribution(r["whitened_initial_rms"] for r in admitted),
    )
    for key in ("nominal", "whitened_observation_only", "whitened_with_prior"):
        projections = [r[key] for r in admitted]
        fractions = [p["explained_fraction"] for p in projections]
        cosines = [p["cosine_linear_to_final"] for p in projections]
        summary[key] = dict(
            explained_fraction=distribution(fractions),
            pooled_energy_fraction=reduction_fraction(
                sum(p["initial_energy"] for p in projections), sum(p["remaining_energy"] for p in projections)
            ),
            initial_half_squared_cost=distribution(p["initial_half_squared_cost"] for p in projections),
            linear_max_abs_percent=distribution(p["linear_max_abs_percent"] for p in projections),
            cosine_linear_to_final=distribution(cosines),
            positive_cosine=sum(v is not None and v > 0 for v in cosines),
            negative_cosine=sum(v is not None and v < 0 for v in cosines),
            full_rank=sum(p["rank"] == 4 for p in projections),
            condition=distribution(p["condition"] for p in projections),
            unconstrained_linear_q_within_bounds=sum(p["linear_q_within_bounds"] for p in projections),
        )
    summary["initial_objective_check"] = {
        key: dict(
            max_absolute_cost_difference=max(r[key]["initial_check"]["absolute_cost_difference"] for r in admitted),
            max_absolute_grad_inf_difference=max(
                r[key]["initial_check"]["absolute_grad_inf_difference"] for r in admitted
            ),
        )
        for key in ("nominal", "whitened_with_prior")
    }
    summary["archived_final"] = {
        method: dict(
            max_abs_parameter_deviation_percent=distribution(
                r["archived_final"][method]["max_abs_parameter_deviation_percent"] for r in admitted
            ),
            clean_physical_cost=distribution(r["archived_final"][method]["clean_physical_cost"] for r in admitted),
            any_active_bound=sum(any(r["archived_final"][method]["active_bounds"]) for r in admitted),
            positive_clean_physical_cost=sum(r["archived_final"][method]["clean_physical_cost"] > 0 for r in admitted),
        )
        for method in RUN
    }
    summary["observation_energy_reduction_at_augmented_delta"] = {
        key: distribution(r["observation_energy_reduction_at_augmented_delta"][key] for r in admitted)
        for key in ("nominal", "whitened")
    }
    return summary


def run(args):
    tick, cpu_start = perf_counter(), process_time()
    process = psutil.Process()
    process.cpu_affinity([args.cpu])
    threads = {
        key: os.environ.get(key) for key in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    require(all(v == "1" for v in threads.values()), "single-thread environment")
    shared = args.shared
    confirmation = shared / "confirmation"
    runs = {method: completed(confirmation / method, method) for method in RUN}
    audit = read_json(confirmation / "audit" / "report.json", AUDIT)
    contract = frozen_contract(runs, audit)
    moment_folder = shared / "error" / "roots_joint"
    lower, moment_sha = metric.load(moment_folder, contract["candidate"], contract["freeze"])
    moment = read_json(moment_folder / "run.json", protocol.MOMENT)
    require(
        moment_sha == protocol.MOMENT
        and moment["archive"] == audit["moment"]["archive"]
        and moment["training"] == audit["moment"]["training"]
        and moment["sites"] == audit["moment"]["sites"]
        and len(moment["sites"]) == 29,
        "frozen error moment identity",
    )
    targets = {
        method: {r["site"]: r for r in audit[key]["experiments"] if r["tag"] == TAG}
        for method, key in AUDIT_METHOD.items()
    }
    roster = contract["roster"]["rows"]
    require(all(list(v) == [r["site"] for r in roster] for v in targets.values()), "audit clean control denominator")
    rows = [
        station(
            confirmation / "panel",
            row,
            contract,
            {method: runs[method]["sites"][row["site"]] for method in RUN},
            {method: targets[method][row["site"]] for method in RUN},
            lower,
        )
        for row in roster
    ]
    report = dict(
        scope=TAG,
        selection=SELECTION,
        labels=LABELS,
        inputs=INPUTS,
        freeze=contract["freeze"],
        weights=contract["candidate"]["fit"]["weights"],
        physics=protocol.PHYSICS,
        archived_run_sha256=RUN,
        archived_run_git={method: runs[method]["git"] for method in RUN},
        archived_completion_sha256={method: sha(confirmation / method / "complete.json") for method in RUN},
        archived_audit_sha256=AUDIT,
        archived_moment_sha256=moment_sha,
        archived_moment_npz_sha256=moment["archive"],
        archived_moment_completion_sha256=sha(moment_folder / "complete.json"),
        parameter_names=list(PARAMS),
        prior=moment["prior"],
        bounds=contract["bounds"],
        units="parameter multipliers q and nominal observation sigma",
        stations=rows,
        summary=summarize(rows),
        runtime=dict(
            command=sys.argv,
            python=sys.executable,
            git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
            source_sha256=sha(Path(__file__)),
            numpy=np.__version__,
            scipy=scipy.__version__,
            affinity=process.cpu_affinity(),
            threads=threads,
            jax_imported="jax" in sys.modules,
        ),
    )
    require(not report["runtime"]["jax_imported"], "diagnostic unexpectedly imported JAX")
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / "report.json"
    write(destination, report)
    report["runtime"].update(
        cpu_s=process_time() - cpu_start, wall_s=perf_counter() - tick, peak_mib=transfer.peak_bytes(process) / 2**20
    )
    write(destination, report)
    write(args.output / "complete.json", dict(report=sha(destination), group=TAG))
    print("diagnosed", report["summary"]["diagnosed"], "of", report["summary"]["scheduled"], "report", sha(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu", default=18, type=int)
    run(parser.parse_args())
