"""Estimate four physical multipliers from a portable bundle and sparse monthly CSV."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_bundle, daily_inverse, hybrid_observe
from .compact_run import ENV, PARAMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

DEFAULT_LIMIT = 40
SOURCES = ("hybrid_estimate", *hybrid_observe.SOURCES)


class SparsePredictor:
    """Project the prepared observation operator onto the requested CSV rows."""

    def __init__(self, observer, sparse):
        self.observer = observer
        self.sparse = hybrid_observe.validate_sparse(sparse, len(observer.years) * 12 * len(hybrid_observe.VARIABLES))
        self.evaluations = []

    def select(self, evaluation):
        pred = evaluation.estimate.reshape(-1)[self.sparse.index]
        jac = evaluation.jacobian_multiplier.reshape(-1, 4)[self.sparse.index]
        return pred, jac

    def __call__(self, q):
        t, c = perf_counter(), process_time()
        evaluation, timing = self.observer.evaluate(q)
        pred, jac = self.select(evaluation)
        self.evaluations.append(evaluation)
        # daily_inverse.solve consumes the synchronized call's CPU time at
        # the top level. Compilation and adapter overhead are recorded too.
        return (pred, jac), dict(
            **timing["call"], build=timing["build"], adapter_cpu_s=process_time() - c, adapter_wall_s=perf_counter() - t
        )

    def at(self, q):
        for evaluation in reversed(self.evaluations):
            if np.array_equal(evaluation.scale, q):
                return evaluation
        raise ValueError("solver returned parameters without an evaluated trajectory")


def coordinates(observer, q, limit, prior):
    q = np.asarray(q, dtype=np.float64)
    verify(
        q.shape == (4,)
        and np.isfinite(q).all()
        and np.all(q >= daily_inverse.LOWER)
        and np.all(q <= daily_inverse.UPPER),
        "initial multipliers outside original bounds",
    )
    verify(type(limit) is int and 0 < limit <= DEFAULT_LIMIT, "evaluation budget must be 1 to 40")
    verify(prior is None or (np.ndim(prior) == 0 and np.isfinite(prior) and prior > 0), "positive finite prior scale")
    return observer.scale(q)


def diagnostics(predictor, evaluation, prior):
    estimate, jac = predictor.select(evaluation)
    sparse = predictor.sparse
    residual = (estimate - sparse.value) / sparse.sigma
    normalized = jac / sparse.sigma[:, None]
    gradient = normalized.T @ residual
    data = 0.5 * float(residual @ residual)
    prior_cost = 0.0
    if prior is not None:
        delta = evaluation.scale - 1.0
        prior_cost = 0.5 * float((delta / prior) @ (delta / prior))
        gradient = gradient + delta / prior**2
    condition = daily_inverse.condition(normalized)
    verify(np.isfinite(data + prior_cost) and np.isfinite(gradient).all(), "nonfinite inverse diagnostic")
    return dict(
        scale=evaluation.scale.tolist(),
        physical_parameters=(evaluation.scale * predictor.observer.params).tolist(),
        data_cost=data,
        prior_cost=prior_cost,
        cost=data + prior_cost,
        rms_in_sigma=float(np.sqrt(np.mean(residual**2))),
        gradient_inf=float(np.max(np.abs(gradient))),
        gradient_multiplier=gradient.tolist(),
        gradient_physical=(gradient / predictor.observer.params).tolist(),
        diagnostic=condition,
        local_rank=condition["rank"],
        rank_deficient=condition["rank"] < 4,
    )


def estimate(observer, sparse, q0, limit=DEFAULT_LIMIT, prior=None):
    """Use the existing bounded TRF solver with the admitted monthly operator."""
    q0 = coordinates(observer, q0, limit, prior)
    predictor = SparsePredictor(observer, sparse)
    verify(len(predictor.sparse.index) >= 4, "four or more observation rows are required for four parameters")
    result = daily_inverse.solve(predictor, predictor.sparse.value, predictor.sparse.sigma, q0, limit, prior)
    verify(
        0 < result["executions"] == len(predictor.evaluations) <= limit and result["residual_requests"] <= limit,
        "solver execution budget",
    )
    for row, evaluation in zip(result["history"], predictor.evaluations, strict=True):
        np.testing.assert_array_equal(row["q"], evaluation.scale)
    initial = predictor.evaluations[0]
    final = predictor.at(np.asarray(result["q"]))
    before = diagnostics(predictor, initial, prior)
    after = diagnostics(predictor, final, prior)
    np.testing.assert_allclose(result["history"][0]["cost"], before["cost"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["cost"], after["cost"], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(result["q"], final.scale)
    build_cpu = sum(
        sum(row["build"][stage]["cpu_s"] for stage in ("lower", "compile"))
        for row in result["history"]
        if not row["build"].get("reused")
    )
    build_wall = sum(
        sum(row["build"][stage]["wall_s"] for stage in ("lower", "compile"))
        for row in result["history"]
        if not row["build"].get("reused")
    )
    adapter_cpu = sum(row["adapter_cpu_s"] for row in result["history"])
    adapter_wall = sum(row["adapter_wall_s"] for row in result["history"])
    timing = dict(
        compile_cpu_s=build_cpu,
        compile_wall_s=build_wall,
        model_call_cpu_s=result["evaluation_cpu_s"],
        model_call_wall_s=sum(row["wall_s"] for row in result["history"]),
        adapter_cpu_s=adapter_cpu,
        adapter_wall_s=adapter_wall,
        solver_cpu_s=result["cpu_s"],
        solver_wall_s=result["wall_s"],
        reused_executions=sum(bool(row["build"].get("reused")) for row in result["history"]),
    )
    return (
        dict(
            requested_initial_scale=q0.tolist(),
            initial=before,
            final=after,
            prior_sigma=prior,
            limit=limit,
            solver=result,
            success=result["status"] > 0,
            budget_exhausted=result["status"] == 0,
            timings=timing,
        ),
        initial,
        final,
    )


def prediction_packet(observer, sparse, initial, final):
    return dict(
        year=observer.years,
        month=np.arange(1, 13),
        index=sparse.index,
        observation=sparse.value,
        sigma=sparse.sigma,
        baseline_parameters=observer.params,
        initial_scale=initial.scale,
        final_scale=final.scale,
        initial_parameters=initial.scale * observer.params,
        final_parameters=final.scale * observer.params,
        lower_scale=daily_inverse.LOWER,
        upper_scale=daily_inverse.UPPER,
        initial_estimate=initial.estimate,
        final_estimate=final.estimate,
        initial_jacobian_multiplier=initial.jacobian_multiplier,
        final_jacobian_multiplier=final.jacobian_multiplier,
        initial_jacobian_physical=initial.jacobian_physical,
        final_jacobian_physical=final.jacobian_physical,
        initial_selected=initial.estimate.reshape(-1)[sparse.index],
        final_selected=final.estimate.reshape(-1)[sparse.index],
        initial_standardized_residual=(initial.estimate.reshape(-1)[sparse.index] - sparse.value) / sparse.sigma,
        final_standardized_residual=(final.estimate.reshape(-1)[sparse.index] - sparse.value) / sparse.sigma,
    )


def output_files(dest, observer, sparse, initial, final, report):
    packet = prediction_packet(observer, sparse, initial, final)
    archive = package.save_npz(dest / "estimate.npz", packet)
    with (dest / "parameters.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "parameter",
                "unit",
                "baseline",
                "lower_scale",
                "upper_scale",
                "initial_scale",
                "final_scale",
                "initial_physical",
                "final_physical",
                "active_bound",
            )
        )
        for i, name in enumerate(PARAMS):
            writer.writerow(
                (
                    name,
                    hybrid_observe.PARAM_UNITS[i],
                    observer.params[i],
                    daily_inverse.LOWER[i],
                    daily_inverse.UPPER[i],
                    initial.scale[i],
                    final.scale[i],
                    packet["initial_parameters"][i],
                    packet["final_parameters"][i],
                    report["solver"]["at_bound"][i],
                )
            )
    with (dest / "observations.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                *hybrid_observe.INPUT_COLUMNS,
                "unit",
                "initial_prediction",
                "final_prediction",
                "initial_standardized_residual",
                "final_standardized_residual",
            )
        )
        for i, index in enumerate(sparse.index):
            year, month, channel = np.unravel_index(index, (len(observer.years), 12, len(hybrid_observe.VARIABLES)))
            writer.writerow(
                (
                    observer.years[year],
                    month + 1,
                    hybrid_observe.VARIABLES[channel],
                    sparse.value[i],
                    sparse.sigma[i],
                    hybrid_observe.UNITS[channel],
                    packet["initial_selected"][i],
                    packet["final_selected"][i],
                    packet["initial_standardized_residual"][i],
                    packet["final_standardized_residual"][i],
                )
            )
    return dict(
        estimate_npz=archive,
        parameters_csv=sha((dest / "parameters.csv").read_bytes()),
        observations_csv=sha((dest / "observations.csv").read_bytes()),
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    os.environ.setdefault("PJRT_NPROC", "1")
    proc, ident = runtime(args)
    import scipy

    dest = args.output
    verify(not dest.exists(), "output directory already exists")
    record = dict(
        **identity(args),
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        scipy=scipy.__version__,
        format=1,
        script=scripts(SOURCES),
        variables=hybrid_observe.VARIABLES,
        units=hybrid_observe.UNITS,
        parameter_names=PARAMS,
        parameter_units=hybrid_observe.PARAM_UNITS,
        bounds=dict(lower=daily_inverse.LOWER.tolist(), upper=daily_inverse.UPPER.tolist()),
        method="scipy.optimize.least_squares: trf",
        tolerances=dict(ftol=1e-8, xtol=1e-8, gtol=1e-8),
    )
    observer, info = hybrid_observe.load(args.bundle, ident, record["physics"], args.years)
    sparse, input_sha = hybrid_observe.read_observations(args.observations, observer.years)
    record.update(
        info,
        years=observer.years.tolist(),
        baseline_parameters=observer.params.tolist(),
        observations_sha256=input_sha,
        observation_rows=len(sparse.index),
        unique_rows=len(np.unique(sparse.index)),
    )
    report, initial, final = estimate(observer, sparse, args.scale, args.limit, args.prior)
    record.update(report)
    verify(
        record["script"] == scripts(SOURCES)
        and record["bundle"]["candidate"]["source"] == scripts(tuple(record["bundle"]["candidate"]["source"])),
        "estimation or forecast source changed",
    )
    verify(
        sha((args.bundle / "manifest.json").read_bytes()) == info["bundle_sha256"]
        and daily_bundle.checksums(args.bundle) == info["bundle"]["files"],
        "bundle changed during estimation",
    )
    verify(sha(args.observations.read_bytes()) == input_sha, "observation CSV changed during estimation")
    dest.mkdir(parents=True, exist_ok=False)
    record.update(
        output_files(dest, observer, sparse, initial, final, report),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", record)
    print(
        "estimate",
        report["solver"]["status"],
        report["solver"]["executions"],
        report["initial"]["cost"],
        report["final"]["cost"],
        report["final"]["scale"],
        record["cpu_s"],
        record["peak_mib"],
        flush=True,
    )


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "root", "cache", "observations", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--years", type=int)
    parser.add_argument("--scale", type=float, nargs=4, default=[1.0] * 4, metavar=PARAMS)
    parser.add_argument("--prior", type=float)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
