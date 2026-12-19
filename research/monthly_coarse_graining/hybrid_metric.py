"""Portable, first-round frozen 78-coordinate error-weighted estimation."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_bundle, daily_inverse, error_metric, hybrid_estimate, hybrid_observe, shared_data
from . import shared_assess as assess
from .compact_run import ENV, PARAMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

# The pre-test identities in SPATIAL_FREEZE.md, and the independently
# verified canonical little-endian float64 Cholesky array digest.
WINNER = "roots_joint"
FREEZE_SHA = "90adee60e6b46fb60fb88f2846846153dadb57942f985449a7404695990b45be"
FIT_REPORT_SHA = "0d4f44ea1234b987fa7c81375439ca8caacbe2852e70eb32c3a51cadebff6704"
WEIGHT_SHA = "bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065"
TRAINING_REPORT_SHA = "c0d666eb4afe6ff551a1094471d5561a6f2dd6730b86e6571f8616978e6fca11"
METRIC_REPORT_SHA = "04ceaa4fe94d0aec8ef70aba2e9c6303ed2aae6c160795c033c577fb49318d45"
METRIC_ARCHIVE_SHA = "bbc15148c3a844f283a9b868800c46ebb46a070456bd884bd3bac1a05de47779"
FACTOR_ARRAY_SHA = "5a8168a21c44f891924a5ff5582a5994a5be293c99eebfd50b94d0181f5733ec"
YEARS = (1963, 1964, 1965)
AXES = tuple(
    (year, month, name)
    for year in YEARS
    for month, name in (
        [(m, "GPP") for m in range(1, 13)] + [(m, "Ra") for m in range(1, 13)] + [(12, "AGB"), (12, "BGB")]
    )
)
SOURCES = ("hybrid_metric", *hybrid_estimate.SOURCES, "error_metric")


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def fixed_candidate(key):
    """Check the original root candidate's weight and current evaluator source."""
    fit = key["fit"]
    verify(
        key["backend"] == "rooted"
        and fit["step"] == 730
        and fit["report"] == FIT_REPORT_SHA
        and fit["weights"] == WEIGHT_SHA,
        "first-round roots_joint candidate",
    )
    backend, _, _, _ = daily_bundle.backend_spec("rooted")
    expected = assess.fingerprint(backend.name, fit, key["physics"], scripts(backend.sources))
    verify(key == expected, "frozen candidate sources or protocol")
    return dict(
        backend=key["backend"],
        fit=fit,
        physics=key["physics"],
        protocol=key["protocol"],
        fingerprint_sha256=fingerprint(key),
        source_sha256=fingerprint(key["source"]),
    )


def fixed_authorization(auth):
    expected = dict(
        status="frozen",
        sha256=FREEZE_SHA,
        selection=shared_data.SELECTION,
        protocol=assess.protocol(),
        name=WINNER,
        winner=WINNER,
        validation_report_sha256=auth["validation_report_sha256"],
        script=scripts(("shared_selection",)),
    )
    verify(auth == expected and daily_bundle.digest(auth["validation_report_sha256"]), "first-round frozen winner")


def fixed_metric():
    return dict(
        report_sha256=METRIC_REPORT_SHA,
        archive_sha256=METRIC_ARCHIVE_SHA,
        training_report_sha256=TRAINING_REPORT_SHA,
        source_sha256=fingerprint(scripts(error_metric.SOURCES)),
        group="train",
    )


def checked_factor(lower):
    a = np.asarray(lower)
    verify(
        error_metric.SIZE == len(AXES) == 78
        and a.shape == (78, 78)
        and a.dtype == np.float64
        and np.isfinite(a).all()
        and (a.diagonal() > 0).all()
        and np.count_nonzero(np.triu(a, k=1)) == 0,
        "expected finite 78x78 lower Cholesky factor",
    )
    digest = sha(a.astype("<f8").tobytes(order="C"))
    verify(digest == FACTOR_ARRAY_SHA, "first-round numerical factor identity")
    return a


def factor_receipt(path):
    blob = daily_bundle.file(path).read_bytes()
    return dict(
        file="factor.npz",
        sha256=sha(blob),
        bytes=len(blob),
        array_sha256=FACTOR_ARRAY_SHA,
        shape=[78, 78],
        dtype="float64",
    )


def factor_metadata(key, auth, packet):
    fixed_authorization(auth)
    return dict(
        format=1,
        kind="training_error_cholesky",
        candidate=fixed_candidate(key),
        authorization=auth,
        metric=fixed_metric(),
        axes=[list(axis) for axis in AXES],
        parameter_names=list(PARAMS),
        prior=error_metric.PRIOR.tolist(),
        factor=packet,
        script=scripts(("hybrid_metric",)),
    )


def pack(freeze, metric, output):
    """Read the fixed original metric once and write only its numerical factor."""
    freeze = daily_bundle.file(freeze)
    metric = daily_bundle.local(metric)
    output = daily_bundle.local(output, exists=False)
    verify(
        not output.exists()
        and not output.is_relative_to(metric)
        and not metric.is_relative_to(output)
        and not freeze.is_relative_to(output),
        "factor output must be separate from inputs",
    )
    name, key, frozen = error_metric.selected(freeze)
    verify(name == WINNER and frozen == FREEZE_SHA, "first-round frozen plan")
    fixed_candidate(key)
    auth = daily_bundle.authorization(freeze, key)
    fixed_authorization(auth)
    raw, report = daily_bundle.read_json(metric / "run.json")
    daily_bundle.file(metric / "complete.json")
    daily_bundle.file(metric / "error.npz")
    verify(
        sha(raw) == METRIC_REPORT_SHA
        and report["archive"] == METRIC_ARCHIVE_SHA
        and report["training"] == TRAINING_REPORT_SHA
        and report["winner"] == WINNER,
        "first-round error report identity",
    )
    numerical, receipt = error_metric.load(metric, key, frozen)
    verify(receipt == METRIC_REPORT_SHA, "error report changed")
    lower = checked_factor(numerical)
    verify(
        sha(freeze.read_bytes()) == FREEZE_SHA and sha((metric / "run.json").read_bytes()) == receipt,
        "factor sources changed",
    )
    output.mkdir(parents=True, exist_ok=False)
    package.save_npz(output / "factor.npz", dict(factor=lower))
    manifest = factor_metadata(key, auth, factor_receipt(output / "factor.npz"))
    with (output / "manifest.json").open("xb") as stream:
        stream.write(daily_bundle.json_bytes(manifest))
    return manifest, sha((output / "manifest.json").read_bytes())


def load_factor(folder, physics):
    """Independently verify the pinned factor, receipts, axes and prior."""
    folder = daily_bundle.local(folder)
    daily_bundle.entries(folder, {"manifest.json", "factor.npz"})
    raw, meta = daily_bundle.read_json(folder / "manifest.json")
    summary = meta["candidate"]
    verify(summary["physics"] == physics, "factor physical tree")
    backend, _, _, _ = daily_bundle.backend_spec("rooted")
    key = assess.fingerprint(backend.name, summary["fit"], physics, scripts(backend.sources))
    packet = factor_receipt(folder / "factor.npz")
    verify(meta == factor_metadata(key, meta["authorization"], packet), "factor manifest or payload changed")
    daily_bundle.exact_fields(folder / "factor.npz", {"factor"})
    fields = package.read_npz(folder / "factor.npz", packet["sha256"])
    return checked_factor(fields["factor"]), meta, sha(raw)


def match_bundle(bundle, factor):
    """Match the factor to the independent bundle's actual frozen forecast."""
    verify(
        bundle["backend"] == "rooted"
        and fixed_candidate(bundle["candidate"]) == factor["candidate"]
        and bundle["authorization"] == factor["authorization"]
        and bundle["fit"]["original"] == factor["candidate"]["fit"]
        and bundle["fit"]["derived"]["weights"] == WEIGHT_SHA,
        "factor and independent weight receipts differ",
    )


def indices():
    names = hybrid_observe.VARIABLES
    return np.array(
        [((year - YEARS[0]) * 12 + month - 1) * len(names) + names.index(name) for year, month, name in AXES],
        dtype=np.int32,
    )


def read_observations(path):
    """Accept either row/column order, requiring every frozen axis exactly once."""
    raw = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    headers = reader.fieldnames or []
    verify(
        len(headers) == len(hybrid_observe.INPUT_COLUMNS) and set(headers) == set(hybrid_observe.INPUT_COLUMNS),
        "observation CSV columns",
    )
    expected = set(AXES)
    rows = {}
    for line, row in enumerate(reader, 2):
        verify(set(row) == set(headers) and all(v is not None for v in row.values()), f"observation row {line}")
        try:
            axis = (int(row["year"]), int(row["month"]), row["variable"])
            value, sigma = float(row["value"]), float(row["sigma"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid observation row {line}") from exc
        verify(axis in expected, f"observation outside frozen 78 axes at row {line}")
        verify(axis not in rows, f"duplicate observation axis at row {line}")
        verify(np.isfinite(value) and np.isfinite(sigma) and sigma > 0, f"observation value or sigma at row {line}")
        rows[axis] = value, sigma
    verify(len(rows) == len(AXES), "missing frozen observation axes; expected all 78 rows")
    values, sigma = np.asarray([rows[axis] for axis in AXES], dtype=np.float64).T
    return hybrid_observe.Sparse(indices(), values, sigma), sha(raw)


def weighted_diagnostics(predictor, evaluation, lower):
    selected, jacobian = predictor.select(evaluation)
    sparse = predictor.sparse
    residual = (selected - sparse.value) / sparse.sigma
    whitened, derivative = error_metric.whiten(selected, jacobian, sparse.value, sparse.sigma, lower)
    delta = evaluation.scale - 1.0
    prior = delta / error_metric.PRIOR
    data_cost = 0.5 * float(whitened @ whitened)
    prior_cost = 0.5 * float(prior @ prior)
    data_gradient = derivative.T @ whitened
    prior_gradient = delta / error_metric.PRIOR**2
    gradient = data_gradient + prior_gradient
    verify(np.isfinite(data_cost + prior_cost) and np.isfinite(gradient).all(), "nonfinite weighted diagnostic")
    condition = daily_inverse.condition(derivative)
    diagnostic = dict(
        scale=evaluation.scale.tolist(),
        physical_parameters=(evaluation.scale * predictor.observer.params).tolist(),
        data_cost=data_cost,
        prior_cost=prior_cost,
        cost=data_cost + prior_cost,
        rms_in_sigma=float(np.sqrt(np.mean(residual**2))),
        whitened_rms=float(np.sqrt(np.mean(whitened**2))),
        gradient_inf=float(np.max(np.abs(gradient))),
        gradient_multiplier=gradient.tolist(),
        data_gradient_multiplier=data_gradient.tolist(),
        prior_gradient_multiplier=prior_gradient.tolist(),
        gradient_physical=(gradient / predictor.observer.params).tolist(),
        diagnostic=condition,
        local_rank=condition["rank"],
        rank_deficient=condition["rank"] < 4,
    )
    return diagnostic, whitened, derivative


def estimate(observer, sparse, lower):
    """The original error_metric objective, analytic JVP and fixed TRF budget."""
    verify(tuple(observer.years) == YEARS, "factor requires 1963–1965")
    lower = checked_factor(lower)
    predictor = hybrid_estimate.SparsePredictor(observer, sparse)
    np.testing.assert_array_equal(predictor.sparse.index, indices())
    result = error_metric.solve(predictor, predictor.sparse.value, predictor.sparse.sigma, "metric", lower)
    verify(
        0 < result["executions"] == len(predictor.evaluations) <= 40 and result["residual_requests"] <= 40,
        "solver budget",
    )
    for row, evaluated in zip(result["history"], predictor.evaluations, strict=True):
        np.testing.assert_array_equal(row["q"], evaluated.scale)
    first, final = predictor.evaluations[0], predictor.at(np.asarray(result["q"]))
    before, r0, j0 = weighted_diagnostics(predictor, first, lower)
    after, r1, j1 = weighted_diagnostics(predictor, final, lower)
    np.testing.assert_allclose(result["history"][0]["cost"], before["cost"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["cost"], after["cost"], rtol=1e-12, atol=1e-12)
    builds = [row["build"] for row in result["history"] if not row["build"].get("reused")]
    timing = dict(
        compile_cpu_s=sum(b[k]["cpu_s"] for b in builds for k in ("lower", "compile")),
        compile_wall_s=sum(b[k]["wall_s"] for b in builds for k in ("lower", "compile")),
        model_call_cpu_s=result["evaluation_cpu_s"],
        model_call_wall_s=sum(row["wall_s"] for row in result["history"]),
        adapter_cpu_s=sum(row["adapter_cpu_s"] for row in result["history"]),
        adapter_wall_s=sum(row["adapter_wall_s"] for row in result["history"]),
        solver_cpu_s=result["cpu_s"],
        solver_wall_s=result["wall_s"],
        reused_executions=result["executions"] - len(builds),
    )
    report = dict(
        initial=before,
        final=after,
        prior_sigma=error_metric.PRIOR.tolist(),
        limit=40,
        solver=result,
        success=result["status"] > 0,
        budget_exhausted=result["status"] == 0,
        timings=timing,
    )
    weighted = dict(
        initial_residual=r0,
        final_residual=r1,
        initial_jacobian_multiplier=j0,
        final_jacobian_multiplier=j1,
        initial_jacobian_physical=j0 / observer.params,
        final_jacobian_physical=j1 / observer.params,
        initial_gradient_multiplier=np.asarray(before["gradient_multiplier"]),
        final_gradient_multiplier=np.asarray(after["gradient_multiplier"]),
        prior_sigma=error_metric.PRIOR,
    )
    return report, first, final, weighted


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
        parameter_names=PARAMS,
        parameter_units=hybrid_observe.PARAM_UNITS,
        bounds=dict(lower=daily_inverse.LOWER.tolist(), upper=daily_inverse.UPPER.tolist()),
        method="error_metric.solve: metric",
        tolerances=dict(ftol=1e-8, xtol=1e-8, gtol=1e-8),
    )
    lower, factor, factor_sha = load_factor(args.factor, record["physics"])
    sparse, input_sha = read_observations(args.observations)
    observer, info = hybrid_observe.load(args.bundle, ident, record["physics"], 3)
    match_bundle(info["bundle"], factor)
    record.update(
        info,
        factor=factor,
        factor_manifest_sha256=factor_sha,
        observations_sha256=input_sha,
        observation_rows=len(sparse.index),
        years=observer.years.tolist(),
        baseline_parameters=observer.params.tolist(),
    )
    report, initial, final, weighted = estimate(observer, sparse, lower)
    record.update(report)
    verify(
        record["script"] == scripts(SOURCES)
        and factor["metric"] == fixed_metric()
        and record["bundle"]["candidate"]["source"] == scripts(tuple(record["bundle"]["candidate"]["source"])),
        "estimation sources changed",
    )
    verify(
        sha((args.bundle / "manifest.json").read_bytes()) == info["bundle_sha256"]
        and daily_bundle.checksums(args.bundle) == info["bundle"]["files"],
        "bundle changed during estimation",
    )
    verify(
        sha((args.factor / "manifest.json").read_bytes()) == factor_sha
        and factor_receipt(args.factor / "factor.npz") == factor["factor"],
        "factor changed during estimation",
    )
    verify(sha(args.observations.read_bytes()) == input_sha, "observation CSV changed during estimation")
    dest.mkdir(parents=True, exist_ok=False)
    record.update(
        hybrid_estimate.output_files(dest, observer, sparse, initial, final, report),
        weighted_npz=package.save_npz(dest / "weighted.npz", weighted),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "run.json", record)
    print(
        "metric estimate",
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
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("pack")
    for name in ("freeze", "metric", "output"):
        create.add_argument("--" + name, type=Path, required=True)
    solve = sub.add_parser("solve")
    for name in ("bundle", "factor", "observations", "output", "root", "cache"):
        solve.add_argument("--" + name, type=Path, required=True)
    solve.add_argument("--cpu", type=int, default=12)
    return parser.parse_args()


if __name__ == "__main__":
    args = options()
    if args.action == "pack":
        _, digest = pack(args.freeze, args.metric, args.output)
        print("factor manifest", digest, flush=True)
    else:
        run(args)
