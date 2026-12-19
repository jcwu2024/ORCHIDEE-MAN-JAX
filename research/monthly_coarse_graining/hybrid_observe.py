"""Independent monthly predictions and full-trajectory parameter derivatives."""

import argparse
import csv
import io
import os
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np

from . import compact_package as package
from . import daily_bundle
from .compact_run import ENV, OBS, PARAMS, compile_checked, execute, interval
from .daily_joint import MONTH
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

VARIABLES = (*OBS, "Ra")
FLUX_UNITS = "g C m-2 d-1"
STOCK_UNITS = "Mg dry matter ha-1"
UNITS = (FLUX_UNITS, FLUX_UNITS, STOCK_UNITS, STOCK_UNITS, FLUX_UNITS, FLUX_UNITS, FLUX_UNITS)
PARAM_UNITS = ("umol CO2 m-2 s-1", "K-1", "fraction", "yr")
MONTH_DAYS = np.bincount(MONTH)
MONTH_END = np.cumsum(MONTH_DAYS) - 1
INPUT_COLUMNS = ("year", "month", "variable", "value", "sigma")
SOURCES = ("hybrid_observe", "daily_bundle", "daily_joint", "daily_inverse")


class Sparse(NamedTuple):
    index: object
    value: object
    sigma: object


class Evaluation(NamedTuple):
    scale: object
    estimate: object
    jacobian_multiplier: object
    jacobian_physical: object


class Loss(NamedTuple):
    value: object
    gradient_multiplier: object
    gradient_physical: object
    contraction: object
    selected_estimate: object
    standardized_residual: object


def monthly(daily):
    """One no-leap calendar year: five flux means and two month-end stocks."""
    import jax
    import jax.numpy as jnp

    if daily.shape != (365, 6):
        raise ValueError("expected one no-leap year of six observables")
    flux = jnp.stack((daily[:, 0], daily[:, 1], daily[:, 4], daily[:, 5], daily[:, 4] + daily[:, 5]), axis=-1)
    means = jax.ops.segment_sum(flux, jnp.asarray(MONTH), num_segments=12, indices_are_sorted=True)
    means = means / jnp.asarray(MONTH_DAYS)[:, None]
    stocks = daily[MONTH_END, 2:4]
    return jnp.concatenate((means[:, :2], stocks, means[:, 2:]), axis=-1)


def legacy_projection(estimate):
    """Existing daily_inverse.observe order: GPP, Ra, December AGB and BGB."""
    import jax.numpy as jnp

    if estimate.ndim < 3 or estimate.shape[1:3] != (12, len(VARIABLES)):
        raise ValueError("expected [year, month, variable, ...] monthly estimates")
    projected = jnp.concatenate((estimate[:, :, 0], estimate[:, :, 6], estimate[:, -1, 2:4]), axis=1)
    return projected.reshape((-1, *estimate.shape[3:]))


def trajectory(module, q, site, initial, params, encoded, p, norm):
    """The complete state and all monthly estimates, with rematerialized annual carry."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    if q.shape != (4,) or encoded.end_clock.ndim != 2 or encoded.end_clock.shape[1] != 365:
        raise ValueError("expected four multipliers and encoded complete years")
    physical = q * params
    checkify.check(
        jnp.all(jnp.isfinite(physical)) & jnp.all(q > 0) & (physical[2] <= 0.8), "physical parameter multipliers"
    )

    def advance(state, year):
        end, daily = module.scan(site, state, physical, year, p, norm, remat=True)
        return end, monthly(daily.obs)

    return jax.lax.scan(jax.checkpoint(advance), initial, encoded)


def functions(module):
    """Keep climate, initial state and fixed weights dynamic in compiled operands."""
    import jax
    import jax.numpy as jnp

    def observe(q, *values):
        return trajectory(module, q, *values)[1]

    def matrix(q, *values):
        def direction(v):
            return jax.jvp(lambda z: observe(z, *values), (q,), (v,))

        return jax.vmap(direction, out_axes=(None, -1))(jnp.eye(4, dtype=q.dtype))

    def objective(q, index, target, sigma, *values):
        selected = observe(q, *values).reshape(-1)[index]
        residual = (selected - target) / sigma
        return 0.5 * jnp.vdot(residual, residual)

    return observe, matrix, jax.value_and_grad(objective)


def read_observations(path, years):
    """Read local sparse observations in their supplied order, with positive errors."""
    raw = Path(path).read_bytes()
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    verify(tuple(rows.fieldnames or ()) == INPUT_COLUMNS, "observation CSV columns")
    calendar = {int(year): i for i, year in enumerate(years)}
    indices, values, scales = [], [], []
    for line, row in enumerate(rows, 2):
        verify(set(row) == set(INPUT_COLUMNS) and all(v is not None for v in row.values()), f"observation row {line}")
        try:
            year, month = int(row["year"]), int(row["month"])
            channel = VARIABLES.index(row["variable"])
            value, sigma = float(row["value"]), float(row["sigma"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid observation row {line}") from exc
        verify(year in calendar and 1 <= month <= 12, f"observation date outside complete-year prefix at row {line}")
        verify(np.isfinite(value) and np.isfinite(sigma) and sigma > 0.0, f"observation value or sigma at row {line}")
        indices.append((calendar[year] * 12 + month - 1) * len(VARIABLES) + channel)
        values.append(value)
        scales.append(sigma)
    verify(bool(indices), "empty observation CSV")
    return Sparse(np.asarray(indices, dtype=np.int32), np.asarray(values), np.asarray(scales)), sha(raw)


def validate_sparse(sparse, size):
    index, target, sigma = map(np.asarray, sparse)
    verify(
        index.ndim == 1 and index.size > 0 and index.dtype.kind in "iu" and np.all((index >= 0) & (index < size)),
        "observation indices",
    )
    verify(
        target.shape == sigma.shape == index.shape
        and np.isfinite(target).all()
        and np.isfinite(sigma).all()
        and np.all(sigma > 0),
        "observation values and sigma",
    )
    return Sparse(index.astype(np.int32), target.astype(np.float64), sigma.astype(np.float64))


class Observer:
    """Fixed bundle and encoded years, reusable compilation and numeric calls."""

    def __init__(self, module, values, years):
        import jax

        self.values = jax.block_until_ready(jax.device_put(values))
        self.years = np.asarray(years, dtype=np.int64)
        self.params = np.asarray(self.values[2])
        verify(
            self.params.shape == (4,) and np.isfinite(self.params).all() and np.all(self.params > 0),
            "baseline parameters",
        )
        verify(
            len(self.years) > 0
            and np.all(np.diff(self.years) == 1)
            and self.values[3].end_clock.shape == (len(self.years), 365),
            "complete consecutive years",
        )
        self._observe, self._matrix, self._loss = functions(module)
        self._executables = {}

    def observe(self, q):
        """Pure JAX monthly map. Apply checkify before JIT, as for module.scan."""
        return self._observe(q, *self.values)

    def scale(self, q):
        q = np.asarray(q, dtype=np.float64)
        verify(
            q.shape == (4,) and np.isfinite(q).all() and np.all(q > 0) and q[2] * self.params[2] <= 0.8,
            "physical parameter multipliers",
        )
        return q

    def _call(self, key, fn, *args):
        if key not in self._executables:
            self._executables[key], build = compile_checked(fn, *args, *self.values)
        else:
            build = dict(reused=True)
        result, timing = execute(self._executables[key], *args, *self.values)
        return result, dict(build=build, call=timing)

    def evaluate(self, q):
        """One synchronized four-direction JVP, with a reusable executable."""
        q = self.scale(q)
        (estimate, jac), timing = self._call("matrix", self._matrix, q)
        estimate, jac = np.asarray(estimate), np.asarray(jac)
        physical = jac / self.params
        verify(
            estimate.shape == (len(self.years), 12, len(VARIABLES))
            and jac.shape == (*estimate.shape, 4)
            and np.isfinite(estimate).all()
            and np.isfinite(jac).all()
            and np.isfinite(physical).all(),
            "monthly prediction or Jacobian",
        )
        return Evaluation(q, estimate, jac, physical), timing

    def loss_gradient(self, q, sparse, evaluation=None):
        """One exact reverse gradient and its independent JVP contraction."""
        q = self.scale(q)
        sparse = validate_sparse(sparse, len(self.years) * 12 * len(VARIABLES))
        if evaluation is None:
            evaluation, matrix_time = self.evaluate(q)
        else:
            np.testing.assert_array_equal(evaluation.scale, q)
            matrix_time = None
        (value, gradient), timing = self._call(("loss", len(sparse.index)), self._loss, q, *sparse)
        estimate = evaluation.estimate.reshape(-1)[sparse.index]
        residual = (estimate - sparse.value) / sparse.sigma
        contraction = evaluation.jacobian_multiplier.reshape(-1, 4)[sparse.index].T @ (residual / sparse.sigma)
        gradient = np.asarray(gradient)
        physical = gradient / self.params
        verify(
            gradient.shape == (4,)
            and np.isfinite(gradient).all()
            and np.isfinite(residual).all()
            and np.isfinite(value),
            "nonfinite loss or gradient",
        )
        verify(np.isfinite(physical).all(), "nonfinite physical gradient")
        np.testing.assert_allclose(value, 0.5 * np.dot(residual, residual), rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(gradient, contraction, rtol=1e-8, atol=1e-9)
        return Loss(float(value), gradient, physical, contraction, estimate, residual), dict(
            **timing, matrix=matrix_time
        )


def prepare(module, site, column, params, days, p, norm, years):
    """Pre-encode each year, once, under the fixed weights and normalizers."""
    import jax
    import jax.numpy as jnp

    start, cpu = perf_counter(), process_time()
    verify(len(years) > 0 and len(days.end_clock) == len(years) * 365, "weather year count")
    p, norm, column = jax.block_until_ready(jax.device_put((p, norm, column)))
    initial = jax.block_until_ready(module.begin(p, column))
    parts, calls = [], []
    encoder = None
    for i in range(0, len(days.end_clock), 365):
        part = jax.block_until_ready(jax.device_put(jax.tree.map(lambda x: x[i : i + 365], days)))
        if encoder is None:
            encoder, build = compile_checked(module.encode, p, norm, part)
        result, timing = execute(encoder, p, norm, part)
        parts.append(result)
        calls.append(timing)
    verify(len(parts) == len(years) > 0, "weather year count")
    encoded = jax.block_until_ready(jax.tree.map(lambda *x: jnp.stack(x), *parts))
    observer = Observer(module, (site, initial, params, encoded, p, norm), years)
    return observer, dict(build=build, calls=calls, cpu_s=process_time() - cpu, wall_s=perf_counter() - start)


def model(name):
    if name == "daily":
        from . import daily_reduced

        return daily_reduced
    verify(name == "rooted", "unknown independent backend")
    from . import rooted_model

    return rooted_model


def load(bundle, ident, physics, years=None):
    """Admit the portable numeric bundle and prepare the independent observer."""
    start, cpu = perf_counter(), process_time()
    folder = daily_bundle.local(bundle)
    manifest, digest = daily_bundle.validate(folder, ident, physics)
    (site, column, params, days, _, _), origin, weather = package.load(folder / "case", ident, physics)
    _, loader, _, _ = daily_bundle.backend_spec(manifest["backend"])
    p, norm, receipt = loader(folder / "fit", manifest["fit"]["derived"]["step"])
    verify(
        receipt == manifest["fit"]["derived"] and origin["case"] == manifest["case"]["derived_case"],
        "independent bundle receipt",
    )
    count = len(weather["counts"]) if years is None else years
    verify(
        type(count) is int and 0 < count <= len(weather["counts"]) and weather["counts"][:count] == [365] * count,
        "select a complete-year prefix",
    )
    calendar = [row["year"] for row in weather["years"][:count]]
    part = interval(days, int(column.clock), 0, count * 365)
    intake = dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
    observer, weather_time = prepare(model(manifest["backend"]), site, column, params, part, p, norm, calendar)
    return observer, dict(
        bundle=manifest,
        bundle_sha256=digest,
        origin=origin,
        first_clock=int(column.clock),
        last_clock=int(part.end_clock[-1]),
        load=intake,
        weather=weather_time,
    )


def prediction_packet(observer, evaluation):
    return dict(
        year=observer.years,
        month=np.arange(1, 13),
        scale=evaluation.scale,
        baseline_parameters=observer.params,
        physical_parameters=evaluation.scale * observer.params,
        estimate=evaluation.estimate,
        jacobian_multiplier=evaluation.jacobian_multiplier,
        jacobian_physical=evaluation.jacobian_physical,
        legacy_estimate=np.asarray(legacy_projection(evaluation.estimate)),
        legacy_jacobian_multiplier=np.asarray(legacy_projection(evaluation.jacobian_multiplier)),
        legacy_jacobian_physical=np.asarray(legacy_projection(evaluation.jacobian_physical)),
    )


def csv_output(dest, observer, evaluation):
    fields = [
        "year",
        "month",
        "variable",
        "unit",
        "value",
        *(f"d_scale_{name}" for name in PARAMS),
        *(f"d_physical_{name}" for name in PARAMS),
    ]
    with dest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i, year in enumerate(observer.years):
            for month in range(12):
                for k, name in enumerate(VARIABLES):
                    writer.writerow(
                        (
                            year,
                            month + 1,
                            name,
                            UNITS[k],
                            evaluation.estimate[i, month, k],
                            *evaluation.jacobian_multiplier[i, month, k],
                            *evaluation.jacobian_physical[i, month, k],
                        )
                    )
    return sha(dest.read_bytes())


def loss_output(dest, observer, sparse, result):
    with (dest / "residuals.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((*INPUT_COLUMNS, "prediction", "standardized_residual"))
        for i, index in enumerate(sparse.index):
            year, month, channel = np.unravel_index(index, (len(observer.years), 12, len(VARIABLES)))
            writer.writerow(
                (
                    observer.years[year],
                    month + 1,
                    VARIABLES[channel],
                    sparse.value[i],
                    sparse.sigma[i],
                    result.selected_estimate[i],
                    result.standardized_residual[i],
                )
            )
    packet = dict(
        index=sparse.index,
        observation=sparse.value,
        sigma=sparse.sigma,
        value=np.asarray(result.value),
        gradient_multiplier=result.gradient_multiplier,
        gradient_physical=result.gradient_physical,
        contraction=result.contraction,
        selected_estimate=result.selected_estimate,
        standardized_residual=result.standardized_residual,
    )
    return dict(packet=package.save_npz(dest / "loss.npz", packet), csv=sha((dest / "residuals.csv").read_bytes()))


def run(args):
    start, cpu = perf_counter(), process_time()
    os.environ.setdefault("PJRT_NPROC", "1")
    proc, ident = runtime(args)
    record = dict(
        **identity(args),
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        format=1,
        variables=VARIABLES,
        units=UNITS,
        parameter_names=PARAMS,
        parameter_units=PARAM_UNITS,
        month_days=MONTH_DAYS.tolist(),
        script=scripts(SOURCES),
    )
    dest = args.output
    verify(not dest.exists(), "output directory already exists")
    observer, info = load(args.bundle, ident, record["physics"], args.years)
    record.update(info, years=observer.years.tolist(), baseline_parameters=observer.params.tolist())
    sparse, observations_sha = (
        read_observations(args.observations, observer.years) if args.observations else (None, None)
    )
    evaluation, timing = observer.evaluate(args.scale)
    record.update(
        scale=evaluation.scale.tolist(),
        physical_parameters=(evaluation.scale * observer.params).tolist(),
        matrix=timing,
    )
    if sparse is not None:
        result, loss_timing = observer.loss_gradient(evaluation.scale, sparse, evaluation)
        record["loss"] = dict(
            value=result.value,
            observation_rows=len(sparse.index),
            input_sha256=observations_sha,
            gradient_multiplier=result.gradient_multiplier.tolist(),
            gradient_physical=result.gradient_physical.tolist(),
            jvp_contraction=result.contraction.tolist(),
            agreement_max_absolute=float(np.max(np.abs(result.gradient_multiplier - result.contraction))),
            agreement_rtol=1e-8,
            agreement_atol=1e-9,
            timing=loss_timing,
        )
    verify(
        record["script"] == scripts(SOURCES)
        and record["bundle"]["candidate"]["source"] == scripts(tuple(record["bundle"]["candidate"]["source"])),
        "observation or forecast source changed",
    )
    verify(
        sha((args.bundle / "manifest.json").read_bytes()) == info["bundle_sha256"]
        and daily_bundle.checksums(args.bundle) == info["bundle"]["files"],
        "bundle changed during evaluation",
    )
    dest.mkdir(parents=True, exist_ok=False)
    record["monthly"] = package.save_npz(dest / "monthly.npz", prediction_packet(observer, evaluation))
    record["monthly_csv"] = csv_output(dest / "monthly.csv", observer, evaluation)
    if sparse is not None:
        record["loss"].update(loss_output(dest, observer, sparse, result))
    record.update(
        cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=proc.memory_info().peak_wset / 2**20
    )
    write(dest / "run.json", record)
    print(
        "monthly",
        record["years"][0],
        record["years"][-1],
        timing,
        record.get("loss", {}).get("agreement_max_absolute"),
        record["cpu_s"],
        record["peak_mib"],
        flush=True,
    )


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--years", type=int)
    parser.add_argument("--scale", type=float, nargs=4, default=[1.0] * 4, metavar=PARAMS)
    parser.add_argument("--observations", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
