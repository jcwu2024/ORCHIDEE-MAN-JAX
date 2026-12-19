"""Independent monthly parameter responses on multiple portable hybrid bundles."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_bundle
from . import hybrid_observe as observe
from .compact_run import ENV, PARAMS, compile_checked, execute, interval
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .long_panel import free_virtual_kib
from .memory_inputs import runtime
from .shared_gradient import signature

LIMIT_MIB = 2.2 * 1024
LIMIT_CPU = 500
MIN_VIRTUAL_KIB = 10 * 1024**2
SOURCES = ("hybrid_batch", *observe.SOURCES, "shared_gradient", "compact_run", "compact_package")
ATOL = 1e-9
RTOL = 1e-10


class Budget:
    def __init__(self, proc, started, prior=0.0):
        self.proc, self.started, self.prior = proc, started, prior

    def peak(self):
        return self.proc.memory_info().peak_wset / 2**20

    def check(self, *, room=False):
        verify(self.peak() < LIMIT_MIB, f"peak {self.peak():.1f} MiB exceeds limit")
        verify(self.prior + process_time() - self.started < LIMIT_CPU, "500 core-second budget")
        if room:
            verify(free_virtual_kib() > MIN_VIRTUAL_KIB, "available virtual memory below 10 GiB")

    def compile(self, fn, *args):
        self.check(room=True)
        executable, timing = compile_checked(fn, *args)
        self.check()
        verify(timing["temp_bytes"] < LIMIT_MIB * 2**20, "temporary allocation exceeds memory limit")
        return executable, timing

    def call(self, executable, *args):
        self.check(room=True)
        result, timing = execute(executable, *args)
        self.check()
        return result, timing


def grouped(matrix):
    """Map independent sites only; the complete four-direction JVP is local."""
    import jax

    def evaluate(q, site, initial, params, encoded, p, norm):
        return jax.vmap(matrix, in_axes=(0, 0, 0, 0, 0, None, None))(q, site, initial, params, encoded, p, norm)

    return evaluate


def stack(items):
    import jax
    import jax.numpy as jnp

    verify(len(items) > 0 and all(signature(row) == signature(items[0]) for row in items), "incompatible site shapes")
    return jax.block_until_ready(jax.tree.map(lambda *row: jnp.stack(row), *items))


def scales(q, params):
    q, params = np.asarray(q, dtype=np.float64), np.asarray(params)
    verify(q.shape == params.shape and params.ndim == 2 and params.shape[1] == 4, "one four-parameter vector per site")
    verify(
        np.isfinite(q).all()
        and np.isfinite(params).all()
        and np.all(q > 0)
        and np.all(params > 0)
        and np.all(q[:, 2] * params[:, 2] <= 0.8),
        "physical parameter multipliers",
    )
    return q


def evaluation(q, params, result, years):
    est, jac = map(np.asarray, result)
    physical = jac / params
    verify(
        est.shape == (years, 12, len(observe.VARIABLES))
        and jac.shape == (*est.shape, 4)
        and all(np.isfinite(x).all() for x in (est, jac, physical)),
        "monthly prediction or Jacobian",
    )
    return observe.Evaluation(np.asarray(q), est, jac, physical)


class Batch:
    """Reuse the independent matrix executable by numeric signature or vmap a group.

    Site, initial carry, physical parameters and encoded weather are distinct
    operands for every member. The weights and normalizers are common.
    """

    def __init__(self, module, rows, p, norm, years, budget):
        import jax

        self.rows = tuple(jax.block_until_ready(jax.device_put(row)) for row in rows)
        self.p, self.norm = jax.block_until_ready(jax.device_put((p, norm)))
        self.params = np.stack([np.asarray(row[2]) for row in self.rows])
        self.years = np.asarray(years)
        verify(
            len(years) > 0
            and np.all(np.diff(years) == 1)
            and all(row[3].end_clock.shape == (len(years), 365) for row in self.rows),
            "common complete years",
        )
        self.budget = budget
        _, self.matrix, _ = observe.functions(module)
        self.loop_executables = {}
        self.batch_executable = None
        self.batched_rows = None

    def evaluate(self, q, method):
        q = scales(q, self.params)
        build, timings, failures = [], [], {}
        start, cpu = perf_counter(), process_time()
        result = [None] * len(q)
        if method == "loop":
            for i, row in enumerate(self.rows):
                args = (q[i], *row, self.p, self.norm)
                try:
                    key = signature(args)
                    if key not in self.loop_executables:
                        executable, timing = self.budget.compile(self.matrix, *args)
                        self.loop_executables[key] = executable
                        build.append(dict(site=i, **timing))
                    values, timing = self.budget.call(self.loop_executables[key], *args)
                    timings.append(dict(site=i, **timing))
                    result[i] = evaluation(q[i], self.params[i], values, len(self.years))
                except Exception as exc:
                    failures[str(i)] = f"{type(exc).__name__}: {exc}"
        elif method == "vmap":
            try:
                if self.batched_rows is None:
                    self.budget.check(room=True)
                    self.batched_rows = stack(self.rows)
                args = (q, *self.batched_rows, self.p, self.norm)
                if self.batch_executable is None:
                    self.batch_executable, timing = self.budget.compile(grouped(self.matrix), *args)
                    build.append(dict(sites=len(q), **timing))
                values, timing = self.budget.call(self.batch_executable, *args)
                timings.append(dict(sites=len(q), **timing))
                for i, row in enumerate(zip(*map(np.asarray, values), strict=True)):
                    result[i] = evaluation(q[i], self.params[i], row, len(self.years))
            except Exception as exc:
                failures["batch"] = f"{type(exc).__name__}: {exc}"
                result = [None] * len(q)
        else:
            raise ValueError("method must be loop or vmap")
        return result, dict(
            builds=build,
            calls=timings,
            failures=failures,
            successful=sum(row is not None for row in result),
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=self.budget.peak(),
        )


def complete_prefix(paths, requested):
    counts = []
    for folder in paths:
        _, weather = daily_bundle.read_json(folder / "case/weather/run.json")
        leading = 0
        for days in weather["counts"]:
            if days != 365:
                break
            leading += 1
        counts.append(leading)
    count = min(counts) if requested is None else requested
    verify(type(count) is int and 0 < count <= min(counts), "common complete-year prefix")
    return count


def prepare_bundles(bundles, ident, physics, years, budget):
    """Admit each numeric packet, then use one fixed-weight encoder per shape."""
    import jax
    import jax.numpy as jnp

    paths = tuple(daily_bundle.local(path) for path in bundles)
    verify(len(paths) > 0 and len(set(paths)) == len(paths), "distinct numeric bundles")
    count = complete_prefix(paths, years)
    rows, info, encoder, builds = [], [], {}, []
    candidate = receipt = p = norm = module = calendar = None
    started, cpu = perf_counter(), process_time()
    for folder in paths:
        budget.check(room=True)
        start, tick = perf_counter(), process_time()
        manifest, digest = daily_bundle.validate(folder, ident, physics)
        (site, column, params, days, _, _), origin, weather = package.load(folder / "case", ident, physics)
        if candidate is None:
            candidate = manifest["candidate"]
            receipt = manifest["fit"]["derived"]
            _, loader, _, _ = daily_bundle.backend_spec(manifest["backend"])
            p, norm, loaded = loader(folder / "fit", receipt["step"])
            verify(loaded == receipt, "shared numeric weight receipt")
            p, norm = jax.block_until_ready(jax.device_put((p, norm)))
            module = observe.model(manifest["backend"])
        verify(
            manifest["candidate"] == candidate and manifest["fit"]["derived"] == receipt,
            "all sites must share one identical weight checkpoint and source",
        )
        verify(
            origin["case"] == manifest["case"]["derived_case"] and manifest["days"] == len(days.end_clock),
            "bundle case identity",
        )
        selected = [row["year"] for row in weather["years"][:count]]
        verify(weather["counts"][:count] == [365] * count, "complete weather years")
        if calendar is None:
            calendar = selected
        verify(selected == calendar, "common calendar prefix")
        part = interval(days, int(column.clock), 0, count * 365)
        loading = dict(cpu_s=process_time() - tick, wall_s=perf_counter() - start)
        initial = jax.block_until_ready(module.begin(p, jax.device_put(column)))
        pieces, timing = [], []
        enc_start, enc_cpu = perf_counter(), process_time()
        for offset in range(0, len(part.end_clock), 365):
            year = jax.block_until_ready(jax.device_put(jax.tree.map(lambda a: a[offset : offset + 365], part)))
            args = (p, norm, year)
            key = signature(args)
            if key not in encoder:
                exe, build = budget.compile(module.encode, *args)
                encoder[key] = exe
                builds.append(dict(site=manifest["case"]["site"], **build))
            encoded, elapsed = budget.call(encoder[key], *args)
            pieces.append(encoded)
            timing.append(elapsed)
        encoded = jax.block_until_ready(jax.tree.map(lambda *a: jnp.stack(a), *pieces))
        rows.append((site, initial, params, encoded))
        info.append(
            dict(
                path=str(folder),
                site=manifest["case"]["site"],
                bundle=manifest,
                digest=digest,
                origin=origin,
                baseline_parameters=np.asarray(params).tolist(),
                first_clock=int(column.clock),
                last_clock=int(part.end_clock[-1]),
                load=loading,
                weather=dict(calls=timing, cpu_s=process_time() - enc_cpu, wall_s=perf_counter() - enc_start),
            )
        )
        del column, days, part, pieces
        budget.check()
    verify(len({x["site"] for x in info}) == len(info), "unique independent sites")
    batch = Batch(module, rows, p, norm, calendar, budget)
    return batch, info, dict(encoder_builds=builds, cpu_s=process_time() - cpu, wall_s=perf_counter() - started)


def match(a, b):
    if a is None or b is None:
        return dict(status="unavailable")
    result = {}
    for name in ("estimate", "jacobian_multiplier", "jacobian_physical"):
        x, y = np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
        verify(x.shape == y.shape, "comparison schema")
        result[name] = dict(
            exact=bool(np.array_equal(x, y)),
            max_absolute=float(np.max(abs(x - y))),
            pass_all=bool(np.allclose(x, y, atol=ATOL, rtol=RTOL)),
        )
    return dict(status="ok" if all(v["pass_all"] for v in result.values()) else "mismatch", **result)


def packet(dest, results, years, params, q):
    valid = np.asarray([row is not None for row in results])
    verify(len(results) == len(params), "packet site count")
    shape = (len(years), 12, len(observe.VARIABLES))
    numeric = {}
    for name, extent in (("estimate", shape), ("jacobian_multiplier", (*shape, 4)), ("jacobian_physical", (*shape, 4))):
        numeric[name] = np.stack([np.asarray(getattr(r, name)) if r is not None else np.zeros(extent) for r in results])
    return package.save_npz(
        dest,
        dict(
            **numeric,
            valid=valid,
            year=years,
            month=np.arange(1, 13),
            multipliers=q,
            baseline_parameters=params,
            physical_parameters=q * params,
        ),
    )


def benchmark(batch, q, method, repeats, dest, record, save):
    results = {}
    report = dict(status="running", cases={})
    record["methods"][method] = report
    for name, multipliers in (("base", np.ones_like(q)), ("varied", q)):
        attempts = []
        cases = report["cases"][name] = dict(attempts=attempts)
        save()
        for i in range(repeats + 1):
            values, timing = batch.evaluate(multipliers, method)
            if i == 0:
                results[name] = values
                cases["archive"] = packet(dest / f"{method}-{name}.npz", values, batch.years, batch.params, multipliers)
            else:
                timing["repeat_alignment"] = [match(x, y) for x, y in zip(results[name], values, strict=True)]
            attempts.append(timing)
            save()
            print(method, name, i, timing["successful"], round(timing["cpu_s"], 3), flush=True)
            if timing["successful"] == 0 or batch.budget.peak() >= LIMIT_MIB:
                break
        complete = [
            row
            for row in attempts[1:]
            if row["successful"] == len(q)
            and not row["failures"]
            and all(check["status"] == "ok" for check in row["repeat_alignment"])
        ]
        if complete:
            kernels = [sum(call["cpu_s"] for call in row["calls"]) for row in complete]
            walls = [sum(call["wall_s"] for call in row["calls"]) for row in complete]
            cases["hot"] = dict(
                n=len(complete),
                cpu_s=kernels,
                wall_s=walls,
                median_cpu_s=float(np.median(kernels)),
                median_wall_s=float(np.median(walls)),
                cpu_s_per_site=float(np.median(kernels) / len(q)),
                group_cpu_s=[row["cpu_s"] for row in complete],
                group_wall_s=[row["wall_s"] for row in complete],
            )
    changed = np.flatnonzero(np.any(q != 1, axis=1))
    if len(changed):
        index = int(changed[0])
        single = np.ones_like(q)
        single[index] = q[index]
        values, timing = batch.evaluate(single, method)
        results["single"] = values
        alignment = [match(v, results["varied" if i == index else "base"][i]) for i, v in enumerate(values)]
        row = values[index]
        origin = results["base"][index]
        report["isolation"] = dict(
            changed_site=index,
            alignment=alignment,
            timing=timing,
            changed_response=bool(row is not None and origin is not None and np.any(row.estimate != origin.estimate)),
            archive=packet(dest / f"{method}-single.npz", values, batch.years, batch.params, single),
        )
    else:
        report["isolation"] = dict(status="not_requested")
    success = all(v is not None for rows in results.values() for v in rows)
    success &= all(c.get("hot", {}).get("n") == repeats for c in report["cases"].values())
    if len(changed):
        success &= report["isolation"]["changed_response"] and all(x["status"] == "ok" for x in alignment)
    report["status"] = "ok" if success else "partial"
    save()
    return results


def run(args):
    start, cpu = perf_counter(), process_time()
    os.environ.update(
        PJRT_NPROC="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
    )
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [args.cpu], "single logical CPU")
    budget = Budget(proc, cpu, args.prior_cpu_s)
    budget.check(room=True)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    source = scripts(tuple(dict.fromkeys(SOURCES)))
    record = dict(
        **identity(args),
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        source=source,
        variables=observe.VARIABLES,
        units=observe.UNITS,
        parameter_names=PARAMS,
        parameter_units=observe.PARAM_UNITS,
        month_days=observe.MONTH_DAYS.tolist(),
        methods={},
        prior_cpu_s=args.prior_cpu_s,
        tolerance=dict(atol=ATOL, rtol=RTOL),
        status="preparing",
    )

    def save():
        record.update(cpu_s=process_time() - cpu, wall_s=perf_counter() - start, peak_mib=budget.peak())
        write(dest / "run.json", record)

    save()
    try:
        batch, info, prep = prepare_bundles(args.bundle, ident, record["physics"], args.years, budget)
        record.update(
            bundles=info, preparation=prep, years=batch.years.tolist(), candidate=info[0]["bundle"]["candidate"]
        )
        q = scales(np.ones_like(batch.params) if args.scale is None else args.scale, batch.params)
        record["varied_scale"] = q.tolist()
        save()
        methods = ("loop", "vmap") if args.mode == "compare" else (args.mode,)
        outputs = {method: benchmark(batch, q, method, args.repeats, dest, record, save) for method in methods}
        if len(outputs) == 2:
            record["comparison"] = {
                name: [match(a, b) for a, b in zip(outputs["loop"][name], outputs["vmap"][name], strict=True)]
                for name in outputs["loop"]
            }
            for name in ("base", "varied"):
                a = record["methods"]["loop"]["cases"][name].get("hot")
                b = record["methods"]["vmap"]["cases"][name].get("hot")
                if a and b:
                    record.setdefault("speed_ratio_loop_over_vmap", {})[name] = a["median_cpu_s"] / b["median_cpu_s"]
        verify(
            source == scripts(tuple(dict.fromkeys(SOURCES)))
            and record["candidate"]["source"] == scripts(tuple(record["candidate"]["source"])),
            "evaluation source changed",
        )
        for item in info:
            path = Path(item["path"])
            verify(
                sha((path / "manifest.json").read_bytes()) == item["digest"]
                and daily_bundle.checksums(path) == item["bundle"]["files"],
                "bundle changed during evaluation",
            )
        record["status"] = "complete"
    except Exception as exc:
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        save()
        raise
    save()
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--bundle", type=Path, action="append", required=True)
    parser.add_argument("--years", type=int)
    parser.add_argument("--scale", type=float, nargs=4, action="append", metavar=PARAMS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mode", choices=("compare", "loop", "vmap"), default="compare")
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--prior-cpu-s", type=float, default=0.0)
    args = parser.parse_args()
    verify(args.repeats >= 2 and args.prior_cpu_s >= 0, "at least two hot repetitions")
    run(args)
