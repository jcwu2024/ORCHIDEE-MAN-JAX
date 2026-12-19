"""Compare the no-feedback flux extension with the original self-running model."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_run, flux_fit
from . import shared_data as data
from .compact_run import compile_checked, execute
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = flux_fit.SOURCES + daily_run.SOURCES + ("flux_measure",)


def compare(direct, model, days):
    """Check common prognostic outputs, not machine identity after regrouping."""
    verify(len(direct["clock"]) == len(model["clock"]) == days, "length")
    errors = {}
    for k in (
        "obs",
        "clock",
        "active",
        "supplied",
        "inundation",
        "h_mean",
        "carbon.live_carbon",
        "carbon.balance",
        "carbon.valid",
    ):
        a, b = direct[k], model[k]
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=0, err_msg=k)
            errors[k] = float(np.max(np.abs(a - b)))
        else:
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(direct["obs"][:, 0] == 0, model["obs"][:, 0] == 0)
    return errors


def gradient_report(grad):
    """Separate non-finite entries from overflows in the diagnostic norm."""
    import jax

    norms = {}
    counts = {}
    for key, value in grad.items():
        a = np.concatenate([np.asarray(t).ravel() for t in jax.tree.leaves(value)])
        counts[key] = int((~np.isfinite(a)).sum())
        if counts[key]:
            norms[key] = None
            continue
        scale = np.abs(a).max(initial=0.0)
        norms[key] = float(scale * np.linalg.norm(a / scale)) if scale else 0.0
        if not np.isfinite(norms[key]):
            norms[key] = None
    return norms, counts


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import daily_reduced as direct
    from . import flux_model as model

    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    n = args.years * 365
    verify(1 <= args.years <= 6 and args.repeats >= 1, "measure settings")
    record = dict(**identity(args), runtime=ident, source=scripts(SOURCES), sites={}, builds={})
    ds = data.Training(args.panel, ident, record["physics"], args.years, args.prefix, case_cache=2)
    ck = flux_fit.assess.provenance(args.fit, None, ds.roster)
    p, norm, _ = fit.load_fit(args.fit)
    ext, _, start = flux_fit.initialize(args.fit, None, ds.roster, 2190, ck["network"])
    verify(start == ck and np.all(np.asarray(ext["water_context"]) == 0), "neutral initial weights")
    record.update(fit=ck, roster=ds.roster, days=n)
    cache = {}
    for name in args.site:
        case = ds.case(name)
        output = {}
        record["sites"][name] = row = dict(case=case.origin["case"])
        for tag, engine, weights in (("original", direct, p), ("augmented", model, ext)):
            inputs = jax.block_until_ready(
                jax.device_put((case.site, case.state, case.params, case.days, weights, norm))
            )
            if tag not in cache:
                cache[tag], record["builds"][tag] = compile_checked(engine.integrate, *inputs)
            times = []
            first = None
            for i in range(args.repeats):
                result, elapsed = execute(cache[tag], *inputs)
                times.append(elapsed)
                if i:
                    jax.tree.map(np.testing.assert_array_equal, first, result)
                else:
                    first = result
            end, daily = jax.device_get(first)
            fields = package.flatten(daily)
            init = engine.begin(weights, case.state)
            check = daily_run.audit(fields, init, end)
            output[tag] = fields
            row[tag] = dict(**check, times=times)
        row["common"] = compare(output["original"], output["augmented"], n)
        f = output["augmented"]
        _, z = data.reference(args.panel, ds.rows[name], case, "base")
        row["water"] = {
            k: dict(
                total=float(f[k].sum()),
                target=float(z[k].sum()),
                rmse=float(np.sqrt(np.mean((f[k] - z[k].sum(axis=1)) ** 2))),
            )
            for k in ("transpir", "wet", "bare")
        }
        row["canopy_max"] = float(f["canopy_balance"].max())
        arrays = package.flatten(dict(daily=daily, column=end))
        row["archive"] = package.save_npz(dest / (name + ".npz"), arrays)
        write(dest / "run.json", record)
        if args.grad:
            data_item = flux_fit.read(ds, name, "base")
            inputs = jax.block_until_ready(jax.device_put((ext, norm, *data_item)))
            if "grad" not in cache:
                cache["grad"], record["builds"]["grad"] = compile_checked(
                    jax.value_and_grad(flux_fit.objective, has_aux=True), *inputs
                )
            ((loss, parts), grad), timing = execute(cache["grad"], *inputs)
            norms, counts = gradient_report(grad)
            row["gradient"] = dict(
                loss=float(loss) if np.isfinite(loss) else None, norms=norms, nonfinite=counts, execution=timing
            )
            write(dest / "run.json", record)
            verify(np.isfinite(loss) and all(v is not None for v in norms.values()), "gradient")
            row["gradient"]["parts"] = parts[0].tolist()
        record.update(
            cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(dest / "run.json", record)
        print(name, row["common"], row.get("gradient", {}).get("execution"), record["peak_mib"], flush=True)
    verify(record["source"] == scripts(SOURCES), "measurement code changed")
    record.update(complete=True)
    write(dest / "run.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "output", "fit"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--site", nargs="+", required=True)
    parser.add_argument("--years", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--prefix", type=int)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--grad", action="store_true")
    run(parser.parse_args())
