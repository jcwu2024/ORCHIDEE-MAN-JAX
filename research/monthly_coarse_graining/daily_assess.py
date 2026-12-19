"""Independent trajectory evaluation with sealed same-site interventions or full case runs.

Load physical trajectories only after forecasting. A forward pass without
observations or labels uses daily_run. No checkpoint ranking or refitting here.
"""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_run as forward
from .compact_run import OBS, interval
from .compact_score import metrics, read
from .daily_labels import ARMS
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def scores(reference, prediction, splits=()):
    """Flux totals, endpoint stocks, daily errors, and exact zero counts by period."""
    n = len(prediction)
    result = dict(all=metrics(reference, prediction))
    for split in splits:
        if split < n:
            verify(split > 0, "split")
            result[f"before_{split}"] = metrics(reference[:split], prediction[:split])
            result[f"after_{split}"] = metrics(reference[split:], prediction[split:])
    years = [metrics(reference[i : i + 365], prediction[i : i + 365]) for i in range(0, n, 365)]
    return dict(periods=result, years=years)


def events(z, values):
    """First effect of an independent intervention on physical process outputs."""

    def first(mask):
        rows = np.argwhere(mask)
        return [int(x) + 1 for x in rows[0]] if len(rows) else None

    def changed(name):
        return (z[name] > 1e-8) != (values[name] > 1e-8)

    gate = changed("humrel")
    roots = (z["roots"] > 0) != (values["roots"] > 0)
    return dict(
        first_root_support_day_layer=first(roots),
        first_supply_day_slot=first(gate),
        first_transpiration_day_slot=first(np.abs(z["transpir"] - values["transpir"]) > 1e-12),
        first_assimilation_day_slot=first(z["active"] != values["active"]),
        switched_gates=int(gate.sum()),
        affected_days=int(gate.any(axis=1).sum()),
    )


def response(base, other):
    """Response at identical meteorology, before comparing errors between models."""

    def features(x):
        y = x.mean(axis=0)
        y[2:4] = x[-1, 2:4]
        return y

    return (features(other) - features(base)).tolist()


def compare_controls(control, origin, params, clock, n):
    meta, digest, y, _ = read(control)
    verify(meta["contract"]["case"] == origin["case"] and meta["contract"]["mode"] == "control", "physical control")
    verify(meta["source"] == scripts(package.SOURCES + ("compact_run",)), "control version")
    verify(meta["offset"] == 0 and meta["days"] >= n, "physical interval")
    np.testing.assert_array_equal(meta["multipliers"], np.ones(4))
    np.testing.assert_array_equal(params, meta["origin"]["bundle"]["start"]["parameter_readback"])
    np.testing.assert_array_equal(clock, y["clock"][:n])
    return y["obs"][:n], digest


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import daily_reduced as model

    verify(0 < args.block and args.repeats > 0, "block and repeats")
    verify((args.controls is None) != (args.targets is None), "choose one evaluation protocol")
    arms = args.arms if args.targets else ["base"]
    verify(arms[0] == "base" and len(set(arms)) == len(arms), "base must be first")
    verify(not args.targets or args.days, "specify length of matched interventions")
    source = package.SOURCES + forward.SOURCES + ("compact_run", "compact_score", "daily_assess", "daily_labels")
    p, norm, receipt = fit.load_fit(args.fit, args.step)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        **identity(args),
        runtime=ident,
        source=scripts(source),
        obs=OBS,
        fit=receipt,
        sites={},
        protocol="interventions" if args.targets else "base",
        block=args.block,
        splits=args.splits,
    )
    cache = {}
    for case, ref in zip(args.cases, args.targets or args.controls, strict=True):
        (site, column, params, days, _, _), origin, met = package.load(case, ident, report["physics"])
        code = origin["bundle"]["site_code"]
        part = interval(days, int(column.clock), 0, args.days)
        initial = model.begin(p, column)
        entry = dict(
            case=origin["case"],
            initial=origin["initial"],
            weather=origin["weather"],
            first_year=met["years"][0]["year"],
            days=len(part.end_clock),
            arms={},
        )
        verify(code not in report["sites"], "duplicate site")
        report["sites"][code] = entry
        dest = root / code
        dest.mkdir()
        for name in arms:
            actual = params * np.array(ARMS[name])
            inputs = jax.block_until_ready(jax.device_put((site, initial, actual, part, p, norm)))
            (end, daily), timings = forward.simulated(inputs, args.block, args.repeats, cache)
            fields = package.flatten(daily)
            checks = forward.audit(fields, jax.device_get(initial), end)
            digest = package.save_npz(dest / (name + ".npz"), fields)
            final = package.save_npz(dest / (name + "-end.npz"), package.flatten(dict(column=end)))
            # Read the corresponding teacher only after the independent pass.
            if args.targets:
                z, proof = fit.labels(ref, origin, name, part)
                np.testing.assert_array_equal(actual, proof["parameters"])
                target = z["obs"]
            else:
                target, proof = compare_controls(ref, origin, params, fields["clock"], len(fields["clock"]))
            predicted = fields["obs"]
            row = dict(
                parameters=actual.tolist(),
                reference=proof,
                daily=digest,
                final=final,
                **checks,
                **timings,
                **scores(target, predicted, args.splits),
            )
            if name == "base":
                base = target, predicted
                if args.targets:
                    labels = z
            else:
                row.update(
                    physical_events=events(labels, z),
                    physical_response=response(base[0], target),
                    predicted_response=response(base[1], predicted),
                )
            entry["arms"][name] = row
            report.update(
                peak_mib=proc.memory_info().peak_wset / 2**20, cpu_s=process_time() - c, wall_s=perf_counter() - t
            )
            write(root / "run.json", report)
            m = row["periods"]["all"]
            print(
                code,
                name,
                [round(m["metrics"][k]["percent"], 3) if m["metrics"][k]["percent"] is not None else None for k in OBS],
                m["physical_zeros"],
                m["predicted_zeros"],
                timings["samples"],
                flush=True,
            )
    verify(scripts(source) == report["source"], "model changed during evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output", "fit"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("cases", "controls", "targets"):
        parser.add_argument("--" + k, type=Path, nargs="+", required=k == "cases")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--splits", type=int, nargs="*", default=[365, 1095, 2190])
    parser.add_argument("--step", type=int)
    parser.add_argument("--days", type=int)
    parser.add_argument("--block", type=int, default=1095)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cpu", type=int, default=14)
    run(parser.parse_args())
