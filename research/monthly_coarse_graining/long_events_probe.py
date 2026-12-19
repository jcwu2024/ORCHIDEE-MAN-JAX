"""Finish the original gate probe for the sixteen already saved finer arms."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_inverse as inverse
from . import daily_reduced as model
from . import long_events as event
from . import long_events_steps as finer
from . import long_gradient, long_panel, long_shared, shared_gradient
from .compact_run import PARAMS
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = ("long_events_probe", "long_events_readback", *finer.SOURCES)


def archive(path, digest):
    verify(long_panel.file_sha(path) == digest, "archive digest")
    with np.load(path, allow_pickle=False) as data:
        return data["obs"]


def run(args):
    start, cpu = perf_counter(), process_time()
    verify(
        args.cpu == 0 and long_panel.free_virtual_kib() > event.MIN_VIRTUAL_KIB,
        "CPU0 and >8 GiB virtual memory required",
    )
    os.environ.update(long_panel.ENV)
    proc, ident = runtime(args)
    import jax

    original_raw = (args.gradient / "run.json").read_bytes()
    events_raw = (args.events / "run.json").read_bytes()
    finer_raw = (args.finer / "run.json").read_bytes()
    readback_raw = (args.readback / "run.json").read_bytes()
    original, events, shadow, readback = map(json.loads, (original_raw, events_raw, finer_raw, readback_raw))
    verify(
        readback["gradient"] == sha(original_raw)
        and readback["prior"] == sha(events_raw)
        and readback["finer_report"] == sha(finer_raw)
        and long_panel.read_json(args.readback / "complete.json")["run"] == sha(readback_raw),
        "frozen readback",
    )
    verify(readback["source"] == scripts(tuple(readback["source"])), "readback source changed")
    verify(len(shadow["arms"]) == 16, "uniform finer design")
    budget = finer.Budget(proc, cpu, events["cpu_s"] + shadow["cpu_s"] + readback["cpu_s"])
    ref = original["sites"][event.SITE]
    backend, ck, candidate, _, train_sha = long_shared.fixed_training_candidate(args.fit, args.training)
    verify(
        backend.name == "daily"
        and candidate == original["candidate"] == shadow["candidate"]
        and train_sha == original["training_report"],
        "candidate identity",
    )
    years, receipt = long_shared.fixed_physics(args.physical, event.SITE)
    verify(years == long_gradient.YEARS and receipt == ref["physical_admission"], "physical admission changed")
    case, target, checks = long_shared.verify_and_load(args, event.SITE, years, ident)
    verify(case.origin == ref["case"] and checks == ref["physical"], "physical case changed")
    np.testing.assert_array_equal(case.params, ref["baseline_parameters"])
    del target
    baseline = package.read_npz(args.gradient / event.SITE / "branch-base.npz", ref["baseline_probe"])
    derived = package.read_npz(args.readback / "finer.npz", readback["arrays"])
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(SOURCES),
        candidate=candidate,
        site=event.SITE,
        gradient=sha(original_raw),
        events=sha(events_raw),
        finer=sha(finer_raw),
        readback=sha(readback_raw),
        steps=list(finer.STEPS),
        parameters=PARAMS,
        builds={},
        timings={},
        arms={},
        prior_cpu_s=budget.prior,
    )
    args.output.mkdir(parents=True, exist_ok=False)

    def save():
        record.update(
            cpu_s=process_time() - cpu,
            combined_cpu_s=budget.prior + process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=budget.peak(),
        )
        long_panel.save_json(args.output / "run.json", record)

    record["stage"] = "weather"
    save()
    predictor = backend(args.fit, ck)
    initial, encoded = long_gradient.encode_weather(model, predictor, case, budget, record)
    values = jax.block_until_ready(
        jax.device_put((case.site, initial, case.params, encoded, predictor.p, predictor.norm))
    )
    q = np.ones(4, dtype=np.float64)
    record["stage"] = "original_probe"
    save()
    _, _, _, probe = long_gradient.model_functions(model)
    executable = budget.compile(probe, record, "probe", q, *values)
    base, record["timings"]["base"] = budget.call(executable, q, *values)
    record["base_gap"] = finer.compare_branches(long_gradient.probe_data(base), baseline)
    save()
    for h in finer.STEPS:
        for axis in range(4):
            for sign in (-1, 1):
                slug = f"{h}-{axis}-{sign}"
                q_arm = q + h * sign * np.eye(4)[axis]
                result, elapsed = budget.call(executable, q_arm, *values)
                record["arms"][slug] = dict(
                    events=long_gradient.gate_events(base, result),
                    timing=elapsed,
                    readback_gap=event.gap(np.asarray(result.values), derived[slug]),
                    sha=package.save_npz(args.output / f"probe-{slug}.npz", long_gradient.probe_data(result)),
                )
                del result
                save()
                print(slug, "fixed gates", record["arms"][slug]["events"]["observed_fixed"], flush=True)
    del executable, base
    jax.clear_caches()

    record["stage"] = "subtraction_order"
    save()
    # Observation aggregation is linear. Compare the same finite slopes
    # computed by subtracting daily values before the monthly summation.
    # This diagnostic cannot alter the original FD acceptance result.
    alternate = np.zeros_like(derived["finite"])
    for i, h in enumerate(finer.STEPS):
        for axis in range(4):
            names = [f"{h}-{axis}-{sign}" for sign in (-1, 1)]
            a, b = [archive(args.finer / f"trace-{name}.npz", shadow["arms"][name]["sha"]) for name in names]
            alternate[i, :, axis] = np.asarray(inverse.observe((b - a) / (2 * h)))
    record["subtraction_order"] = dict(
        after_aggregation=readback["agreement"],
        before_aggregation=shared_gradient.fd_agreement(derived["jacobian"], alternate, derived["sigma"]),
        max_abs_normalized=np.max(
            np.abs(alternate - derived["finite"]) / derived["sigma"][None, :, None], axis=1
        ).tolist(),
        data=package.save_npz(
            args.output / "subtraction-order.npz",
            dict(
                before_aggregation=alternate,
                after_aggregation=derived["finite"],
                jacobian=derived["jacobian"],
                sigma=derived["sigma"],
            ),
        ),
    )
    record["stage"] = "complete"
    verify(record["source"] == scripts(SOURCES), "source changed")
    budget.check()
    save()
    long_panel.save_json(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    print(record["subtraction_order"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "root",
        "panel",
        "physical",
        "fit",
        "training",
        "gradient",
        "events",
        "finer",
        "readback",
        "output",
        "cache",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=0)
    run(p.parse_args())
