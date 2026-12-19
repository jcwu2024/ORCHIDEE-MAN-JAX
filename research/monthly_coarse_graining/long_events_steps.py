"""Uniform finer-step follow-up to the frozen 021 long-event experiment."""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_inverse as inverse
from . import daily_reduced as model
from . import long_events as event
from . import long_gradient, long_panel, long_shared, shared_gradient
from .compact_run import PARAMS
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

STEPS = (1e-7, 1e-8)
EVENT_DAY = 13435
COHORT = 1
SOURCES = ("long_events_steps", *event.SOURCES)


class Budget(event.Budget):
    def __init__(self, proc, started, prior):
        super().__init__(proc, started)
        self.prior = prior

    def check(self):
        super().check()
        verify(self.prior + process_time() - self.started < event.LIMIT_CPU, "combined 600 core-second budget")


def compare_branches(a, b):
    verify(set(a) == set(b), "trace schema changed")
    gaps = []
    for k in a:
        verify(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype, "trace shape " + k)
        if a[k].dtype.kind in "biu":
            np.testing.assert_array_equal(a[k], b[k])
        else:
            gaps.append(event.gap(a[k], b[k]))
    return max(gaps, default=0.0)


def gate_detail(branch):
    return dict(
        age=float(branch["age"][EVENT_DAY - 1, COHORT]),
        risk=float(branch["risk"][EVENT_DAY - 1, COHORT]),
        active=bool(branch["age_gate"][EVENT_DAY - 1, COHORT]),
        turnover=float(branch["turnover"][EVENT_DAY - 1].sum()),
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    verify(
        args.cpu == 0 and long_panel.free_virtual_kib() > event.MIN_VIRTUAL_KIB,
        "CPU0 and >8 GiB virtual memory required",
    )
    os.environ.update(long_panel.ENV)
    proc, ident = runtime(args)
    original_raw = (args.gradient / "run.json").read_bytes()
    previous_raw = (args.events / "run.json").read_bytes()
    original = json.loads(original_raw)
    previous = json.loads(previous_raw)
    ref = original["sites"][event.SITE]
    verify(
        long_panel.read_json(args.gradient / "complete.json")["run"] == sha(original_raw)
        and long_panel.read_json(args.events / "complete.json")["run"] == sha(previous_raw)
        and previous["gradient"] == sha(original_raw)
        and previous["stage"] == "complete",
        "frozen reports",
    )
    verify(previous["source"] == scripts(event.SOURCES), "shadow source changed")
    budget = Budget(proc, cpu, previous["cpu_s"])
    import jax

    backend, ck, candidate, _, digest = long_shared.fixed_training_candidate(args.fit, args.training)
    verify(
        backend.name == "daily"
        and candidate == original["candidate"] == previous["candidate"]
        and digest == original["training_report"],
        "same training candidate",
    )
    years, receipt = long_shared.fixed_physics(args.physical, event.SITE)
    verify(years == long_gradient.YEARS and receipt == ref["physical_admission"], "same physical admission")
    case, target, checks = long_shared.verify_and_load(args, event.SITE, years, ident)
    verify(case.origin == ref["case"] and checks == ref["physical"], "same physical case")
    np.testing.assert_array_equal(case.params, ref["baseline_parameters"])
    del target
    derivative = package.read_npz(args.gradient / event.SITE / "derivatives.npz", ref["derivatives"])
    prior_trace = package.read_npz(args.events / "base.npz", previous["arms"]["base"]["sha"])
    prior_daily = package.read_npz(args.gradient / event.SITE / "base.npz", ref["base_daily"])
    prior_probe = package.read_npz(args.gradient / event.SITE / "branch-base.npz", ref["baseline_probe"])
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(SOURCES),
        candidate=candidate,
        site=event.SITE,
        gradient=sha(original_raw),
        events=sha(previous_raw),
        steps=list(STEPS),
        parameter_axes=PARAMS,
        prior_cpu_s=previous["cpu_s"],
        builds={},
        timings={},
        arms={},
        pairs={},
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

    predictor = backend(args.fit, ck)
    record["stage"] = "weather"
    save()
    initial, encoded = long_gradient.encode_weather(model, predictor, case, budget, record)
    values = jax.block_until_ready(
        jax.device_put((case.site, initial, case.params, encoded, predictor.p, predictor.norm))
    )
    q = np.ones(4, dtype=np.float64)
    keys = [(h, axis, sign) for h in STEPS for axis in range(4) for sign in (-1, 1)]
    record["stage"] = "trace"
    save()
    executable = budget.compile(event.trace_trajectory, record, "trace", q, *values)
    (end, output), record["timings"]["trace_base"] = budget.call(executable, q, *values)
    obs, base = event.trace_arrays(output)
    record["zero_control"] = dict(
        daily=shared_gradient.compare_forward(package.flatten(output[0]), prior_daily),
        shadow_max_absolute=compare_branches(base | {"obs": obs}, prior_trace),
        age=gate_detail(base),
    )
    verify(int(end.clock) == prior_daily["clock"][-1], "base clock")
    base_values = np.asarray(inverse.observe(obs))
    event.gap(base_values, derivative["observations"])
    del prior_trace, prior_daily, output, end, obs
    save()
    observations = {}
    for h, axis, sign in keys:
        slug = f"{h}-{axis}-{sign}"
        scale = q + h * sign * np.eye(4)[axis]
        (_, output), timing = budget.call(executable, scale, *values)
        obs, branch = event.trace_arrays(output)
        observations[slug] = np.asarray(inverse.observe(obs))
        record["arms"][slug] = dict(
            shadow=event.gate_changes(base, branch),
            age=gate_detail(branch),
            trace=timing,
            sha=package.save_npz(args.output / f"trace-{slug}.npz", branch | {"obs": obs}),
        )
        del branch, obs, output
        save()
        print("trace", slug, flush=True)
    del executable, base
    jax.clear_caches()
    gc.collect()

    record["stage"] = "original_probe"
    save()
    _, _, _, probe = long_gradient.model_functions(model)
    executable = budget.compile(probe, record, "original_probe", q, *values)
    baseline, record["timings"]["probe_base"] = budget.call(executable, q, *values)
    record["zero_control"]["original_probe_max_absolute"] = compare_branches(
        long_gradient.probe_data(baseline), prior_probe
    )
    save()
    for h, axis, sign in keys:
        slug = f"{h}-{axis}-{sign}"
        scale = q + h * sign * np.eye(4)[axis]
        result, timing = budget.call(executable, scale, *values)
        row = record["arms"][slug]
        row.update(
            original_probe=long_gradient.gate_events(baseline, result),
            probe=timing,
            readout_gap=event.gap(np.asarray(result.values), observations[slug]),
            probe_sha=package.save_npz(args.output / f"probe-{slug}.npz", long_gradient.probe_data(result)),
        )
        del result
        save()
        print("probe", slug, flush=True)

    finite = np.zeros((2, len(base_values), 4))
    for i, h in enumerate(STEPS):
        for axis in range(4):
            a, b = (observations[f"{h}-{axis}-{sign}"] for sign in (-1, 1))
            finite[i, :, axis] = (b - a) / (2 * h)
            lo, hi = (base_values - a) / h, (b - base_values) / h
            scaled = derivative["sigma"]
            reference = derivative["jacobian"][:, axis] / scaled
            predicted = finite[i, :, axis] / scaled
            record["pairs"][f"{h}-{axis}"] = dict(
                relative_l2=float(np.linalg.norm(predicted - reference) / np.linalg.norm(reference)),
                max_abs_normalized=float(np.max(abs(predicted - reference))),
                lower_upper_diff_norm=float(np.linalg.norm((lo - hi) / scaled)),
                perturbation_norms=[float(np.linalg.norm((x - base_values) / scaled)) for x in (a, b)],
            )
    record["agreement"] = shared_gradient.fd_agreement(derivative["jacobian"], finite, derivative["sigma"])
    record["derivatives"] = package.save_npz(
        args.output / "finer.npz",
        dict(finite=finite, sigma=derivative["sigma"], jacobian=derivative["jacobian"], **observations),
    )
    record["stage"] = "complete"
    verify(
        record["source"] == scripts(SOURCES)
        and sha((args.gradient / "run.json").read_bytes()) == record["gradient"]
        and sha((args.events / "run.json").read_bytes()) == record["events"],
        "source or original result changed",
    )
    save()
    long_panel.save_json(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))
    print(record["agreement"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "physical", "fit", "training", "gradient", "events", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=0)
    run(parser.parse_args())
