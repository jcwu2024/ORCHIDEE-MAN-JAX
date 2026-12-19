"""Read the completed finer shadow arms after the optional probe was resource-stopped."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_inverse as inverse
from . import long_events, long_panel, shared_gradient
from .delivery_capture import sha, verify
from .fit_water import scripts

STEPS = (1e-7, 1e-8)


def observations(path, digest):
    verify(long_panel.file_sha(path) == digest, "trace digest")
    with np.load(path, allow_pickle=False) as archive:
        obs = archive["obs"]
    verify(obs.shape == (48 * 365, 6) and np.isfinite(obs).all(), "complete 48-year arm")
    return np.asarray(inverse.observe(obs))


def run(args):
    import psutil

    proc = psutil.Process()
    proc.cpu_affinity([0])
    verify(long_panel.free_virtual_kib() > long_events.MIN_VIRTUAL_KIB, "available virtual memory below 8 GiB")
    t, c = perf_counter(), process_time()
    raw = (args.finer / "run.json").read_bytes()
    report = json.loads(raw)
    original_raw = (args.gradient / "run.json").read_bytes()
    first_raw = (args.events / "run.json").read_bytes()
    original, first = json.loads(original_raw), json.loads(first_raw)
    verify(report["gradient"] == sha(original_raw) and report["events"] == sha(first_raw), "original report identity")
    verify(report["source"] == scripts(tuple(report["source"])), "finer source changed")
    verify(report["steps"] == list(STEPS) and len(report["arms"]) == 16, "all finer shadow arms")
    base = observations(args.events / "base.npz", first["arms"]["base"]["sha"])
    ref = package.read_npz(
        args.gradient / long_events.SITE / "derivatives.npz", original["sites"][long_events.SITE]["derivatives"]
    )
    long_events.gap(base, ref["observations"])
    finite = np.zeros((2, len(base), 4))
    rows, arrays = {}, {}
    for i, h in enumerate(STEPS):
        for axis in range(4):
            sides = []
            for sign in (-1, 1):
                slug = f"{h}-{axis}-{sign}"
                arm = report["arms"][slug]
                values = observations(args.finer / f"trace-{slug}.npz", arm["sha"])
                arrays[slug] = values
                sides.append(values)
            a, b = sides
            finite[i, :, axis] = (b - a) / (2 * h)
            lower, upper = (base - a) / h, (b - base) / h
            reference = ref["jacobian"][:, axis] / ref["sigma"]
            error = finite[i, :, axis] / ref["sigma"] - reference
            rows[f"{h}-{axis}"] = dict(
                relative_l2=float(np.linalg.norm(error) / np.linalg.norm(reference)),
                max_abs_normalized=float(np.max(abs(error))),
                lower_upper_diff_norm=float(np.linalg.norm((lower - upper) / ref["sigma"])),
                perturbation_norms=[float(np.linalg.norm((x - base) / ref["sigma"])) for x in sides],
            )
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    result = dict(
        finer_report=sha(raw),
        prior=sha(first_raw),
        gradient=sha(original_raw),
        steps=list(STEPS),
        source=scripts(
            ("long_events_readback", "long_events_steps", "long_events", "daily_inverse", "shared_gradient")
        ),
        zero_control=report["zero_control"],
        original_probe_status="not_completed_memory_gate",
        gate_changes={
            k: {name: v for name, v in arm["shadow"].items() if v["changes"]} for k, arm in report["arms"].items()
        },
        age={k: r["age"] for k, r in report["arms"].items()},
        pairs=rows,
        agreement=shared_gradient.fd_agreement(ref["jacobian"], finite, ref["sigma"]),
        arrays=package.save_npz(
            dest / "finer.npz", dict(finite=finite, jacobian=ref["jacobian"], sigma=ref["sigma"], **arrays)
        ),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    long_panel.save_json(dest / "run.json", result)
    long_panel.save_json(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes())))
    print(result["agreement"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("gradient", "events", "finer", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
