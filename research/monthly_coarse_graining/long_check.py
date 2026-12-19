"""Measure value and weight gradients for the fixed first long training arm."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_joint as joint
from . import long_fit as fit
from . import long_labels, long_panel, shared_data
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


def one(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    record = dict(**identity(args), runtime=ident, source=scripts(fit.SOURCES + ("long_check",)), mode=args.mode)
    verify(record["physics"] == long_panel.PHYSICS, "physical tree")
    code, arm = long_labels.SITES[0], "base"
    roster = shared_data.roster(args.panel, "train")
    p, norm, start = fit.start(args.fit, roster, dict(seed=17, width=24, memory=48))
    raw = (args.labels / "labels" / code / "run.json").read_bytes()
    ref = json.loads(raw)
    prior = next(r for r in roster["rows"] if r["site"] == code)
    verify(
        ref["method"] == long_panel.file_sha(long_labels.__file__)
        and ref["status"] == "ok"
        and ref["old_labels"] == prior["report"]
        and ref["arms"][arm]["base_control"]["pass_all"]
        and ref["arms"][arm]["prefix"]["pass_all"]
        and ref["arms"][arm]["readback"]["all_exact"],
        "first training base",
    )
    row = dict(site=code, report=sha(raw), case=ref["origin"]["case"], arms={arm: ref["arms"][arm]["sha"]})
    n = fit.YEARS.get(args.mode, 6) * 365
    case = fit.case_input(args.physical, row, ident, n)
    values = jax.block_until_ready(jax.device_put((p, norm, *fit.example(args.labels, row, case, arm))))
    fn = (
        partial(joint.objective, emphasis=1.0)
        if args.mode == "direct6"
        else partial(fit.objective, cut=args.mode == "cut24", emphasis=1.0)
    )
    exe, build = compile_checked(jax.value_and_grad(fn, has_aux=True), *values)
    ((loss, (parts, stats)), g), sample = execute(exe, *values)
    arrays = {f"leaf{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(g))}
    arrays.update(loss=np.asarray(loss), parts=np.asarray(parts), stats=np.asarray(stats))
    verify(all(np.isfinite(v).all() for v in arrays.values()), "nonfinite gradient")
    normg = float(np.sqrt(sum(np.sum(v**2) for k, v in arrays.items() if k.startswith("leaf"))))
    verify(normg > 0, "zero gradient")
    dest = args.output / args.mode
    dest.mkdir(parents=True, exist_ok=False)
    record.update(
        start=start,
        row=row,
        days=n,
        build=build,
        sample=sample,
        loss=float(loss),
        gradient=normg,
        saved=package.save_npz(dest / "weights-grad.npz", arrays),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - c,
    )
    write(dest / "run.json", record)
    print(args.mode, float(loss), normg, build, sample, record["peak_mib"], flush=True)


def compare(folder):
    results = {}
    for first, second in (("direct6", "span6"), ("span24", "cut24")):
        reports, rows = [], []
        for name in (first, second):
            run = folder / name / "run.json"
            r = json.loads(run.read_bytes())
            verify(r["mode"] == name and r["source"] == scripts(fit.SOURCES + ("long_check",)), "source receipt")
            reports.append(r)
            rows.append(package.read_npz(run.parent / "weights-grad.npz", r["saved"]))
        verify(
            all(reports[0][k] == reports[1][k] for k in ("start", "row", "days", "source", "physics")),
            "unmatched gradient controls",
        )
        a, b = rows
        verify(set(a) == set(b), "gradient fields")
        report = {}
        for key in ("loss", "parts", "stats"):
            np.testing.assert_allclose(a[key], b[key], rtol=1.0e-11, atol=1.0e-10)
            report[key] = float(np.max(np.abs(a[key] - b[key])))
        x, y = (np.concatenate([v[k].ravel() for k in sorted(a) if k.startswith("leaf")]) for v in rows)
        if first == "direct6":
            np.testing.assert_allclose(x, y, rtol=1.0e-9, atol=1.0e-10)
        report.update(
            max_abs=float(np.max(abs(x - y))),
            delta_norm=float(np.linalg.norm(x - y)),
            relative=float(np.linalg.norm(x - y) / np.linalg.norm(x)),
            cosine=float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))),
            count=int(len(x)),
            first=reports[0]["saved"],
            second=reports[1]["saved"],
        )
        results[first + "_" + second] = report
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=(*fit.YEARS, "direct6", "compare"))
    for name in ("root", "cache", "panel", "fit", "physical", "labels"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "compare":
        result = compare(args.output)
        with (args.output / "compare.json").open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(result)
    else:
        one(args)
