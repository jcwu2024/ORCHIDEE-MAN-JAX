"""Validate the resource experiment receipts independently of elapsed time or hardware."""

import argparse
import ast
import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from . import training_data as data
from . import training_probe as core
from . import training_stream_bench as stream
from . import training_timing as bench
from .delivery_capture import sha, verify
from .fit_water import scripts

CHECKS = {"USDA2", "non-consecutive source clock"}
ERRORS = {"loss", "parts", "stats", "gradient", "average", "candidate", "obs", "adam", "terminal"}
PACKETS = {6: 8, 24: 2, 48: 2}
PHYSICS = data.long_panel.PHYSICS


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha(raw)


def sealed(folder):
    result, digest = read(folder / "run.json")
    verify(read(folder / "complete.json")[0] == {"run": digest}, f"broken seal {folder.name}")
    return result, digest


def packet(folder, years, plan):
    record, digest = sealed(folder)
    sites = list(data.roster(years, PACKETS[years]))
    verify(
        record["physics"] == PHYSICS
        and record["purpose"] == data.PURPOSE
        and record["source"] == scripts(data.SOURCES)
        and record["plan"] == plan
        and record["precision"] == "float64"
        and record["years"] == years
        and record["sites"] == sites
        and set(record["cases"]) == set(sites)
        and record["origin"]
        == dict(step=1460, weights=data.checked_fit.WEIGHT_SHA, report=data.checked_fit.PRE, network=data.CONFIG),
        "packet identity",
    )
    for site, row in record["cases"].items():
        verify(
            row["site"] == site and row["group"] == "train" and row["arm"] == "base" and row["exact"], "training cohort"
        )
    return dict(run=digest, source_git=record["git"], weights=record["origin"]["weights"])


def audit_vector(path, meta):
    """Called once before disposal. Hash, schema and finiteness checks without exporting values."""
    verify(sha(path.read_bytes()) == meta["sha"], "comparison vector hash")
    size = meta["binding"]["batch"]
    daily = [size, meta["binding"]["years"] * 365, 6]
    with np.load(path, allow_pickle=False) as arrays:
        shapes = {
            "loss": (size,),
            "parts": (size, 15),
            "stats": (size, 9),
            "gradient": (size, core.N_PARAM),
            "candidate": (core.N_PARAM,),
            "average": (core.N_PARAM,),
            "obs": tuple(daily),
        }
        names = set(shapes) | {f"terminal_{i}" for i in range(17)} | {f"adam_{i}" for i in range(53)}
        verify(len(arrays.files) == 77 and set(arrays.files) == names, "snapshot fields")
        for k in arrays.files:
            a = arrays[k]
            verify(np.isfinite(a).all(), "nonfinite control")
            if k in shapes:
                verify(a.shape == shapes[k] and a.dtype == np.float64, "snapshot schema " + k)


def comparison(r, ref_name, binding_sha):
    p = r["parity"]
    y, b = r["years"], r["batch"]
    verify(r["size"] == dict(rows=b, per_gradient=core.N_PARAM, daily=[b, 365 * y, 6], fields=77), "shape")
    verify(p["binding"] == binding_sha and p["reference"] == ref_name, "reference substitution")
    verify(p["passed"] is True and p["exact"] == {"flux_sign": True, "counts": True}, "discrete comparison")
    verify(
        set(p["errors"]) == ERRORS and all(0 <= x <= core.ATOL for x in p["errors"].values()), "numerical comparison"
    )
    verify(0 <= r["max_live"] < core.ATOL, "carbon balance")
    rejected = r.get("rejected", {})
    verify(
        set(rejected) == (CHECKS if r["invalid"] else set()) and all(k in v for k, v in rejected.items()),
        "negative controls",
    )
    if r["oracle"]:
        verify(not any(p["errors"].values()), "nonzero oracle difference")


def timing(tab, years, batch, repeat):
    warm = tab["warm"]
    verify(len(warm) == repeat >= 3, "repeat count")
    for trial in [tab["first"], *warm]:
        verify(
            math.isfinite(trial["wall_s"])
            and trial["wall_s"] > 0
            and math.isfinite(trial["cpu_s"])
            and trial["cpu_s"] >= 0,
            "invalid duration",
        )
    stats = bench.describe(warm, years, batch)
    verify(stats == tab["stats"], "timing summary")
    return stats


def device_memory(r):
    """Cumulative allocator peaks and external free-memory snapshots are different quantities."""
    if r["platform"] != "gpu":
        return {}

    def snapshot(text):
        header, row = csv.reader(text.splitlines(), skipinitialspace=True)
        fields = dict(zip(header, row, strict=True))
        verify(fields["name"] == r["device"], "device mismatch")
        return int(fields["memory.free [MiB]"].split()[0])

    stats = r["mem"]["warm_step"]["device"]
    build = r["mem"]["compiled" if r["mode"] == "stream" else "compiled_step"]["device"]
    verify(
        0 <= build["peak_bytes_in_use"] <= stats["peak_bytes_in_use"] <= stats["peak_pool_bytes"]
        and stats["bytes_limit"] > 0,
        "GPU allocator statistics",
    )
    return dict(
        device_build_peak_mib=build["peak_bytes_in_use"] / bench.MIB,
        device_peak_pool_mib=stats["peak_pool_bytes"] / bench.MIB,
        device_limit_mib=stats["bytes_limit"] / bench.MIB,
        preallocate=r["environment"]["XLA_PYTHON_CLIENT_PREALLOCATE"],
        xla_flags=r["environment"].get("XLA_FLAGS") or "",
        initial_free_mib=snapshot(r["initial_gpu"]),
        final_free_mib=snapshot(r["final_gpu"]),
    )


def metrics(r):
    y, b, n = r["years"], r["batch"], r["repeat"]
    mem = r["mem"]["warm_step"]
    step = timing(r["timing"]["step"], y, b, n)
    forward = timing(r["timing"]["forward"], y, b, n)
    dev = mem["device"]
    if r["platform"] == "gpu":
        verify(dev["peak_bytes_in_use"] > 0 and r["initial_gpu"] and r["final_gpu"], "GPU accounting")
    streaming = r["mode"] == "stream"
    if streaming:
        verify(b == 1 and r["block"] > 0 and r["blocks"] * r["block"] == 365 * y, "stream tiling")
        builds = list(r["kernels"].values())
        transfer = ""
    else:
        builds = [v["build"] for v in r["timing"].values()]
        transfer = r["transfer"]["wall_s"]
    err = r["parity"]["errors"]
    return dict(
        reference=r["parity"]["reference"],
        control_sha=r["parity"]["binding"],
        cpus=",".join(map(str, r["cpus"])),
        negative_checks=len(r.get("rejected", {})),
        load_s=r["load"]["wall_s"],
        transfer_s=transfer,
        lower_compile_s=sum(row[k]["wall_s"] for row in builds for k in ("lower", "compile")),
        forward_first_s=r["timing"]["forward"]["first"]["wall_s"],
        forward_s=forward["wall_s"]["median"],
        forward_min_s=forward["wall_s"]["minimum"],
        forward_max_s=forward["wall_s"]["maximum"],
        step_first_s=r["timing"]["step"]["first"]["wall_s"],
        step_s=step["wall_s"]["median"],
        step_min_s=step["wall_s"]["minimum"],
        step_max_s=step["wall_s"]["maximum"],
        step_cpu_s=step["cpu_s"]["median"],
        per_trajectory_s=step["per_example_s"],
        simulated_years_s=step["simulated_years_s"],
        process_peak_mib=mem["peak_mib"],
        largest_executable_temp_mib=max(t["temp_bytes"] for t in builds) / bench.MIB,
        device_peak_mib=dev["peak_bytes_in_use"] / bench.MIB if dev else "",
        max_gradient_diff=err["gradient"],
        max_candidate_diff=err["candidate"],
        max_diff=max(err.values()),
        max_live=r["max_live"],
        **device_memory(r),
    )


def reference(key, records, sources, folder, binding, scratch):
    raw = (folder / key / "control.json").read_bytes()
    meta = json.loads(raw)
    verify(meta["source"] == sources and meta["binding"] == binding, "oracle source or binding")
    name, y, b = meta["control"], binding["years"], binding["batch"]
    ref = records[name][0]
    verify(
        ref["status"] == "passed"
        and ref["oracle"] is True
        and ref["platform"] == "cpu"
        and len(ref["cpus"]) == 1
        and not ref["block"]
        and ref["mode"] == ("legacy" if y == 6 and b <= 2 else "serial")
        and (ref["years"], ref["batch"]) == (y, b)
        and ref["inputs"] == binding["inputs"]
        and ref["source"] == sources,
        "oracle eligibility",
    )
    if scratch:
        audit_vector(folder / key / "vectors.npz", meta)
    return name, sha(raw), raw


def interrupted(folder, item):
    """Bind a fatal native signal to its last, unmodified stage receipt. No performance scores."""
    r, digest = item
    evidence, marker = read(folder / "interrupted.json")
    verify(
        r["status"] == evidence["stage"] == "run_step"
        and r["platform"] == "gpu"
        and evidence["run"] == digest
        and not (folder / "complete.json").exists()
        and evidence["signal"] == 11
        and evidence["exit"] != 0
        and evidence["process"] > 0
        and f"pid: {evidence['process']}," in evidence["kernel"]
        and "signal: 11" in evidence["kernel"]
        and "Segmentation fault" in evidence["stderr_stdout"],
        "unverified interruption",
    )
    # run_step was saved before the first call. Count only completed timings printed since then.
    done = evidence["completed_step_timings"]
    printed = [s for s in evidence["stderr_stdout"].splitlines() if s.startswith(("step first {", "step warm "))]
    calls = ["step first"] + [f"step warm {i}" for i in range(1, r["repeat"] + 1)]
    verify(
        [s.partition("{")[0].strip() for s in printed] == calls[: len(done)]
        and done == [ast.literal_eval(s[s.index("{") :]) for s in printed]
        and all(
            set(x) == {"cpu_s", "wall_s"}
            and math.isfinite(x["wall_s"])
            and x["wall_s"] > 0
            and math.isfinite(x["cpu_s"])
            and x["cpu_s"] >= 0
            for x in done
        ),
        "invalid partial timings",
    )
    lower = {k: r[k] + sum(x[k] for x in done) for k in ("wall_s", "cpu_s")}
    return dict(
        r, status="failed", failure=evidence["failure"], failed_at=r["status"], incident_sha=marker, **lower
    ), digest


def review(root, scratch=None):
    """Read the full directory. A partial run cannot silently disappear from the denominator."""
    plan = sha(data.PLAN.read_bytes())
    packets = {y: packet(root / "packets" / f"y{y}", y, plan) for y in PACKETS}
    sources = scripts(bench.SOURCES)
    extended = scripts(bench.SOURCES + stream.EXTRA)
    records, rows, controls = {}, [], {}
    for folder in sorted((root / "timings").iterdir()):
        if folder.is_dir():
            item = read(folder / "run.json")
            if (folder / "interrupted.json").exists():
                item = interrupted(folder, item)
            elif item[0]["status"] == "failed":
                verify(not (folder / "complete.json").exists(), "sealed failure")
            else:
                item = sealed(folder)
            records[folder.name] = item
    for name, (r, digest) in records.items():
        y, b = r["years"], r["batch"]
        streaming = r["mode"] == "stream"
        verify(
            r["source"] == (extended if streaming else sources)
            and r["plan"] == plan
            and r["physics"] == PHYSICS
            and r["purpose"] == data.PURPOSE,
            "protocol or source " + name,
        )
        if streaming:
            verify(r["extension"] == sha(stream.NOTE.read_bytes()), "stream note")
        row = dict(
            run=name,
            status=r["status"],
            git=r["git"],
            run_sha=digest,
            incident_sha=r.get("incident_sha", ""),
            lower_bound="incident_sha" in r,
            platform=r["platform"],
            system=r.get("host", "").split("-")[0],
            mode=r["mode"],
            years=y,
            batch=b,
            block=r["block"],
            repeat=r["repeat"],
            oracle=r["oracle"],
            cpu_total_s=r["cpu_s"],
            wall_total_s=r["wall_s"],
            failed_at=r.get("failed_at", ""),
            failure=r.get("failure", "").strip().split("\n")[-1],
        )
        if r["status"] == "failed":
            verify(row["failure"] and row["failed_at"] and not r["oracle"], "undocumented failure")
            rows.append(row)
            continue
        verify(
            r["status"] == "passed"
            and r["x64"] is True
            and r["backend"] == r["platform"]
            and r["jax"] == r["jaxlib"] == "0.10.1"
            and r["optax"] == "0.2.8"
            and r["numpy"] == "2.4.6"
            and r["cpus"]
            and not row["failure"],
            "platform " + name,
        )
        inputs = dict(**packets[max(6, y)], sites=list(data.roster(y, b)))
        verify(r["inputs"] == inputs, "wrong packet " + name)
        key = f"y{y}-b{b}"
        if key not in controls:
            binding = dict(years=y, batch=b, inputs=inputs, physical=PHYSICS, plan=plan, rate=core.RATE)
            controls[key] = reference(key, records, sources, scratch or root / "controls", binding, scratch is not None)
        ref, digest_meta, _ = controls[key]
        verify(r["oracle"] is (ref == name), "ambiguous oracle " + name)
        comparison(r, ref, digest_meta)
        rows.append(dict(**row, **metrics(r)))
    expected = {f"y{y}-b{b}" for y in (1, 6, 24, 48) for b in (1, 2, 4, 8) if y <= 6 or b <= 2}
    verify(set(controls) == expected, "missing control")
    return rows, {key: item[2] for key, item in controls.items()}


def table(rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if "run_sha" in fields:
        fields.remove("run_sha")
        fields.append("run_sha")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue().encode("utf-8")


def save_once(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path.read_bytes() == blob, "changed output " + path.name)
    else:
        with path.open("xb") as f:
            f.write(blob)


def summary(rows):
    result = {}
    for key in sorted({(r["system"], r["platform"]) for r in rows}):
        group = [r for r in rows if (r["system"], r["platform"]) == key]
        ok = [r for r in group if r["status"] == "passed"]
        tested = [r for r in ok if not r["oracle"]]
        result["-".join(key)] = dict(
            attempted=len(group),
            incomplete_costs=[r["run"] for r in group if r.get("lower_bound")],
            passed=len(ok),
            comparisons=len(tested),
            failures=[r["run"] for r in group if r["status"] == "failed"],
            rejected=sum(r["negative_checks"] for r in ok),
            total_process_cpu_s=sum(r["cpu_total_s"] for r in group),
            total_process_wall_s=sum(r["wall_total_s"] for r in group),
            max_diff=max((r["max_diff"] for r in tested), default=None),
            max_gradient_diff=max((r["max_gradient_diff"] for r in tested), default=None),
            max_live=max((r["max_live"] for r in ok), default=None),
        )
    return result


def main(args):
    rows, controls = review(args.root, args.vectors)
    raw = table(rows)
    if args.vectors:
        for key, blob in controls.items():
            save_once(args.root / "controls" / key / "control.json", blob)
        verify(rows == review(args.root)[0], "archived review")
        save_once(args.root / "timing_summary" / "runs.tsv", raw)
    else:
        verify((args.root / "timing_summary" / "runs.tsv").read_bytes() == raw, "summary has changed")
    if args.ledger:
        verify(args.ledger.read_bytes() == raw, "published receipt mismatch")
    print(json.dumps(dict(runs_sha=sha(raw), controls=len(controls), results=summary(rows)), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, help="Verify temporary vectors and retain only the JSON receipts")
    parser.add_argument("--ledger", type=Path, help="Compare with a previously published table")
    main(parser.parse_args())
