"""Reproduce small public cost tables from the original D3 receipts and the two reuse checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import large_cost_report as report
from . import large_inference_check as reuse
from . import teacher_bulk as bulk
from .delivery_capture import sha, verify
from .teacher50_report import table


def timing(measurement):
    report._build(measurement["build"])
    report._timing(measurement["warmup"])
    calls = measurement["calls"]
    verify(len(calls) == 3, "three timed calls")
    for sample in calls:
        report._timing(sample)
    for key in ("wall_s", "cpu_s"):
        report._same(measurement["median_" + key], np.median([s[key] for s in calls]), key)
    return measurement["median_wall_s"]


def comparison(phase, result):
    verify(phase in ("forward", "reverse"), "phase")
    raw, cached = [timing(result[k]) for k in ("raw", "cached")]
    for k in ("raw", "cached"):
        report._timing(result[k]["changed"])
    report._same(result["speedup"], raw / cached, "measured speedup")
    cases = result["comparisons"]
    verify(len(cases) == 2, "two controls")
    peaks = []
    for r in cases:
        if phase == "forward":
            verify(
                r["zero_mask_equal"]
                and r["discrete"] > 0
                and r["continuous"] > 0
                and 0 <= r["max_absolute"] <= reuse.TOL,
                "trajectory comparison",
            )
            peaks.append(r["max_absolute"])
        else:
            a, b = np.array(r["raw"]), np.array(r["cached"])
            verify(a.shape == b.shape == (5,) and np.isfinite([a, b]).all(), "multiplier gradient")
            np.testing.assert_allclose(b, a, rtol=reuse.TOL, atol=reuse.TOL)
            np.testing.assert_array_equal(np.abs(a - b), r["absolute"])
            peaks.append(max(r["absolute"]))
    return dict(
        phase=phase,
        raw_s=raw,
        cached_s=cached,
        speedup=raw / cached,
        saved_fraction=1 - cached / raw,
        nominal_error=peaks[0],
        vc110_error=peaks[1],
    )


def proof(pin, row):
    return dict(report=pin, **{k: row[k] for k in ("git", "cpu", "cpu_s", "wall_s", "peak_mib")})


def summary(root):
    all_cost = report.collect(root)
    verify(all_cost["all_success"], "incomplete benchmark")
    site = all_cost["site"]
    proofs = {}
    gradients = []
    times = []
    for model, group in all_cost["architectures"].items():
        stages = group["stages"]
        for kind, entry in stages.items():
            r = entry["record"]
            proofs[r["stage"]] = proof(entry["receipt"], r)
            if kind == "probe":
                for loss, c in entry["summary"].items():
                    gradients.append(
                        dict(
                            model=model,
                            kind=loss,
                            grad_norm=c["grad_norm"],
                            jvp=c["jvp"],
                            fd_best=c["fd_min_relative_error"],
                            fd_worst=c["fd_max_relative_error"],
                            gradient=c["gradient"],
                        )
                    )
        if model not in reuse.MODELS:
            continue
        stage = "reuse-" + model
        folder = bulk.station(root, site) / (stage + "-01")
        r, pin = bulk.receipt(folder, stage, site, reuse.SOURCES)
        verify(
            r["protocol"] == reuse.PROTOCOL
            and r["changes"] == [list(reuse.NOMINAL), list(reuse.CHANGED)]
            and r["control"] == stages["speed"]["receipt"]
            and r["cpu"] == 14
            and r["architecture"] == model
            and all(
                r[k] == stages["speed"]["record"][k]
                for k in ("norm", "seed", "runtime", "parameters", "inputs", "accept", "index")
            ),
            "reused control",
        )
        proofs[stage] = proof(pin, r)
        for phase in ("forward", "reverse"):
            part = r["timing"][phase]
            verify(json.loads((folder / (phase + ".json")).read_bytes()) == part, "repeated check")
            times.append(
                dict(
                    model=model,
                    **comparison(phase, part),
                    prepare_s=timing(r["prepare"]),
                    code_bytes=r["cache_bytes"],
                    total_bytes=r["resident_bytes"],
                    peak_mib=r["peak_mib"],
                    raw_build_s=sum(part["raw"]["build"][k]["wall_s"] for k in ("lower", "compile")),
                    cached_build_s=sum(part["cached"]["build"][k]["wall_s"] for k in ("lower", "compile")),
                    raw_warmup_s=part["raw"]["warmup"]["wall_s"],
                    cached_warmup_s=part["cached"]["warmup"]["wall_s"],
                    device_put_s=r["put"]["wall_s"],
                    prepare_warmup_s=r["prepare"]["warmup"]["wall_s"],
                    prepare_build_s=sum(r["prepare"]["build"][k]["wall_s"] for k in ("lower", "compile")),
                )
            )
    tables = {
        "LARGE_COST.tsv": report.tsv(all_cost),
        "LARGE_GRADIENT.tsv": table(gradients),
        "LARGE_REUSE.tsv": table(times),
    }
    machine = all_cost["machine"]
    small = dict(
        site=site,
        folder=bulk.OUT.as_posix(),
        precision=machine["precision"],
        runtime=machine["runtime"],
        protocols=[report.large_cost.PROTOCOL, reuse.PROTOCOL],
        runtime_gate=report.large_cost.GATE,
        contract=bulk.contract(),
        normalization=all_cost["normalization"]["sha256"],
        seed=report.large_cost.SEED,
        inputs=all_cost["pins"]["inputs"],
        accept=all_cost["pins"]["accept"],
        checks=proofs,
        cpu_s=sum(s["cpu_s"] for s in proofs.values()),
        tables={k: sha(s.encode("utf8")) for k, s in tables.items()},
    )
    tables["LARGE_COST_MANIFEST.json"] = json.dumps(small, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return tables


def output(directory, tables, *, create):
    for name, value in tables.items():
        path = directory / name
        if create:
            with path.open("xb") as f:
                f.write(value.encode("utf8"))
        verify(path.read_bytes() == value.encode("utf8"), "changed table " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    output(bulk.HERE, summary(args.root), create=args.create)
