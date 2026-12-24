"""Verify the two cold-start updates copied back from Explore1000 and reconcile timing."""

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from . import growth_farm as farm
from . import growth_port_compare as numerical
from . import growth_port_format as fmt
from .delivery_capture import verify

REGISTER = "8136b2efe7f4e730b00f79f3664bbba19138b497ab5d01c6eeee4bc94cf1e73a"
PROBES = ("resume", "solo", "pair", "four", "cuda", "final-gpu")
SECONDS = re.compile(r"^real\s+(\d+)m([0-9.]+)s$", re.MULTILINE)


def transfer_digest(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != ".writer.lock")
    lines = "".join(f"{fmt.digest(p)}  {p.relative_to(folder.parent).as_posix()}\n" for p in files)
    return hashlib.sha256(lines.encode()).hexdigest()


def duration(log):
    txt = log.read_text(encoding="utf8")
    (minutes, seconds), = SECONDS.findall(txt)
    lines = txt.strip().splitlines()
    first, last = (datetime.fromisoformat(lines[i]) for i in (0, -1))
    elapsed = 60 * int(minutes) + float(seconds)
    verify(abs((last - first).total_seconds() - elapsed) < 0.1, "remote monotonic and date timings disagree")
    return first, last, elapsed


def measured(c, archive, name, i, job, local):
    folder = c / name / job["task"]
    raw, log = numerical.evidence(folder)
    verify(
        raw["commit"] == archive["commit"] and raw["job"] == archive["job_sha256"]
        and raw["origin"] == 702 and raw["completed"] == raw["target"] == len(log) == 2
        and raw["status"] == "complete" and raw["slurm_job"] is None and raw["runtime"]["x64"]
        and all(x["days"] == 12775 and x["summary"][7] < 1e-8 for x in log),
        "worker identity or coverage",
    )
    gpu = name in ("cuda", "final-gpu")
    verify(
        raw["runtime"]["backend"] == ("gpu" if gpu else "cpu")
        and len(raw["affinity"]) == raw["threads"] == (4 if name == "four" else 1),
        "unexpected hardware",
    )
    if name == "final-gpu":
        verify(raw["runtime"]["enable_x64_import"] == "jax.experimental.enable_x64", "runtime adapter")
    parity = numerical.compare(local, folder, 1e-8, 1e-10)
    receipt = c / f"{name}-{job['task']}-parity.json"
    verify(
        archive["probe_results_local_sha256"][receipt.name] == fmt.digest(receipt)
        and fmt.read_json(receipt) == parity,
        "different replay",
    )
    attempts = ("01", "02") if name == "resume" else (("03",) if name == "cuda" else ("01",))
    clocks = [duration(c / "logs" / f"{name}-{i}-{k}.log") for k in attempts]
    reports = [raw]
    if name == "resume":
        previous = fmt.read_json(c / name / "first.json")
        verify(
            previous["status"] == "paused" and previous["binding"] == raw["binding"]
            and previous["checkpoint"] == raw["resumed"] == 1,
            "resume evidence",
        )
        reports.insert(0, previous)
    builds = [r["builds"]["12775"] for r in reports]
    hot = log[-1]["wall_s"] if len(clocks) == 1 else None
    return dict(
        plan=name, task=job["task"], device=raw["devices"][0], threads=raw["threads"],
        remote_s=sum(z[2] for z in clocks), solver_s=sum(z["wall_s"] for z in reports),
        lower_compile_s=sum(z["lower"]["wall_s"] + z["compile"]["wall_s"] for z in builds),
        first_s=log[0]["wall_s"], warm_update_s=hot, second_load_s=log[1]["read"]["wall_s"],
        second_forward_backward_s=log[1]["compute"]["wall_s"], peak_mib=max(z["peak_mib"] for z in reports),
        gpu_hours_estimate=hot * (23526 / 35) / 3600 if hot and gpu else None,
        wall_hours_estimate=hot * (23526 / 35) / 3600 if hot else None,
        charge_cny_estimate=hot * (23526 / 35) / 3600 * (0.05 * raw["threads"] + 2.20 * gpu) if hot else None,
        **{"max_abs_" + k: v for k, v in parity["max_absolute_difference"].items()},
    ), clocks


def inputs(root, registration):
    base = root / "port"
    job = base / "smoke-m96.json"
    plan = fmt.read_json(job)
    verify(
        fmt.digest(job) == registration["job_sha256"] and plan["bundle"] == registration["training_sha256"]
        and plan["model"] == registration["model_sha256"] and len(plan["steps"]) == 2,
        "transferred sample",
    )
    teacher = base / "smoke-teacher"
    data = fmt.Teacher(teacher, plan["bundle"])
    forcing, targets = [], []
    for spec in data.sites.values():
        forcing.append(data.checked_path(spec["forcing_file"], spec["forcing"]).stat().st_size)
        targets.append(data.checked_path(spec["target_file"], spec["targets"]).stat().st_size)
    verify(len(forcing) == len(targets) == 2, "sizing assumption")
    model = base / "smoke-m96"
    meta, _ = fmt.manifest(model, "model", plan["model"])
    for item in ("network", "adam"):
        verify(fmt.digest(model / (item + ".npz")) == meta["checkpoint"][item], "model origin")
    files = [job, *teacher.iterdir(), *model.iterdir()]
    upload = fmt.read_json(root / "cluster" / "transfer-inputs-01.json")
    verify(
        len(files) == upload["files"] == registration["training_files"]
        and sum(p.stat().st_size for p in files) == upload["bytes"] == registration["training_bytes"]
        and not upload["exit"], "input transfer size",
    )
    with Path(__file__).with_name("TEACHER_BULK_SITES.tsv").open(encoding="utf8") as f:
        sites = [s for s in csv.DictReader(f, delimiter="\t") if s["reason"] == "OK"]
    verify(len(sites) == 78 and sum(int(s["base"]) + int(s["extra"]) for s in sites) == 470, "P3 configuration count")
    sy = sum(int(s["last"]) - 1960 for s in sites)
    ay = sum((int(s["last"]) - 1960) * (int(s["base"]) + int(s["extra"])) for s in sites)
    estimates = [(a * sy + b * ay) / 35 for a, b in zip(forcing, targets, strict=True)]
    avg = sum(estimates) / 2
    return dict(
        nominal_years=sy, configuration_years=ay, mean_bytes_estimate=avg, alternate_bytes_estimates=estimates,
        full_teacher_files_estimate=2 * len(sites) + 2, measured_transfer=upload,
        transfer_hours_at_probe_rate=avg / upload["bytes"] * upload["wall_s"] / 3600,
        transfer_hours_at_historical_rate=avg / 7221560832 * 406.24 / 3600,
    )


def report(root, output):
    c = root / "cluster"
    local = root / "port" / "local-resume"
    registration = c / "registry.complete.json"
    verify(fmt.digest(registration) == REGISTER, "deployment evidence changed")
    registry = fmt.read_json(registration)
    verify(
        numerical.compare(local, root / "port" / "local-native", 0, 0)
        == fmt.read_json(root / "port" / "local-parity.json"), "local restart differs from uninterrupted native updates",
    )
    entries = [registry[k] for k in ("hybrid_growth_a9103e80", "hybrid_growth_3537f9ec")]
    for e in entries:
        verify(e["paid_jobs"] == 0, "paid job recorded")
        for filename, seal in e["log_sha256"].items():
            verify(fmt.digest(c / "logs" / filename) == seal, "run log")
    rows, receipts, elapsed = [], {}, {}
    for name in PROBES:
        e = entries[int(name == "final-gpu")]
        path = c / (name + ".json")
        pin = e["plans"][name]
        verify(fmt.digest(path) == pin and transfer_digest(c / name) == e["verified_outputs"][name], "transfer integrity")
        check = farm.summary(fmt.read_json(path), pin, c)
        record = fmt.read_json(c / (name + "-result.json"))
        verify(
            check["complete"] == len(check["tasks"]) and all(check[k] == record[k] for k in check)
            and record["transfer_sha256"] == e["verified_outputs"][name],
            "incomplete return",
        )
        receipts[name] = dict(
            checkout=e["commit"], plan=pin, output=record["transfer_sha256"], return_s=record["return_s"],
        )
        windows = []
        for i, job in enumerate(check["tasks"]):
            row, clocks = measured(c, e, name, i, job, local)
            rows.append(row)
            windows.extend(clocks)
        elapsed[name] = (max(z[1] for z in windows) - min(z[0] for z in windows)).total_seconds()
    with (c / "logs" / "cuda-0-03.gpu.tsv").open(encoding="utf8") as f:
        gpu = list(csv.reader(f))
    capacity = inputs(root, entries[0])
    output.mkdir(parents=True, exist_ok=False)
    target = output / "GROWTH_CLUSTER.tsv"
    with target.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n", delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        registry=REGISTER, table=fmt.digest(target), local_resume="port/local-resume", probes=receipts,
        two_step_concurrent_s=elapsed["pair"], serial_s=elapsed["solo"],
        two_job_throughput_ratio=2 * elapsed["solo"] / elapsed["pair"], capacity=capacity,
        cuda_device_peak_sample_mib=max(int(z[2]) for z in gpu), cuda_samples=len(gpu),
        script_sha256=fmt.digest(__file__), paid_jobs=0,
    )
    fmt.write_json(output / "GROWTH_CLUSTER_MANIFEST.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "probes"}, indent=2))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", required=True, type=Path, help="D4 result root containing port and cluster")
    arg.add_argument("--output", required=True, type=Path)
    args = arg.parse_args()
    report(args.root, args.output)
