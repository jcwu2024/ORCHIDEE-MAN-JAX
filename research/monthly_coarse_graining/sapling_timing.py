"""Read the D14 test-node records. Repeats replay one update, never a training epoch."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median

from . import sapling_compare as compare
from .delivery_capture import verify
from .replicate_tables import save
from .succession_receive import write_once

# Only benchmark PIDs, and only for the duration of the published kernel measurements.
PROCESSES = {"gpu-pair-01": "41204", "gpu-s17-01": "37205"}


def monitor(logs, name, raw):
    start, end = raw[1]["wall_start"], raw[-1]["wall_end"]
    samples, peaks = [], []
    shared = False
    for path in sorted(logs.glob(name + "*pmon.log")):
        for line in path.read_text().splitlines():
            r = line.split()
            if len(r) < 11 or r[0] != "20261229" or not r[3].isdigit():
                continue
            local = datetime.strptime(r[0] + " " + r[1], "%Y%m%d %H:%M:%S")
            stamp = local.replace(tzinfo=timezone(timedelta(hours=8))).timestamp()
            if r[3] != PROCESSES[name]:
                shared |= start <= stamp <= end
                continue
            if start <= stamp <= end and r[5].isdigit():
                samples.append(int(r[5]))
            if r[9].isdigit():
                peaks.append(int(r[9]))
    verify(samples and peaks, "missing process monitoring")
    return dict(
        shared_hot=int(shared),
        pmon_n=len(samples),
        hot_sm_mean=mean(samples),
        hot_sm_median=median(samples),
        pmon_mib=max(peaks),
    )


def profile(base, logs):
    timings = []
    entries = {}
    for folder in sorted(base.iterdir()):
        if not (folder / "complete.json").is_file():
            continue
        r, h = compare.read(folder)
        c = r["config"]
        if c["task"] != "measure":
            continue
        k = folder.name
        b = r["raw"]
        n = len(c["seeds"])
        verify(
            all(x["success"] == [True] * n for x in b) and all(x["pass_1e8"] for x in r["repeats"]),
            "failed measurements",
        )
        if n > 1:
            verify(all(r["isolation"][t] for t in ("masked", "nonfinite", "others_unchanged")), "not isolated")
        hot = [x["kernel_s"] for x in b[1:]]
        verify(len(hot) == c["repeat"] and median(hot) == r["median_hot_s"], "bad hot repeats")
        d = r["memory"]["final"]
        stats = monitor(logs, k, b) if k in PROCESSES else {}
        entries[k] = r
        timings.append(
            dict(
                probe=k,
                mode=c["phase"],
                origin=c["origin"],
                seeds=",".join(map(str, c["seeds"])),
                sites=c["sites"],
                years=c["years"],
                mapping=c["mapping"],
                arm=c["arm"],
                params=r["parameters"],
                clock=r["runtime"]["start"],
                host=r["runtime"]["host"],
                jax=r["runtime"]["versions"][0],
                optax=r["runtime"]["versions"][2],
                host_peak_mib=d["peak_mib"],
                device_peak_bytes=d["device"].get("peak_bytes_in_use"),
                **stats,
                setup_s=r["setup_s"],
                weights_s=r["weights_s"],
                read_s=r["batch"]["read_s"],
                pack_s=r["pack_s"],
                transfer_s=r["transfer_s"],
                input_bytes=r["input_bytes"],
                lower_s=sum(v["lower_s"] for v in r["build"].values()),
                compile_s=sum(v["compile_s"] for v in r["build"].values()),
                cold_kernel_s=b[0]["kernel_s"],
                hot_s=median(hot),
                hot_raw_s=",".join(map(str, hot)),
                measured_station_years_s=r["hot_station_years_s"],
                wall_s=r["wall_s"],
                cpu_s=r["cpu_s"],
                report=h,
                git=r["runtime"]["git"],
            )
        )
    return timings, entries


def digest(root, dest):
    base = root / "remote/outputs/research" / compare.plan.TAG
    timings, r = profile(base, root / "logs")
    pairs = [
        ("cpu-orig-01", "cpu-s17-01", 17),
        ("d13-s17-01", "cpu-s17-01", 17),
        ("cpu-s17-01", "gpu-s17-01", 17),
        ("d13-s17-01", "gpu-s17-01", 17),
        ("d13-s17-01", "gpu-pair-01", 17),
    ]
    for s in (17, 71):
        for other in ("cpu-pair-01", "gpu-pair-01"):
            pairs.append((f"cpu-s{s}-01", other, s))
        pairs.append(("cpu-pair-01", "gpu-pair-01", s))
    checks = [compare.compare(base, *pair) for pair in pairs]
    verify(all(x["passed"] for x in checks), "short update discrepancy")
    single = [r[f"cpu-s{s}-01"] for s in (17, 71)]
    verify(
        len({x["runtime"]["host"] for x in single}) == 1
        and all(len(x["runtime"]["core"]) == 1 for x in single)
        and len({x["runtime"]["core"][0] for x in single}) == 2,
        "same-node two cores",
    )
    elapsed = []
    for a, b in zip(*(x["raw"][1:] for x in single), strict=True):
        begin, end = sorted([a["wall_start"], b["wall_start"]]), sorted([a["wall_end"], b["wall_end"]])
        verify(begin[1] < end[0], "CPU references not concurrent")
        elapsed.append(end[1] - begin[0])
    card = r["gpu-pair-01"]["median_hot_s"]
    combined = median(elapsed)
    cpu_seconds = sum(x["median_hot_s"] for x in single)
    comparison = dict(
        cpu_two_wall_s=elapsed,
        cpu_two_median_s=combined,
        gpu_both_kernel_s=card,
        gpu_both_wall_s=median(x["wall_end"] - x["wall_start"] for x in r["gpu-pair-01"]["raw"][1:]),
        cpu_two_kernel_s=max(x["median_hot_s"] for x in single),
        speed_vs_serial=cpu_seconds / card,
        speed_vs_concurrent=max(x["median_hot_s"] for x in single) / card,
        gpu_hot_cny_if_one_paid_cpu=card * (2.20 + 0.05) / 3600,
        cpu_two_hot_cny=cpu_seconds * 0.05 / 3600,
        paid_probe_jobs=0,
    )
    dest.mkdir(parents=True)
    time_pin = save(dest / "probes.tsv", timings)
    write_once(dest / "verification.json", dict(probes=time_pin, comparisons=checks, comparison=comparison))
    print(len(timings), len(checks), time_pin, comparison)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    digest(args.campaign, args.output)
