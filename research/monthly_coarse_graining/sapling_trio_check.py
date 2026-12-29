"""Audit three concurrent, independent 50-year updates against the sealed G2 first batch."""

import argparse
import hashlib
import io
import json
import re
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import sapling_compare as cmp
from . import sapling_receive as rx
from . import sapling_trio as trio
from .delivery_capture import verify
from .succession_receive import write_once

DRIVER = "cd0ca7715ec3c6eef7879b7a0f62996b51b4c06f"
SOURCE = "f2ada1501c42a7e96e8e5c50fef65ae23f26eb14dfa206f706f3e6ca2d185dfe"
RESERVED = "trio-gpu-all-90"
ALLOCATION = "17794570"
GPU_DRIVER = "7178c99ab3cdbd5ef310dd4d2667e0e0c50f8b7e"
GPU_SOURCE = "396003a77e5650f17b52528a603ce5c273d042b756646098a3670d550501f6d7"
NORM = "f30759139be452ad098aba100e7e5bed4293845a93bb862e22765e113748a48c"


def control(archives, seed):
    group = f"s{seed}-intraday-G2"
    root = rx.RUN + group + "/fit/"
    path = archives if archives.is_file() else archives / group / (group + ".tar")
    with tarfile.open(path, "r:") as pack:

        def get(k, h):
            member = pack.getmember(root + k)
            verify(member.isfile() and Path(k).name == k, "regular file")
            buf = pack.extractfile(member).read()
            verify(hashlib.sha256(buf).hexdigest() == h, "reference batch signature " + k)
            return buf

        row = json.loads(get("batch-001.json", trio.CONTROL[seed]))
        verify(row["job"] == rx.JOB and row["updates"] == 1 and row["step"] == row["initial"] + 1, "formal update")
        data = get(row["file"], row["state"])
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        return row, dict(f)


def diagnostics(report, i):
    """Take one lane only. Include the pre-update trajectory, never substitute post-fit dev scores."""
    verify(
        report["years"] == 50
        and report["stations"] == 4
        and report["rate"] == 1e-4
        and report["prefetch"]
        and report["epoch"] == 2
        and report["phase"] == "F"
        and report["opportunities"] == 1
        and report["step_count"][i] == 1
        and report["end_count"][i] == report["begin_count"][i] + 1,
        "different optimizer protocol",
    )
    (e,) = report["intervals"]
    s, a = report["segments"], report["anchors"]
    verify(
        len(s) == 50
        and all(
            v["year"] == j
            and v["clock"] == j * 17520
            and v["offset"] == (j - 1) * 365
            and v["weight"] == float(j % 5 == 0)
            and v["cold"] == (j == 1)
            and v["alive"][i]
            and v["reasons"][i] is None
            for j, v in enumerate(s, 1)
        )
        and [v["year"] for v in a] == list(range(5, 51, 5))
        and e["segments"] == 50
        and e["updated"][i]
        and e["count"][i] == report["end_count"][i]
        and not e["numerical_reject"][i]
        and e["grad_norm"][i][0] > 0
        and e["step_norm"][i][0] > 0,
        "clock or update failure",
    )
    rows = {k: np.asarray([v[k][i] for v in s]) for k in ("stock", "loss", "balance")}
    rows["reference"] = np.asarray([v["reference"] for v in s])
    rows["growth"] = np.asarray([v["predicted_change"][i] for v in a])
    rows["growthLoss"] = np.asarray([v["loss"][i] for v in a])
    rows["norms"] = np.asarray([e["grad_norm"][i][0], e["step_norm"][i][0]])
    verify(
        rows["stock"].shape == (50, 8) and rows["loss"].shape == (50, 4) and rows["growth"].shape == (10, 8),
        "diagnostic shapes",
    )
    return rows


def formal_vectors(v, leaves):
    """Production serializes the flattened weights and Adam together in that order."""
    names = [f"{k}_{i}" for k in ("weights", "adam") for i in range(sum(s.startswith(k + "_") for s in v))]
    verify(set(leaves) == {f"leaf{i}" for i in range(len(names))}, "checkpoint layout")
    return {k: leaves[f"leaf{i}"] for i, k in enumerate(names)}, {k: v[k] for k in names}


def comparison(seed, left, right, a, b):
    stats = cmp.diff(a, b)
    peak = max(item["max_abs"] for item in stats.values())
    discrete = all(item["integers"] for item in stats.values())
    return dict(
        seed=seed,
        left=left,
        right=right,
        by_group=stats,
        discrete=discrete,
        max_abs=peak,
        passed=discrete and peak <= 1e-8,
    )


def measured(row):
    b, raw = row["batch_report"], row["raw"]
    verify(
        [x["key"] for x in raw] == ["autonomous-cold-4"] + ["autonomous-warm-4"] * 49 + ["adam-0.0001-4"]
        and all(x["kernel_s"] > 0 and x["stop"] > x["start"] for x in raw),
        "synchronized timings",
    )
    lower, compile_s = (sum(v[k] for v in row["build"].values()) for k in ("lower_s", "compile_s"))
    kernel = sum(v["kernel_s"] for v in raw)
    read = row["batch"]["read_s"]
    # One shared wall clock. Prefetch can overlap each kernel; never add transfer time twice.
    hot = b["wall_s"] - lower - compile_s
    verify(hot >= kernel and read > 0, "timing order")
    return dict(
        start=row["runtime"]["start"],
        host=row["runtime"]["host"],
        core=row["runtime"]["core"][0],
        setup_s=row["setup_s"],
        parents_s=row["parent_s"],
        read_s=read,
        prepare_s=row["prepare_s"],
        lower_s=lower,
        compile_s=compile_s,
        kernel_s=kernel,
        first_year_s=raw[0]["kernel_s"],
        warm_year_median_s=median(v["kernel_s"] for v in raw[1:50]),
        adam_s=raw[-1]["kernel_s"],
        prefetch={k: sum(v[k] for v in b["segments"]) for k in ("bytes", "pack_s", "transfer_s", "waiting_s")},
        hot_with_read_s=hot + read,
        cold_s=row["update_done_s"],
        with_evidence_s=row["wall_s"],
        peak_host_mib=b["memory"]["peak_mib"],
        device=b["memory"]["device"],
        # 90 full and one 3-site batch approximated as full. Allow a second build for the shape change.
        estimate_fit_h=(row["update_done_s"] + 90 * (read + hot) + lower + compile_s) / 3600,
    )


def occupancy(path, r):
    pid = str(r["runtime"]["pid"])
    # Only the hot annual calls after compiling first- and next-year transitions.
    begin, end = r["raw"][2]["start"], r["raw"][49]["stop"]
    sm, peak = [], []
    others = set()
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 11 or not (v[0].isdigit() and v[3].isdigit()):
            continue
        dt = datetime.strptime(" ".join(v[:2]), "%Y%m%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=8)))
        if v[3] == pid and v[9].isdigit():
            peak.append(int(v[9]))
        if begin <= dt.timestamp() <= end:
            if v[3] != pid:
                others.add(v[3])
            elif v[5].isdigit():
                sm.append(int(v[5]))
    return dict(
        samples=len(sm),
        hot_sm_mean=mean(sm) if sm else None,
        hot_sm_median=median(sm) if sm else None,
        peak_mib=max(peak, default=None),
        other_pids=len(others),
        log_sha256=cmp.pool.digest(path),
    )


def concurrent(times):
    verify(
        len(times) == 3 and len({x["host"] for x in times}) == 1 and len({x["core"] for x in times}) == 3, "3 CPU cores"
    )
    start = min(x["start"] for x in times)
    verify(max(x["start"] for x in times) < min(x["start"] + x["cold_s"] for x in times), "not concurrent")
    return dict(
        cold_s=max(x["start"] + x["cold_s"] for x in times) - start,
        **{k: max(x[k] for x in times) for k in ("kernel_s", "hot_with_read_s", "estimate_fit_h")},
    )


def audit(home, archives, gpu=None):
    check = home / "review/preflight/ready.json"
    verify(cmp.pool.digest(check) == rx.PROOF == trio.READY, "parents")
    ready = json.loads(check.read_bytes())
    base = home / "remote/outputs/research" / (rx.plan.TAG + "-trio")
    times, checks, pins, cpus, formal = {}, {}, {}, {}, {}
    for seed in trio.CONTROL:
        formal[seed] = control(archives, seed)
    keys = {f"trio-cpu-{s}-01": [s] for s in trio.CONTROL}
    if gpu is not None:
        verify(re.fullmatch(r"trio-gpu-all-[0-9]{2}", gpu), "GPU id")
        keys[gpu] = list(trio.CONTROL)
    for key, seeds in keys.items():
        slurm = key == RESERVED
        p = (base.with_name(rx.plan.TAG + "-gn") if slurm else base) / key
        r, pins[key] = cmp.read(p)
        c, rt, b = r["config"], r["runtime"], r["batch_report"]
        device = "gpu" if key == gpu else "cpu"
        verify(
            c
            == dict(
                key=key,
                seeds=seeds,
                arm="intraday",
                origin="F1",
                mapping="vmap" if key == gpu else "single",
                years=50,
                sites=4,
                growth=True,
                epoch=2,
                phase="F",
                prefetch=True,
            )
            and rt["versions"] == ["0.4.38", "0.4.38", "0.2.5"]
            and rt["env"] == device
            and rt["flags"]["JAX_ENABLE_X64"] == "1"
            and rt["driver"] == (GPU_DRIVER if slurm else DRIVER)
            and rt["driver_sha256"] == (GPU_SOURCE if slurm else SOURCE)
            and rt["git"] == trio.BASE == rx.EXECUTION
            and rt["ready"] == trio.READY
            and rt["contract"] == rx.train.CONTRACT
            and r["dataset"] == ready["identity"]["dataset"]
            and r["batch"]["normalization"] == NORM
            and len(rt["core"]) == 1
            and len(b["begin_count"]) == len(seeds),
            "unmatched protocol or batch",
        )
        times[key] = measured(r)
        if slurm:
            alloc = rt["allocation"]
            verify(
                alloc["SLURM_JOB_ID"] == ALLOCATION
                and alloc["SLURM_JOB_PARTITION"] == "gnall"
                and alloc["SLURM_CPUS_PER_TASK"] == "2"
                and rt["core"][0] in alloc["affinity"],
                "wrong GPU allocation",
            )
            times[key]["allocation"] = alloc
        if key == gpu:
            log = home / "logs" / (key + "-pmon.log")
            if log.exists():
                times[key]["utilization"] = occupancy(log, r)
        for i, s in enumerate(seeds):
            form, state = formal[s]
            parent = ready["parents"][f"s{s}-intraday"]
            verify(
                r["batch"]["sites"] == form["sites"]
                and r["batch"]["shards"] == form["inputs"]
                and r["parents"][str(s)] == parent
                and b["begin_count"][i] == parent["count"] == form["initial"]
                and r["control"][str(s)] == trio.CONTROL[s],
                "different station, F1 or optimizer",
            )
            arrays = cmp.vectors(p, r, s)
            verify({k.split("_")[0] for k in arrays} == {"grad", "weights", "adam", "carry"}, "missing model states")
            prod, sub = formal_vectors(arrays, state)
            diag = diagnostics(b, i)
            checks[f"{device}-{s}-formal"] = comparison(
                s, "cnall", key, prod | diagnostics(form["detail"], 0), sub | diag
            )
            if device == "cpu":
                cpus[s] = arrays | diag
            else:
                checks[f"paired-{s}"] = comparison(s, f"trio-cpu-{s}-01", key, cpus[s], arrays | diag)
    cpu = concurrent([times[k] for k in times if k != gpu])
    estimate = dict(cpu_three=cpu, cpu_cny=cpu["estimate_fit_h"] * 3 * 0.05)
    if gpu:
        card = times[gpu]
        estimate.update(
            gpu_cny_two_host_cores=card["estimate_fit_h"] * 2.30,
            vs_three={k: v / card[k] for k, v in cpu.items()},
            vs_serial_kernel=sum(times[k]["kernel_s"] for k in times if k != gpu) / card["kernel_s"],
        )
    return dict(
        reports=pins,
        formal=trio.CONTROL,
        times=times,
        checks=checks,
        comparison=estimate,
        all_passed=all(r["passed"] for r in checks.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("archives", type=Path, help="Signed first-batch tar, or directory of final G2 tar archives")
    parser.add_argument("result", type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    report = audit(args.home, args.archives, args.gpu)
    write_once(args.result, report)
    print(report["comparison"])
    for k, v in report["checks"].items():
        print(k, v["passed"], v["max_abs"], v["by_group"]["stock"]["max_abs"])
    verify(report["all_passed"], "trio discrepancy: retain all raw receipts and report the failing checks")
