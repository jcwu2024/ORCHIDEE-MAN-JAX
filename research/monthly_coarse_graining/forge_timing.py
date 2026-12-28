"""Re-read paired M96 update evidence, including the tail and all rejected attempts."""

import json
from pathlib import Path

import numpy as np

from . import forge_bench as bench
from . import forge_pool as spec
from . import forge_precision_bench as precision
from . import teacher50_store as store
from .delivery_capture import verify


def timing(r, interval):
    if interval:
        samples = [x["wall_s"] for x in r["warm"]]
        repeats = r["stability"]
        pack = np.median([x["pack_s"] for x in r["warm"]])
        transfer = np.median([x["transfer_s"] for x in r["warm"]])
        first, build = r["first"]["wall_s"], None
    else:
        samples, repeats = r["warm_s"], r["repeat_delta"]
        pack, transfer = r["pack_s"], r["transfer_s"]
        first = r["first_s"]
        build = sum(r[b][t] for b in ("grad_build", "adam_build") for t in ("lower_s", "compile_s"))
    verify(len(samples) == len(repeats) >= 3 and all(x["pass_1e8"] for x in repeats), "unstable update")
    hot = float(np.median(samples))
    verify(hot == r["median_s"] and min(samples) > 0, "incorrect median")
    return dict(
        cpus=",".join(map(str, r["runtime"]["cpus"])),
        read_s=r["read_s"],
        pack_s=float(pack),
        transfer_s=float(transfer),
        build_s=build,
        first_s=first,
        hot_s=hot,
        min_s=min(samples),
        max_s=max(samples),
        host_peak_mib=r["hot"]["peak_mib"],
    )


def paired(home, trial, token, folder, *, interval):
    """A speed ratio is meaningful only for identical tensors, kernels, steps and rates."""
    run = trial["runtime"]
    verify(run["backend"] == "gpu" and run["x64"], "accelerator identity")
    command = run["command"]
    control = command[command.index("--control") + 1]
    verify(Path(control).name == control and control.startswith("cpu-"), "invalid CPU id")
    other = home / control / folder.name
    ref, ref_pin = store.sealed(other, trial["parity"]["control"])
    b = trial["binding"]
    verify(ref["runtime"]["backend"] == "cpu" and ref["runtime"]["x64"] and b == ref["binding"], "unpaired inputs")
    stage, n = b["stage"], b["batch"]
    _, segment, count, _, rate = spec.STAGES[stage]
    days = segment * (count if interval else 1)
    verify(
        b["arm"] == "m96"
        and b["sites"] == sum(spec.groups(stage)[1], [])[:n]
        and b["rate"] == rate
        and b.get("days", b.get("n_days")) == days
        and b.get("count", 1) == (count if interval else 1),
        "wrong benchmark window",
    )
    diff = bench.compare(
        *[store.pkg.read_npz(p / "vectors.npz", z["vectors"]) for p, z in ((other, ref), (folder, trial))]
    )
    verify(diff["pass_1e8"] and diff["max_abs"] == trial["parity"]["max_abs"], "unverified update")
    times = {}
    for kind, record in (("cpu", ref), ("gpu", trial)):
        x = timing(record, interval)
        times.update({kind + "_" + k: v for k, v in x.items()})
        np.testing.assert_allclose(n * days / x["hot_s"], record["site_days_per_s"], rtol=1e-12)
        times[kind + "_station_days_s"] = record["site_days_per_s"]
    device = trial["hot"]["device"]
    return dict(
        task="interval" if interval else "segment",
        stage=stage,
        batch=n,
        days=days,
        reverse=segment,
        accumulation=days // segment,
        cpu=control,
        gpu=folder.parent.name,
        **times,
        speedup=times["cpu_hot_s"] / times["gpu_hot_s"],
        gpu_active_peak_mib=device["peak_bytes_in_use"] / 2**20,
        gpu_pool_peak_mib=device["peak_pool_bytes"] / 2**20,
        gpu_limit_mib=device["bytes_limit"] / 2**20,
        max_delta=max(diff["max_abs"].values()),
        **{k + "_delta": diff["max_abs"].get(k) for k in ("grad", "loss", "weights", "adam", "carry")},
        cpu_pin=ref_pin,
        gpu_pin=token,
    )


def estimate(rows, stage, nsites, batch):
    """Use matching shapes and an unpadded last batch. Excludes reads, compilation and checkpoints."""
    times = {r["batch"]: r for r in rows if r["stage"] == stage and r["task"] == "interval"}
    years, segment, count, _, _ = spec.STAGES[stage]
    intervals, remainder = divmod(years * 365, segment * count)
    verify(not remainder and nsites > 0 and batch > 0, "invalid interval geometry")
    full, tail = divmod(nsites, batch)
    verify((not full or batch in times) and (not tail or tail in times), "untimed shape")
    return {
        k: intervals * ((full * times[batch][k] if full else 0) + (times[tail][k] if tail else 0))
        for k in ("cpu_hot_s", "gpu_hot_s")
    }


def speed(base, dataset):
    pairs, failures = [], {}
    for key in ("bench", "interval"):
        home = base / key
        for folder in sorted(home.glob("gpu-*/b*")):
            if (folder / "failure.json").exists():
                failure = json.loads((folder / "failure.json").read_bytes())
                failures[folder.relative_to(base).as_posix()] = failure["reason"]
                continue
            r, token = store.sealed(folder)
            verify(r["runtime"]["dataset"] == dataset, "teacher")
            row = paired(home, r, token, folder, interval=key == "interval")
            if key == "bench" and row["stage"] == "P" and row["batch"] in (8, 32):
                # Same Linux environment and mounted input as CUDA, with just one virtual CPU.
                wsl = home / "wsl-p02" / folder.name
                host, host_pin = store.sealed(wsl)
                verify(
                    host["runtime"]["backend"] == "cpu"
                    and host["runtime"]["system"] == r["runtime"]["system"]
                    and host["binding"] == r["binding"]
                    and host["parity"]["control"] == row["cpu_pin"],
                    "unmatched WSL host",
                )
                left = store.pkg.read_npz(wsl / "vectors.npz", host["vectors"])
                right = store.pkg.read_npz(folder / "vectors.npz", r["vectors"])
                delta = bench.compare(left, right)
                verify(host["parity"]["pass_1e8"] and delta["pass_1e8"], "WSL CPU and GPU mismatch")
                extra = timing(host, False)
                row.update(
                    wsl_cpu_hot_s=extra["hot_s"],
                    wsl_cpu_read_s=extra["read_s"],
                    wsl_speedup=extra["hot_s"] / row["gpu_hot_s"],
                    wsl_cpu_pin=host_pin,
                    wsl_max_delta=max(delta["max_abs"].values()),
                )
            pairs.append(row)
    verify(len({(v["task"], v["stage"], v["batch"]) for v in pairs}) == len(pairs), "ambiguous timings")
    pairs.sort(key=lambda v: (v["task"] == "interval", v["stage"] == "J", v["batch"]))
    intervals = {s: estimate(pairs, s, len(spec.pool()), spec.STAGES[s][3]) for s in ("P", "J")}
    return pairs, dict(estimated_hot_epoch_s=intervals, rejected=failures)


def mixed(base, dataset):
    rows = []
    for folder in sorted((base / "precision").glob("*/complete.json")):
        d = folder.parent
        r, pin = store.sealed(d)
        device, n = r["runtime"]["backend"], r["batch"]
        verify(r["runtime"]["dataset"] == dataset and n in (8, 32), "different prefix")
        parent = base / "bench" / (device + "-p02") / f"b{n:02}"
        old, _ = store.sealed(parent, r["control"])
        verify(old["binding"] == r["binding"], "precision baseline")
        ref = store.pkg.read_npz(parent / "vectors.npz", old["vectors"])
        values, times = {}, {}
        for label in ("double", "network32"):
            x = r["numeric"][label]
            verify(len(x["hot_s"]) >= 3 and all(y["pass_1e8"] for y in x["repeats"]), "non-repeatable run")
            values[label] = store.pkg.read_npz(d / (label + ".npz"), x["vectors"])
            times[label] = float(np.median(x["hot_s"]))
        control = bench.compare(ref, values["double"])
        verify(control["pass_1e8"], "unmatched double control")
        delta = precision.differences(values["double"], values["network32"])
        rows.append(
            dict(
                backend=device,
                batch=n,
                double_s=times["double"],
                network32_s=times["network32"],
                speedup=times["double"] / times["network32"],
                max_double_error=max(control["max_abs"].values()),
                grad_rel_l2=delta["grad"]["rel_l2"],
                grad_max_abs=delta["grad"]["max_abs"],
                update_rel_l2=delta["weights"]["diff_sq"] ** 0.5 / float(values["double"]["norms_1"]),
                weight_max_abs=delta["weights"]["max_abs"],
                pin=pin,
            )
        )
    verify(
        len(rows) == 4
        and {(x["backend"], x["batch"]) for x in rows} == {(b, n) for b in ("cpu", "gpu") for n in (8, 32)},
        "precision denominator",
    )
    return rows
