"""Isolated D15 V100 checks, with measured continuation and an adaptive width gate."""

import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

CONTROLS = {
    "A": "e0716e98023c196992c4e8e73fc3966912f6971a717bc4bd3ae51a88a83ac62a",
    "P": "d260975715474fc477f11700a8f385d69346e721227180502cb16fabf64d83c7",
}


def guard(host, version, origin, serial):
    env = os.environ
    if not (
        re.fullmatch(r"ibc13b0[23]n\d\d", host)
        and host != "ibc13b02n04"
        and env["SLURM_STEP_ID"].isdigit()
        and env["SLURM_JOB_PARTITION"] == "gnall"
        and env["SLURM_JOB_NUM_NODES"] == env["SLURM_NTASKS"] == "1"
        and env["SLURM_CPUS_PER_TASK"] == "2"
        and re.fullmatch("[0-7]", env["CUDA_VISIBLE_DEVICES"])
        and env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
        and 0 < float(env["XLA_CLIENT_MEM_FRACTION"]) <= 0.8
        and version in ("r03", "r05")
        and serial == "01"
        and origin == "pilot"
    ):
        raise ValueError("only the authorized one-card Slurm step")


def align_rain(rows, dest, cfg, sites):
    """Reconcile only D13's platform-dependent log-rain channel on a private P replay.

    No targets change. Fix the full input digest after the log1p tolerance
    check. If a second field differs the exact-input check will still fail.
    """
    import numpy as np

    from research.monthly_coarse_graining import sapling_step as step
    from research.monthly_coarse_graining import teacher50_store as store
    from research.monthly_coarse_graining.delivery_capture import verify
    from research.monthly_coarse_graining.joint_common import fingerprint

    def inputs(size, offset=0):
        return fingerprint([step.host_window(rows[:size], "P", offset + 73 * i, 96) for i in range(5)])

    size = len(rows)
    # P consumes one year per update. Only the continuation needs year 2.
    logged = np.stack([v[0].weather[:730, :, 7] for v in rows])
    verify(logged.shape == (size, 730, 48) and logged.dtype == np.float64, "precipitation layout")
    if cfg["backend"] == "cpu":
        verify(size == 32 and cfg["mode"] == "base", "CPU P control")
        first = {str(n): inputs(n) for n in (8, 16, 32)}
        ref, _ = read(dest.parent, "r01-cpu-base-P-8-pilot-01", CONTROLS["P"])
        verify(first["8"] == ref["input_pin"] and ref["stations"] == sites[:8], "different original batch")
        return dict(first=first, second=inputs(8, 365), sha256=store.saved(dest / "rain.npz", dict(logged=logged)))

    root = dest.parent / "r05-cpu-base-P-32-pilot-01"
    header, receipt = store.sealed(root, os.environ["D15_RAIN"])
    info = header["rain"]
    verify(header["stations"][:size] == sites and header["config"]["backend"] == "cpu", "different stations")
    verify(digest(root / "rain.npz") == info["sha256"], "precipitation control")
    with np.load(root / "rain.npz", allow_pickle=False) as f:
        canonical = f["logged"][:size]
    original = inputs(size)
    np.testing.assert_allclose(logged, canonical, atol=2e-15, rtol=1e-15, equal_nan=False)
    for i, (sample, *rest) in enumerate(rows):
        weather = sample.weather[:730].copy()
        weather[:, :, 7] = canonical[i]
        rows[i] = (sample._replace(weather=weather), *rest)
    return dict(
        raw=original,
        first=info["first"][str(size)],
        second=info["second"],
        source=receipt,
        max_abs=float(np.max(np.abs(logged - canonical))),
        changed=int(np.sum(logged != canonical)),
    )


def continuation(timer, rows, blocks, result, p, opt, norm, dest):
    """Two real consecutive updates, replayed with overlap of *inputs only*."""
    import jax

    from research.monthly_coarse_graining import forge_bench
    from research.monthly_coarse_graining import teacher50_store as store
    from research.monthly_coarse_graining.delivery_capture import verify
    from research.monthly_coarse_graining.joint_common import fingerprint

    offset = 365 * timer.spec.step_years

    def advance(first, nxt):
        anchor = None
        if not timer.conditional:
            anchor = (jax.device_put(first["loss"][-1][2][:, 2:4]), blocks[-1][-1].obs[:, -1, 2:4])
        return timer.run(
            nxt,
            first["weights"],
            first["adam"],
            norm,
            width=8,
            previous=first["carry"],
            anchor=anchor,
            start=offset,
            defer=True,
        )

    before = perf_counter()
    second, packed = timer.prepare(rows, offset)
    ref, control = advance(result, second)
    serial = perf_counter() - before
    verify(ref["accepted"] and ref["count"] == 2, "continuation rejected")
    array = forge_bench.snapshot(control)
    pin = store.saved(dest / "second.npz", array)
    source = fingerprint(second)
    del control, second
    with ThreadPoolExecutor(max_workers=1) as reader:
        start = perf_counter()
        pending = reader.submit(timer.prepare, rows, offset)
        one, first = timer.run(blocks, p, opt, norm, width=8, defer=True)
        wait = perf_counter()
        loaded, meta = pending.result()
        residual = perf_counter() - wait
        verify(one["accepted"] and one["count"] == 1, "lost initial update")
        two, after = advance(first, loaded)
        elapsed = perf_counter() - start
    diff = forge_bench.compare(array, forge_bench.snapshot(after))
    verify(
        two["accepted"]
        and two["count"] == 2
        and source == fingerprint(loaded)
        and two["clocks"] == ref["clocks"]
        and diff["pass_1e8"],
        "prefetch changed input, clock or update",
    )
    return dict(
        offset=offset,
        input=source,
        vectors=pin,
        serial_second_s=serial,
        serial_pack=packed,
        serial=ref,
        prefetch_first=one,
        prefetch_second=two,
        prefetch_pair_s=elapsed,
        prefetch_pack=meta,
        residual_wait_s=residual,
        control=diff,
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(root, key, pin=None):
    import numpy as np

    folder = root / key
    stamp = json.loads((folder / "complete.json").read_bytes())["report"]
    report = folder / "run.json"
    if (pin and stamp != pin) or digest(report) != stamp or (folder / "failure.json").exists():
        raise ValueError("probe seal")
    row = json.loads(report.read_bytes())
    if row["config"]["key"] != key or digest(folder / "vectors.npz") != row["digest"]:
        raise ValueError("vector identity")
    with np.load(folder / "vectors.npz", allow_pickle=False) as arrays:
        return row, dict(arrays)


def choose(root, phase, dry=False):
    """Use matched 8-site numerical checks before increasing the station dimension."""
    import numpy as np

    ref, left = read(root, f"r01-cpu-base-{phase}-8-pilot-01", CONTROLS[phase])
    if not all(np.isfinite(v).all() for v in left.values()) or len(ref["stations"]) != 8:
        raise ValueError("CPU control")
    if dry:
        return ref["weights"]
    passed = []
    for mode in ("base", "prefix"):
        key = f"r05-gpu-{mode}-{phase}-8-pilot-01"
        if not (root / key / "complete.json").exists():
            continue
        row, right = read(root, key)
        keys = ("base", "proof", "parent", "input_pin", "stations", "pins", "weights", "initial", "lr", "norm")
        if (
            any(ref[k] != row[k] for k in keys)
            or left.keys() != right.keys()
            or row["config"]["job"] != os.environ["SLURM_JOB_ID"]
            or row["runtime"]["versions"] != ref["runtime"]["versions"]
        ):
            raise ValueError("unpaired sample")
        ok = all(
            a.dtype == right[k].dtype
            and a.shape == right[k].shape
            and (np.array_equal(a, right[k]) if a.dtype.kind in "biu" else np.all(np.abs(a - right[k]) <= 1e-8))
            for k, a in left.items()
        )
        if ok and all(x["accepted"] and x["count"] == 1 for x in row["replays"]):
            passed.append((median(x["elapsed_s"] for x in row["replays"][1:]), mode))
    return min(passed)[1] if passed else "none"


if __name__ == "__main__":
    flag, root, phase = sys.argv[1:]
    if flag not in ("check", "choose"):
        raise ValueError("bad dispatch")
    print(choose(Path(root), phase, flag == "check"))
