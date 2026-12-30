"""Free, read-only sample handoff. Assemble real inputs using the production reader, without re-training."""

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import forge_pool
from ..delivery_capture import verify
from . import access, epoch, intake, packets, receipt, restart, windows

SAMPLE_INDEX = "da6f5716dde51910a2ff0122772496286459566ff83c496dce9a7400d611c18e"
EQUIVALENCE = "3b63f50e15d81cb93ef4bd09c42a322a0b9700f3e3c9936bfc482ac679896249"


def accept(home, out):
    verify(
        platform.node().split(".")[0] in {f"ibtest0{i}" for i in range(1, 5)}
        and len(os.sched_getaffinity(0)) == 1
        and not os.environ.get("SLURM_JOB_ID"),
        "free CPU only",
    )
    import jax

    from .. import forge_steps
    from . import model

    verify(jax.config.jax_enable_x64 and jax.default_backend() == "cpu", "device")
    start = perf_counter()
    parity = access.signed((home / "sample-v1.json").read_bytes(), EQUIVALENCE)
    db, source = intake.open_store(
        home, home / "sample/index.json", SAMPLE_INDEX, home / "sample-use.json", receipt.USE, probe=True
    )
    verify(source == parity["binding"], "different signed data")
    reader = packets.TrainingReader(db, windows.SAMPLE)
    entries = []
    cases = []
    for key, old in zip(windows.SAMPLE, parity["windows"], strict=True):
        t = perf_counter()
        ex, meta = reader.sample(*key)
        verify(meta["header"]["receipt"] == old["pin"] and all(old["same_arrays_as_probe"].values()), "not same input")
        verify(len(ex.target) == 14 and ex.target.obs.shape == (1825, 6), "teacher slots")
        initial = model.begin(ex.initial)
        verify(len(jax.tree.leaves(initial)) == 21, "explicit state")
        cases.append(ex._replace(initial=initial))
        entries.append(
            dict(
                site=key[0],
                first=key[1],
                restart=int(initial.clock),
                last=int(ex.days.end_clock[-1]),
                signed_water_mm=meta["signed_water_residual_mm"],
                receipt=old["pin"],
                seconds=perf_counter() - t,
            )
        )
    batch = forge_steps.stack(*cases)
    arrays = {str(i): np.asarray(x) for i, x in enumerate(jax.tree.leaves(batch))}
    verify(all(x.shape[0] == 2 for x in arrays.values()), "batch axis")
    elapsed = perf_counter() - start
    digest = restart.fingerprint(arrays)
    verify(batch.target.obs.shape == (2, 1825, 6), "batched labels")
    verify(not out.exists(), "unique evidence")
    out.mkdir()
    result = dict(
        revision=os.environ["ORCHIDEE_BENCH_GIT"],
        source=source,
        samples=entries,
        provider="sample",
        readable=2,
        physical_input_pass=2,
        formal_windows=0,
        updates=0,
        assembled=digest,
        seconds=elapsed,
        bytes=sum(v.nbytes for v in arrays.values()),
        target_slots=batch.target._fields,
        prior_free_cpu_packet=receipt.CPU,
        equivalence=EQUIVALENCE,
        node=platform.node(),
        created_normalization=False,
    )
    path = out / "sample.json"
    epoch.atomic(path, epoch.encode(result))
    verify(json.loads(path.read_bytes()) == json.loads(epoch.encode(result)), "sample receipt")
    epoch.atomic(out / "complete.json", epoch.encode({"sample.json": forge_pool.digest(path)}))
    print(entries, digest, elapsed, forge_pool.digest(out / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    accept(a.home, a.out)
