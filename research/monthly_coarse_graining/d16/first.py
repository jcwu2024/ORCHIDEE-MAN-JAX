"""D16 regression and bounded CPU test with a separate paired reference update."""

import argparse
import json
import os
import platform
import resource
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from .. import canopy_data, compact_carbon, forge_pool
from ..delivery_capture import verify
from . import archive, decline, device, epoch, evaluate, fit, probe, readback, unified, windows

RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
TAG = "hybrid-d16-first-fa2231ed"
DEV = RT / "transfer" / canopy_data.TAG
OLD = RT / "transfer" / readback.TAG / "sample.zip"
TAIL = RT / "transfer" / TAG / "tail.zip"
CONTROL = RT / "outputs/research" / readback.TAG / "r02"
TRIAL = RT / "outputs/research/compact-d16b-a9ecbc05"


class TwoFiles(zipfile.ZipFile):
    """Read two disjoint signed zip files, without unpacking or duplicating the shared index."""

    def __init__(self, extra):
        super().__init__(OLD)
        self.extra = extra
        verify(not set(self.namelist()).intersection(extra.namelist()), "ambiguous member")
        for f in (self, extra):
            verify(len(set(f.namelist())) == len(f.namelist()), "duplicate member")

    def read(self, name, *args, **kwargs):
        if name in self.extra.NameToInfo:
            return self.extra.read(name, *args, **kwargs)
        return super().read(name, *args, **kwargs)


def compare(folder, first, baseline):
    pin = first["update"]
    raw = (folder / "probe-only.npz").read_bytes()
    verify(readback.checkpoint(raw, pin) == 61352, "first update readback")
    before = readback.unpack((CONTROL / "probe-only.npz").read_bytes())
    after = readback.unpack(raw)
    verify(before.keys() == after.keys(), "optimizer fields")
    diff = {}
    for k, x in before.items():
        y = after[k]
        group = k.split(".", 1)[0]
        verify(x.shape == y.shape and x.dtype == y.dtype, k)
        diff[group] = max(diff.get(group, 0.0), float(np.max(np.abs(x - y))))
    index = [first["visited"].index(v) for v in baseline["binding"]["order"]]
    # Old and new providers remain distinct. Exact equality is required only for the old target and discrete events.
    for name in ("terms", "target", "events", "prediction"):
        x, y = np.array(first[name])[index], np.array(baseline[name])
        if name in ("events", "target") and folder.name == "smoke":
            np.testing.assert_array_equal(x, y)
        diff[name] = float(np.max(np.abs(x - y)))
    diff["loss"] = abs(first["loss"] - baseline["loss"])
    verify(diff["initial"] == 0, "initializer")
    if folder.name == "smoke":
        verify(max(diff.values()) <= 1e-8, "original path changed: " + str(diff))
    print("vs r02", folder.name, diff)
    return diff


def branches(example):
    """Unit interventions on a real 305 state, not new teacher labels or observed low-leaf cases."""
    plant = example.initial.plant
    guard = jax.jit(decline.carbon_step)
    t = example.target
    result = {}
    for key in ("gate", "empty", "signed"):
        s = plant
        if key != "signed":
            lai = 0.01 if key == "gate" else 0.0
            stock = np.array(plant.carbon, copy=True)
            stock[0] = lai / decline.SLA
            if lai == 0:
                stock[17:] = 0
            s = plant._replace(
                carbon=stock,
                lai=np.asarray(lai),
                veget=1 - np.exp(-lai),
                vcmax=plant.vcmax if lai else np.zeros_like(plant.vcmax),
            )
        f = compact_carbon.CompactCarbonForcing(
            np.full(48, -1e-10 if key == "signed" else 0.0),
            example.days.air.temp_air[0],
            t.growth[0],
            t.soil_k[0],
            t.wetness[0],
        )
        end, d = jax.device_get(guard(s, f, example.params, example.site.geometry))
        verify(bool(d.valid) and abs(d.balance) < 1e-8 and end.carbon[3] > 0, key)
        verify((d.gpp < 0 if key == "signed" else d.gpp == 0 and end.lai <= s.lai), key + " GPP")
        result[key] = dict(
            lai=float(end.lai), gpp=float(d.gpp), closure=float(d.balance), inventory=[float(d.agb), float(d.bgb)]
        )
    return result


def smoke(home):
    verify(
        platform.node().split(".")[0] in {f"ibtest0{i}" for i in range(1, 5)}
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1,
        "free test only",
    )
    verify(home.parent == RT / "outputs/research" / TAG and jax.default_backend() == "cpu", "cpu namespace")
    verify(forge_pool.digest(OLD) == archive.SAMPLE and forge_pool.digest(TAIL) == epoch.TAIL_SHA, "packets")
    baseline = device.reference(CONTROL)
    home.mkdir(exist_ok=False)
    source = dict(packet=archive.SAMPLE, tail=epoch.TAIL_SHA)
    with zipfile.ZipFile(TAIL) as extra, TwoFiles(extra) as z:
        reader = windows.Reader(z)
        engine = fit.Engine(reader)
        folder = home / "smoke"
        state, history, part = fit.train(engine, reader, "smoke", source, folder, stop=1)
        verify(part["remaining"] == 1 and history[0]["accepted"], "first batch")
        regression = compare(folder, history[0], baseline)
        # Deliberately compute the next batch once off to the side, with no write or live optimizer mutation.
        expected, check = fit.batch(engine, reader, epoch.plan("smoke")["order"][1], 1, state)
        verify(check["accepted"] and check["step"] == 2, "tail " + str(check["failures"]))
        del state
        restored, history, release = fit.train(engine, reader, "smoke", source, folder, resume=True)
        verify(
            epoch.state_id(expected) == epoch.state_id(restored)
            and check["loss"] == history[1]["loss"]
            and history[1]["step"] == 2
            and check["visited"] == history[1]["visited"]
            and release["summary"]["updated"]["windows"] == 3,
            "tail resume mismatch",
        )
        verify(set(reader.pins) == set(z.namelist() + extra.namelist()), "not all and only selected files read")
        proof = dict(
            before=check["before"],
            after=check["after"],
            loss=check["loss"],
            seconds=check["batch_s"],
            equal=True,
            extra_updates=0,
        )
        probe.write(home / "resume.json", dict(control=device.CPU, max_abs=regression, tail=proof))
        probe.write(home / "branches.json", branches(reader.sample(*windows.SAMPLE[1])[0]))
        probe.write(home / "origins.json", reader.pins)
        # Deliberately use a fresh state and moments. Only the fixed normalization and compiled program are shared.
        check_reader = unified.TwoWindow(TRIAL, reader)
        ref = dict(
            physical=unified.PHYSICAL, providers=[list(x) for x in unified.SOURCE.values()], catalog=archive.SAMPLE
        )
        trial = home / "unified"
        _, history, alternate = fit.train(engine, check_reader, "unified", ref, trial)
        verify(
            alternate["summary"]["updates"] == 1 and alternate["binding"]["initial"] == release["binding"]["initial"],
            "trial admission or isolation",
        )
        probe.write(
            home / "independent.json", dict(inputs=check_reader.sources, vs_old=compare(trial, history[0], baseline))
        )
        # Use only the old provider's restored endpoint.
        evaluate.evaluate(DEV, home, engine, restored[0], release, pilot=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("home", type=Path)
    opts = a.parse_args()
    start = perf_counter()
    verify(not (opts.home / "complete.json").exists(), "sealed output")
    smoke(opts.home)
    record = dict(
        mode="smoke",
        code=os.environ["ORCHIDEE_BENCH_GIT"],
        host=platform.node(),
        python=sys.executable,
        interface=str(Path(__file__).resolve()),
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        wall_s=perf_counter() - start,
    )
    probe.write(opts.home / "runtime.json", record)
    files = {
        p.relative_to(opts.home).as_posix(): forge_pool.digest(p) for p in sorted(opts.home.rglob("*")) if p.is_file()
    }
    probe.write(opts.home / "complete.json", files)
    verify(files == json.loads((opts.home / "complete.json").read_bytes()), "seal")
    print(record)


if __name__ == "__main__":
    main()
