"""Failed training-site prefixes and the shared snow kernel, without accepting any exit state."""

import os
import platform
import re
import sys
import tempfile
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.compact_physics import activity, phase_scan
from research.compact_physics.renewal import annual, cohort, events, records
from research.compact_physics.supply.quota import RT
from research.monthly_coarse_graining import compact_run, multisoil_control
from research.monthly_coarse_graining.delivery_capture import sha, verify

HOME = RT / "outputs/research/compact-renew-7ad17f81"
EXECUTED = "d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6"
CASES = {
    "073.0-115.0": (32, 824941, 3, "1a09937b424aa4d6ce74f32000e5adec1d0762ca84bfbe736698f151b5b2ff56"),
    "081.0-113.0": (2, 823501, 5, "2929a02abae390a735b39c6466af1b2c6ae333fbfe2cc48afcc257a947ba69b8"),
}
STEP = phase_scan.interval
SUMMARY = events.summarize
GONE = hy.explicitsnow_gone_step
FALL = hy.explicitsnow_fall_step
TRANSFER = hy.explicitsnow_transf_step
OUT = ("snowtemp", "snowrho", "snowdz", "snowliq", "grndflux", "snowmelt")
OBS = (
    "previous_snow",
    "previous_snowdz",
    "melt",
    "snow_mass",
    "vevapsno",
    "subsinksoil",
    "snow_balance",
    "combined_balance",
    "potential_sub",
)


def probe(*args, **kw):
    tap = {}

    def deposit(**x):
        out = FALL(**x)
        tap.update(
            fall_dz=out.snowdz[0],
            fall_rho=out.snowrho[0],
            fresh=out.dsnowfall[0],
            rho_new=out.rhosnew[0],
            snowfall=x["precip_snow"][0],
        )
        return out

    def levels(**x):
        out = TRANSFER(**x)
        tap.update(trans_dz=out.snowdz[0], trans_rho=out.snowrho[0])
        return out

    def melt(**x):
        out = GONE(**x)
        tap.update({"in_" + k: v[0] for k, v in x.items() if k != "dt_sechiba"})
        tap.update({"out_" + k: getattr(out, k)[0] for k in OUT})
        return out

    with (
        patch.object(hy, "explicitsnow_fall_step", deposit),
        patch.object(hy, "explicitsnow_transf_step", levels),
        patch.object(hy, "explicitsnow_gone_step", melt),
    ):
        state, result = STEP(*args, **kw)
    result[-1].update(loss=dict(tap, **{k: result[-1][k] for k in OBS}))
    return state, result


def retain(site, day, detail):
    stats, sample = SUMMARY(site, day, detail)
    return dict(stats, loss=detail["loss"]), sample


def gone_read(v):
    """explicitsnow.f90:1337-1362. Test only the tiny-pack branch, before and after its writes."""
    rho = np.asarray(v["in_snowrho"], float)
    dz = np.asarray(v["in_snowdz"], float)
    verify(rho.shape == dz.shape == (3,) and np.all(dz >= 0), "shape")
    depth = float(sum(dz))
    before = float(sum(rho * dz))
    after = float(sum(v["out_snowrho"] * v["out_snowdz"]))
    debit = after + float(v["out_snowmelt"]) - before
    result = dict(
        depth=depth,
        before=before,
        after=after,
        local=debit,
        tiny=0 < depth <= 1e-8,
        unexplained=float(v["snow_balance"]) - debit,
    )
    if result["tiny"]:
        # The reference zeroes snowdz before summing. Never feed this diagnostic to the solver.
        source_dz = np.zeros_like(dz)
        result.update(source_melt=float(sum(rho * source_dz)), source_residual=-before)
    return result


def repeat_gone(tap):
    data = {k[3:]: x[None] for k, x in tap.items() if k.startswith("in_")}

    def one():
        out = GONE(**data)
        return {k: np.asarray(getattr(out, k)[0]) for k in OUT}

    actual = one()
    return dict(
        repeat=multisoil_control.delta(actual, one()),
        shared=multisoil_control.delta({k: tap["out_" + k] for k in OUT}, actual),
        gone=gone_read(tap),
    )


def run(path, key):
    n, clock, texture, receipt = CASES[key]
    folder = HOME / "panel-01/train" / key
    m, pin = records.read(folder, EXECUTED, key, "panel")
    verify(
        pin == receipt
        and m["job"] == "17784927"
        and m["status"] == "physical_exit"
        and m["exit"]["reason"] == "bad_snow",
        "receipt",
    )
    dec = records.load(folder, m, "last-safe")
    for k, v in records.load(folder, m, "dec").items():
        np.testing.assert_array_equal(v[-1], dec[k])
    year, count = m["through"] + 1, m["exit"]["day"]
    verify((year, count, m["exit"]["k"]) == (2008, n, clock), "bound failure")
    startday = (year - 1961) * 365
    profile = {}
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        start, days = cohort.Assets().bind(key, Path(tmp), profile, year - 1960)
    expected = dict(m["input"], weather=m["input"]["weather"][: year - 1960])
    verify(records.encode(profile) == records.encode(expected) and int(profile["njsc"]) == texture, "weather or inputs")
    site = start["site"]
    state = activity.restore(dec, startday * 48, activity.origin(site, start["column"]))
    args = jax.device_put((site, state, start["params"], annual.frame(days, startday, startday + count)))
    report = dict(
        site=key,
        code=EXECUTED,
        receipt=pin,
        input=sha(records.encode(expected)),
        script=sha(Path(__file__).read_bytes()),
        k=m["exit"]["k"],
        last_safe=m["files"]["last-safe"]["sha"],
        release=False,
        accepted=False,
        diagnostic=True,
    )

    def evaluate(mode):
        invoke, timing = compact_run.compile_checked(partial(events.solve, mode="events"), *args)
        print(mode, "ready", flush=True)

        def once():
            err, (ignored, part) = jax.device_get(jax.block_until_ready(invoke(*args)))
            verify(err.get() is not None, "failure not reproduced")
            error = annual.diagnose(err.get(), part, state)
            verify((error["k"], error["reason"]) == (report["k"], "bad_snow"), "different event")
            daily, edge, stats, water = part[:4]
            values = dict(daily=daily, edge=edge, stats=stats, water=water)
            return error, values

        failure, observation = once()
        control = annual.compare(observation, once()[1])
        report[mode] = dict(error=failure, repeat=control, timing=timing)
        verify(control["bits_different"] == 0, "nonrepeatable")
        return observation

    ordinary = evaluate("normal")
    with patch.object(phase_scan, "interval", probe), patch.object(events, "summarize", retain):
        observed = evaluate("watched")
    trace = observed["stats"].pop("loss")
    report["on_off"] = annual.compare(ordinary, observed)
    report["original_terms"] = multisoil_control.delta(m["exit"]["terms"], report["normal"]["error"]["terms"])
    j = m["exit"]["step"] - 1
    hit = {k: v[-1, j] for k, v in trace.items()}
    report.update(repeat_gone(hit))
    report["observed"] = {k: v.tolist() for k, v in hit.items()}
    report["clean"] = all(report[k]["bits_different"] == 0 for k in ("original_terms", "on_off", "repeat", "shared"))
    print("diagnostic", report["clean"], report["gone"], records.write(path, records.encode(report)))


if __name__ == "__main__":
    (label,) = sys.argv[1:]
    verify(
        re.fullmatch(r"loss-0[12]", label)
        and not os.getenv("SLURM_JOB_ID")
        and re.fullmatch(r"ibtest0[1-4]", platform.node().split(".")[0])
        and len(os.sched_getaffinity(0)) == 1
        and jax.config.x64_enabled
        and HOME.resolve(strict=True) == HOME,
        "small test only",
    )
    for site in CASES:
        run(HOME / (label + "-" + site[:3] + ".json"), site)
