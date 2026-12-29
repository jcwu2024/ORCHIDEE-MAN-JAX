"""Re-read the historical 185 bottom-flux event from this trial's own December.

The old and new assembled systems are each tested with identical inputs to
the same local Fortran expressions, the full JAX solve and a dense check.
Neither state nor surplus water from any replay is returned to the model.
"""

import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.compact_physics import activity, phase_scan
from research.compact_physics.renewal import annual, campaign, cohort, events, matrix, records
from research.compact_physics.supply import quota, remote
from research.monthly_coarse_graining import compact_run, multisoil_control, multisoil_physical
from research.monthly_coarse_graining.delivery_capture import sha, verify

KEY = "185.0-097.0"
CODE = "d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6"
SAMPLE = "53b15c282196323a27a9f9feafdb95c7ec7ee426307f8e8908e43d8e80f0e980"
HOME = campaign.BASE
CLOCK = 211510  # 1973, day 27, step 22
REJECTED = 859700
WINDOWS = ((1973, 27, 22, CLOCK), (2010, 26, 20, REJECTED))
SOURCE = "2ca26a29a16d9e81a82533382ec3f11d78097c828ae47555e1795a04c3042a74"
BINARY = "e45d1106a1a66153adf48bcde23186a2bde04926263980e3d06baab2d85928b7"
STEP = phase_scan.interval
SUMMARY = events.summarize
TILE = hy.hydrol_soil_tile_explicit_step


def tap(*args, **kw):
    point = {}

    def read(**x):
        tile = TILE(**x)
        verify(not point, "duplicate normal solve")
        system, coef, output = tile.setup, tile.coef_after_infilt, tile.solve
        point.update(
            e=system.e[0],
            f=system.f[0],
            g=system.g1[0],
            rhs=output.rhs[0],
            tri=output.mcl_after_tridiag[0],
            initial=x["mc"][0],
            ice=x["profil_froz"][0],
            liquid=tile.mclint_for_flux[0],
            mc=tile.infilt.mc[0],
            top=tile.surface.flux_top[0],
            free=x["free_drain_coef"][0],
            mask=x["mask_soiltile"][0],
            sink=x["rootsink"][0],
            k=coef.k[0, -1],
            a=coef.a[0, -1],
            b=coef.b[0, -1],
            used=coef.mc_used[0, -1],
            bin=coef.bin_i[0, -1],
            dt=x["dt_days"],
            mcr=x["mcr"][0],
        )
        return tile

    with patch.object(hy, "hydrol_soil_tile_explicit_step", read):
        updated, report = STEP(*args, **kw)
    report[-1]["system"] = point
    return updated, report


def observe(site, day, d):
    stats, water = SUMMARY(site, day, d)
    return dict(stats, matrix=d["system"], detail={k: d[k] for k in events.TERMS}), water


def scalar_inputs(dz, systems):
    """The historical wrapper takes three positional systems with no station IDs."""
    ordered = {slot: {"event": event} for slot, event in zip(matrix.IDS, systems, strict=True)}
    return matrix.inputs(dz, ordered)


def replay(row, sample, failed, scalar):
    verify(sha(scalar.read_bytes()) == BINARY and scalar.resolve() == scalar, "Fortran identity")
    old = row["sites"][KEY]["event"]
    batch = dict(old1973=old, new1973=sample, new2010=failed)
    dz = np.asarray(row["dz"])
    # The original scalar program reads exactly three systems per invocation.
    text = scalar_inputs(row["dz"], batch.values())

    def f90():
        return np.array(
            [
                list(map(float, s.split()))
                for s in subprocess.check_output([str(scalar)], input=text, text=True).splitlines()
            ]
        )

    table = f90()
    verify(table.shape == (3, 19) and table.tobytes() == f90().tobytes(), "scalar repeat")
    out = {}
    for (name, entry), native in zip(batch.items(), table, strict=True):
        verify(entry["dt"] == 1 / 48 and entry["mask"] == entry["free"] == 1 and not any(entry["ice"]), "warm solve")
        v = matrix.native(dz, entry)
        verify(v.tobytes() == matrix.native(dz, entry).tobytes(), "full repeat")
        dense = np.diag(entry["f"]) + np.diag(entry["e"][1:], -1) + np.diag(entry["g"][:-1], 1)
        sol = np.linalg.solve(dense, entry["rhs"])
        check = dict(full_jax=v, fortran=native, dense=sol)
        peak = max(float(np.max(abs(z[:11] - entry["tri"]))) for z in check.values())
        out[name] = dict(
            full_jax=dict(zip(matrix.FIELDS, v[11:].tolist(), strict=True)),
            fortran=dict(zip(matrix.FIELDS, native[11:].tolist(), strict=True)),
            peak_profile_error=peak,
            dense_implicit=(sol[-1] * entry["a"] + entry["b"]) * entry["dt"],
            liquid_difference=float(np.max(np.abs(np.subtract(entry["liquid"], entry["mc"])))),
            actual=describe(entry),
        )
        verify(peak < 1e-13, "profile")
    return out


def describe(entry):
    a, b = entry["a"], entry["b"]
    after = entry["tri"][-1]
    return dict(
        before=entry["used"],
        bin=entry["bin"],
        after=after,
        mcr=entry["mcr"],
        zero=-b / a if a else None,
        implied=(a * after + b) * entry["dt"],
        sink_last=entry["sink"][-1],
        sink_sum=sum(entry["sink"]),
    )


def window(year, n, step, k, start, days, m, origin, out, data):
    idx = year - 1962
    begin = (idx + 1) * 365
    prior = {a: np.asarray(v[idx]) for a, v in records.load(origin, m, "dec").items()}
    verify(len(prior) == 70 and int(prior["column.clock"]) == begin * 48, "December")
    if k == REJECTED:
        verify(
            records.tree_signature(prior) == records.tree_signature(records.load(origin, m, "last-safe")),
            "not last safe",
        )
    state = activity.restore(prior, begin * 48, activity.origin(start["site"], start["column"]))
    dayslice = annual.frame(days, begin, begin + n)
    verify(int(dayslice.end_clock[-1]) - 48 + step == k, "wrong event")
    args = jax.device_put((start["site"], state, start["params"], dayslice))
    log = data[str(year)] = dict(k=k, day=n, step=step, december=records.tree_signature(prior))

    def evaluate(kind):
        fn = partial(events.solve, mode="events")
        if m["input"]["njsc"] == 2:
            fn = multisoil_physical.bind2(fn)
        exe, build = compact_run.compile_checked(fn, *args)

        def one():
            error, (end, part) = jax.device_get(jax.block_until_ready(exe(*args)))
            if k == REJECTED:
                verify(error.get() is not None, "failure disappeared")
                err = annual.diagnose(error.get(), part, state)
                verify(err["k"] == k and err["reason"] == "bad_soil", "wrong failure")
                log[kind + "_exit"] = multisoil_control.delta(m["exit"]["terms"], err["terms"])
            else:
                verify(error.get() is None and int(end.clock) == int(dayslice.end_clock[-1]), "failed prefix")
            daily, edge, stats, water = part[:4]
            return dict(final=end, day=daily, edge=edge, stats=stats, water=water)

        value = one()
        log[kind] = dict(build=build, repeat=annual.compare(value, one()))
        print(year, kind, log[kind]["repeat"]["bits_different"], flush=True)
        return value

    normal = evaluate("normal")
    with patch.object(phase_scan, "interval", tap), patch.object(events, "summarize", observe):
        changed = evaluate("watched")
    info = changed["stats"].pop("matrix")
    steps = changed["stats"].pop("detail")
    log["switch"] = annual.compare(normal, changed)
    # Full mode comparisons above include the complete invocation. Only
    # observations up to the event are admissible for a failed year.
    checks = [log["switch"], log["normal"]["repeat"], log["watched"]["repeat"]]
    if k == REJECTED:
        checks.extend((log["normal_exit"], log["watched_exit"]))
    else:
        hist = records.load(origin, m, "history")
        piece = {"obs": normal["day"].obs, "carbon": normal["edge"]["carbon"], **normal["stats"]}
        expected = {a: hist[a][begin : begin + n] for a in piece if a != "obs"}
        expected["obs"] = hist["days"][begin : begin + n, :6]
        log["annual"] = multisoil_control.delta(expected, piece)
        checks.append(log["annual"])
    log["clean"] = all(x["bits_different"] == 0 for x in checks)
    sealed = records.save(out, data, "step-" + str(year), {a: v[-1, :step] for a, v in {**info, **steps}.items()})
    log["terms"] = {a: sealed[a][-1].tolist() for a in steps}
    log["peak_through_step"] = float(np.max(np.abs(sealed["soil_balance"])))
    return {a: sealed[a][-1].tolist() for a in info}


def run(out):
    import resource

    t0 = time.perf_counter()
    origin = HOME / "probes-01/train" / KEY
    m, pin = records.read(origin, CODE, KEY, "probes")
    verify(
        pin == SAMPLE
        and m["job"] == "17784817"
        and m["through"] == 2009
        and m["input"]["role"] == "train"
        and m["exit"]["k"] == REJECTED
        and m["exit"]["reason"] == "bad_soil"
        and matrix.IDS[KEY] == CLOCK,
        "unverified scope",
    )
    old = records.data(quota.RT / "transfer/compact-renew-7ad17f81/matrix-01/data.json", SOURCE)
    data = dict(
        code=CODE,
        site=KEY,
        trial=pin,
        source=SOURCE,
        scalar=BINARY,
        script=sha(Path(__file__).read_bytes()),
        files={},
        release=False,
        training=False,
        runtime=remote.environment(),
        capacity=quota.capture(out, 1440, paired=True),
    )
    profile = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        start, days = cohort.Assets().bind(KEY, Path(tmp), profile, 50)
    verify(records.encode(profile) == records.encode(m["input"]), "different inputs")
    data["inputs"] = sha(records.encode(profile))
    np.testing.assert_array_equal(old["dz"], profile["dz_mm"])
    print("bound", KEY, flush=True)
    new, failed = [window(*args, start, days, m, origin, out, data) for args in WINDOWS]
    data["engines"] = replay(old, new, failed, HOME / "matrix-01/scalar")
    data["clean"] = all(data[str(y)]["clean"] for y, *_ in WINDOWS)
    data.update(
        wall_s=time.perf_counter() - t0,
        cpu_s=time.process_time(),
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    seal = records.write(out / "run.json", records.encode(data))
    records.write(out / "receipt", (seal + "\n").encode())
    print("saved", data["clean"], seal, flush=True)


if __name__ == "__main__":
    (label,) = sys.argv[1:]
    verify(
        re.fullmatch("drain-0[12]", label)
        and not os.getenv("SLURM_JOB_ID")
        and re.fullmatch(r"ibtest0[1-4]", platform.node().split(".")[0])
        and len(os.sched_getaffinity(0)) == 1
        and jax.config.x64_enabled
        and HOME.resolve(strict=True) == HOME,
        "small test only",
    )
    root = HOME / label
    root.mkdir()
    run(root)
