"""Replay only the measured top-layer switch. Never generate or resume a trajectory."""

import os
import platform
import sys
from pathlib import Path

import jax
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.compact_physics.renewal import records
from research.compact_physics.supply.quota import RT
from research.compact_physics.winter import after, grain
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import sha, verify

BASE = RT / "outputs/research/compact-renew-7ad17f81"
TRACE = "1bff61bd02d5773afc2d6fe8c7ff05ad5de894e4e8460819cb9ea94ec89dd534"
GRAIN = "ff9988661f604ecfd34df9588eaf363589f8b7192ed9c1ef2efd99a1a2750eba"
SWAP = ("snowliq", "snowtemp", "snowrho", "snowdz")


def refreeze_layer(x, j):
    """explicitsnow_melt_refrz lines 1450-1504, only the measured cold, no-drain top layer.

    Scalar binary64 in source order. This is not a result from a Fortran compiler.
    """
    rho, dz, t, liq = [float(x[name][j, 0]) for name in ("snowrho", "snowdz", "snowtemp", "snowliq")]
    verify(0 < rho < 750 and dz > 1.0e-6 / 3 and t < 273.15 and liq >= 0, "not the cold top layer")
    heat = 2106.0
    fusion = 2.8345e6 - 2.5008e6
    water = rho * dz / 1000.0
    verify(liq < water, "all liquid")
    # No zphase and no compression in 1.1-1.4, but density is reconstructed.
    rho = water * 1000.0 / dz
    capacity = rho * heat
    cooling = capacity * (273.15 - t) * dz
    # snowliq * chalfu0 * ph2o in the numerator, (chalfu0 * ph2o)
    # in the denominator, as written. Do not pre-combine the former.
    available = liq * fusion * 1000.0
    release = min(cooling, available)
    tnew = t + release / (capacity * dz)
    deduction = (tnew - t) * capacity * dz / (fusion * 1000.0)
    raw = liq - deduction
    hold = (0.03 + (0.10 - 0.03) * max(0.0, 200.0 - rho) / 200.0) * dz * rho / 1000.0
    verify(max(0.0, raw) < hold, "drainage in top layer")
    return dict(
        raw=raw,
        temperature=tnew,
        top=max(raw, 0.0),
        liquid_limited=available <= cooling,
        available=available,
        cooling=cooling,
        deduction=deduction,
    )


def snapshots(host, code, seal):
    raw = records.data(BASE / "trace-02/trace.json", TRACE)
    trial = BASE / "storm-01/full-snow319"
    verify((trial / "receipt").read_text().strip() == seal, "native receipt")
    m = records.data(trial / "run.json", seal)
    prev = records.data(after.SOURCE / "snow319-04/run.json", grain.PIN)
    p = records.data(RT / "outputs/research/compact-thaw-99dea913/grain-02/run.json", GRAIN)
    verify(
        m["code"] == code
        and m["finished"]
        and m["ctrl_exact"]
        and not m["release"]
        and m["arm"] == "full-snow319"
        and m["job"] == host
        and m["input"] == raw["input"] == prev["input"] == p["input"]
        and p["local"]["clock"] == grain.SWITCH
        and prev["ctrl_exact"],
        "unaligned",
    )
    x = pkg.read_npz(BASE / "trace-02/trace.npz", raw["data"])
    w = pkg.read_npz(trial / "window.npz", m["files"]["window"])
    root = pkg.read_npz(after.SOURCE / "snow319-04/window.npz", prev["files"]["window"])
    for src in (root, w):
        np.testing.assert_array_equal(src["clock"], np.arange(9457, 9601))
    np.testing.assert_array_equal(x["clock"], np.arange(9530, 9553))
    ix = np.searchsorted(w["clock"], x["clock"])
    y = {k[4:]: v[ix] for k, v in w.items() if k.startswith("tap_")}
    for z, src in ((x, root), (y, w)):
        for k in ("snowtemp", "snowdz", "snowgrain", "gtemp_in", "precip_snow", "snowliq"):
            z[k] = src[k][ix]
        np.testing.assert_array_equal(z["read_liq"], z["post_liq"])
    return x, y, float(p["local"]["pb"])


def controls(z, expected):
    err = control.delta(expected, z)
    verify(not err["bits_different"], "repeat not identical")
    return err["values"]


def replay(x, y, pb):
    """Both real input sets, then a single-field swap in both directions."""
    from research.compact_physics.renewal import trace_snow

    clocks = x["clock"]
    j = int(np.flatnonzero(clocks == grain.SWITCH)[0])
    run = jax.jit(trace_snow.standalone)
    result = []
    for name, a, b in (("compact", x, y), ("native", y, x)):
        data = {k[4:]: v for k, v in a.items() if k.startswith("pre_")}
        expected = {k: v for k, v in a.items() if k.startswith("post_")}
        base = pkg.flatten(run(data))
        zero = controls(base, pkg.flatten(run(data)))
        diff = control.delta(expected, base)
        verify(a["precip_snow"][j] == 0 and (a["snowdz"][j] > 0).all(), "snow reader")
        verify(a["pre_precip_rain"][j] == 0 and a["pre_snowmelt"][j] == 0, "surface water")

        def read(value):
            liquid = a["read_liq"][j : j + 1].copy()
            liquid[0, 0] = value
            output = hy.explicitsnow_grain_step(
                snowliq=liquid,
                snowdz=a["snowdz"][j : j + 1],
                snowtemp=a["snowtemp"][j : j + 1],
                gtemp=a["gtemp_in"][j : j + 1],
                pb=np.array([pb]),
                snowgrain=a["read_grain"][j : j + 1],
            )
            return dict(grain=np.asarray(output.snowgrain), theta=np.asarray(output.ztheta))

        top = a["read_liq"][j, 0]
        original = read(top)
        ctrl = controls(original, read(top))
        gap = float(abs(original["grain"][0] - a["snowgrain"][j]).max())
        other = read(b["read_liq"][j, 0])
        trials = {}
        for field in ("none", *SWAP, "all"):
            values = {k: v.copy() for k, v in data.items()}
            for k in SWAP if field == "all" else (() if field == "none" else (field,)):
                values[k][j, 0] = b["pre_" + k][j, 0]
            out = pkg.flatten(run(values))
            out_liq = float(out["post_liq"][j, 0])
            trials[field] = dict(
                liq=out_liq, wet=out_liq > 0, q=float(out["post_q"][j, 0]), scalar=refreeze_layer(values, j)
            )
        result.append(
            dict(
                case=name,
                zero=zero,
                same_inputs=diff,
                raw=float(top),
                standalone_top=float(base["post_liq"][j, 0]),
                reader_input=float(a["read_grain"][j, 0]),
                swaps=trials,
                pre={k: float(data[k][j, 0]) for k in SWAP},
                reader=dict(
                    reference_gap=gap,
                    unchanged=ctrl,
                    grain=float(original["grain"][0, 0]),
                    swap=float(other["grain"][0, 0]),
                    effect=float(other["grain"][0, 0] - original["grain"][0, 0]),
                    theta=float(original["theta"][0, 0]),
                    matching=gap < 1e-12,
                ),
            )
        )
    return result


if __name__ == "__main__":
    host, code, seal, label = sys.argv[1:]
    verify(
        platform.node().split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04")
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and jax.config.x64_enabled
        and host.isdigit()
        and label in ("switch-01", "switch-02")
        and BASE.resolve(strict=True) == BASE,
        "small free test only",
    )
    report = dict(
        job=host,
        code=code,
        full=seal,
        trace=TRACE,
        prior=GRAIN,
        driver=sha(Path(__file__).read_bytes()),
        k=grain.SWITCH,
        diagnostic=True,
        release=False,
        cases=replay(*snapshots(host, code, seal)),
    )
    pin = records.write(BASE / (label + ".json"), records.encode(report))
    print(
        label,
        pin,
        [(a["case"], a["same_inputs"]["bits_different"], a["reader"]["reference_gap"]) for a in report["cases"]],
    )
