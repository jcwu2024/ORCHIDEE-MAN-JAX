"""Isolate the recorded 319 wet/dry metamorphism switch. No modified column is returned."""

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import activity, phase_scan
from . import after, column, midday

PIN = "2a4313d2ae67bbfa985ffba3a95d13e817dc564fc57b257ba27a68bccb500fc0"
CUT, SWITCH, STOP = 9529, 9538, 9552


class Exit(NamedTuple):
    clock: object
    fast: object
    liquid: object
    pack: object


def single(x, pb):
    """Use the shared kernel twice with one scalar altered *only* in this calculation.

    No fresh fall, excess-liquid heating or final snow removal here. Those
    conditions allow the layer input to be reconstructed from this record.
    Compare the reconstruction to the archived result before attributing an effect.
    """
    i = int(np.searchsorted(x["clock"], SWITCH))
    verify(
        x["clock"][i] == SWITCH
        and x["clock"][i - 1] == SWITCH - 1
        and x["precip_snow"][i] == x["maxmass"][i] == 0
        and (x["snowdz"][i] > 0).all()
        and not x["excess"][i].any()
        and x["snowliq"][i, 0] > 0,
        "not the registered wet layer",
    )
    old = x["snowdz"][i - 1 : i]
    levels = hy.explicitsnow_levels_step(old.sum(1))
    mix = hy.explicitsnow_transf_step(
        snowdz_old=old,
        snowdz=levels.snowdz,
        snowrho=x["density"][i - 1 : i],
        snowheat=x["snowheat"][i - 1 : i],
        snowgrain=x["snowgrain"][i - 1 : i],
    )
    a = x["snowliq"][i : i + 1]
    b = a.copy()
    b[0, 0] = 0.0

    def diagnose(liquid):
        v = hy.explicitsnow_grain_step(
            snowliq=liquid,
            snowdz=x["snowdz"][i : i + 1],
            gtemp=x["gtemp_in"][i : i + 1],
            snowtemp=x["snowtemp"][i : i + 1],
            pb=np.asarray([pb]),
            snowgrain=mix.snowgrain,
        )
        return np.asarray(v.snowgrain[0]), np.asarray(v.ztheta[0])

    wet, theta = diagnose(a)
    zero, _ = diagnose(a.copy())
    dry, other = diagnose(b)
    check = control.delta(dict(g=wet), dict(g=zero))
    verify(not check["bits_different"] and theta[0] > 0 == other[0], "grain readback")
    gap = abs(wet - x["snowgrain"][i])
    verify(gap.max() < 1e-12, "cannot reconstruct original grain")
    return dict(
        clock=SWITCH,
        top_liquid=float(a[0, 0]),
        pb=float(pb),
        wet_theta=theta.tolist(),
        dry_theta=other.tolist(),
        wet=wet.tolist(),
        dry=dry.tolist(),
        difference=(dry - wet).tolist(),
        original_gap=gap.tolist(),
        repeat=check,
    )


def propagate(site, state, air, snowfall, clocks, delta):
    """Change only the outgoing grain at k9538. Never change actual water or energy."""

    def step(carry, row):
        met, snow, k = row
        pair, (flux, ledger, _, _, detail) = phase_scan.interval(
            site, state.column.plant, state.column.inundation, carry, met, observe=True, snowfall=snow
        )
        fast, liquid, pack = pair
        g = pack.snowgrain.at[0, 0].add(jnp.where(k == SWITCH, delta, 0.0))
        pack = pack._replace(snowgrain=g)
        return (fast, liquid, pack), dict(flux=flux, ledger=ledger, trace=dict(detail, snowgrain=g[0]))

    end, outputs = jax.lax.scan(step, (state.column.fast, state.liquid, state.pack), (air, snowfall, clocks))
    return Exit(clocks[-1], *end), outputs


def audit(folder, start, days, log):
    parent = after.SOURCE / "snow319-04"
    verify(parent.resolve() == parent, "snow path")
    raw = (parent / "run.json").read_bytes()
    verify(sha(raw) == (parent / "receipt").read_text().strip() == PIN, "snow record")
    m = json.loads(raw)
    verify(
        m["input"] == log["input"] and m["arm"] == "snow319" and m["finished"] and m["ctrl_exact"] and not m["release"],
        "snow identity",
    )
    log.update(anchor=PIN, diagnostic=True)

    def read(k):
        return pkg.read_npz(parent / (k + ".npz"), m["files"][k])

    x = read("window")
    log["local"] = spot = single(x, days.air.pb.ravel()[SWITCH - 1])
    site = start["site"]._replace(snow=dict(start["site"].snow, optics=start["optics"]))
    invoke = physical.Kernels(log.setdefault("compact", dict(njsc=int(site.heat.njsc[0]))))
    first = activity.origin(site, start["column"])
    state, _ = midday.decode(read("snow-" + str(CUT)), CUT, first)
    select = np.unravel_index(np.arange(CUT, STOP), days.precip_snow.shape)
    air = jax.tree.map(lambda v: v[select], days.air)
    clocks = np.arange(CUT + 1, STOP + 1, dtype=np.int64)
    ix = np.searchsorted(x["clock"], clocks)
    np.testing.assert_array_equal(x["clock"][ix], clocks)
    args = jax.device_put((site, state, air, days.precip_snow[select], clocks))
    output = {}
    for key, shift in [("live", 0.0), ("zero", 0.0), ("grain", spot["difference"][0])]:
        z, v = invoke("diagnostic", propagate, (*args, jax.device_put(np.float64(shift))))
        verify(int(z.clock) == STOP, "grain endpoint")
        output[key] = pkg.flatten(dict(end=z, **v))
    live = output.pop("live")
    ref = {k: x[k.removeprefix("trace.")][ix] for k in live if k.startswith("trace.")}
    log["continuous"] = control.delta(ref, {k: live[k] for k in ref})
    log["zero"] = control.delta(live, output["zero"])
    log["shift"] = control.delta(live, output["grain"])
    log["ctrl_exact"] = not log["zero"]["bits_different"]
    column.save(
        folder,
        log,
        "diagnostic",
        dict(
            clock=clocks,
            **{"base." + k: v for k, v in live.items()},
            **{"altered." + k: v for k, v in output["grain"].items()},
        ),
    )
    verify(log["ctrl_exact"], "zero intervention changed")
