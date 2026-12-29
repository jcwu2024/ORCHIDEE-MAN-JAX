"""Warm 141 paired half-hours with no propagation from the replays.

Read the day 2 and year-2 day 27 inlets from the research column. The
reference here is not full JAX. Each replay receives exactly the same fast
state, plant, atmosphere and liquid profile. Only the new column carries
the area-scaled AE in addition to the previous tile charge.
"""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import activity, phase_scan, snow
from . import after, column

PIN = "dfdbf1fe10bf784f94d8ac0023ebf757a32283b5b22f3bb44a0b09425125b864"
DETAIL = (
    "temperature bare_temperature frozen liquid mc pcapa_en soilflx soilcap surface humrel qsurf "
    "growth gpp gsmean wet transpir bare roots us rootsink ground shumdiag stempdiag"
).split()


def control_sites(start):
    """The archived heat call expands **site.snow. Keep its original three keys."""
    original = start["site"]
    verify(set(original.snow) == set(snow.LAYERS), "historical snow schema")
    current = original._replace(snow=dict(original.snow, optics=start["optics"]))
    return current, original


def matched(site, rows, grid, *, tracked):
    """Never feed an output into another step. Lagged AE substitution is diagnostic only."""

    def step(_, row):
        fast, liq, pack, plant, tide, air, snowfall = row
        if tracked:
            pair = fast, liq, pack
        else:
            ae = jnp.where(grid, pack.ae_ns[0], fast.soil.ae)
            pair = fast._replace(soil=fast.soil._replace(ae=ae)), liq
        nxt, (_, _, _, _, trace) = phase_scan.interval(
            site, plant, tide, pair, air, observe=True, snowfall=snowfall if tracked else None
        )
        after = nxt[0]
        return None, dict(
            **{k: trace[k] for k in DETAIL},
            albedo=after.surface.albedo[0],
            z0m=after.surface.z0m[0],
            exit_humrel=after.humrel,
            exit_qsurf=after.qsurf,
            ae=after.soil.ae,
        )

    return jax.lax.scan(step, None, rows)[1]


def lag(values, day, origin):
    """Same-day unupdated plant, previous fast state, including yesterday's last step."""
    previous = origin if day == 0 else jax.tree.map(lambda v: v[day - 1, -1], values)
    return jax.tree.map(lambda v, b: np.concatenate((b[None], v[day, :-1])), values, previous)


def warm(folder, start, days, log):
    parent = after.SOURCE / "column-warm"
    verify(parent.resolve() == parent, "warm reference path")
    raw = (parent / "run.json").read_bytes()
    verify(sha(raw) == (parent / "receipt").read_text().strip() == PIN, "warm origin")
    m = json.loads(raw)
    verify(
        m["input"] == log["input"]
        and m["code"] == after.PRIOR
        and m["arm"] == "warm"
        and m["finished"]
        and m["ctrl_exact"]
        and not m["release"],
        "warm identity",
    )
    log["anchor"] = PIN
    log["diagnostic"] = True

    def read(k):
        return pkg.read_npz(parent / (k + ".npz"), m["files"][k])

    expected = read("daily")
    site, original = control_sites(start)
    cls = int(site.heat.njsc[0])
    invoke = physical.Kernels(log.setdefault("compact", dict(njsc=cls)))
    first, _ = column.start_arm(invoke, dict(start, site=site), days, legacy=False)
    targets, fixed, times = [], [], []
    for lo, i in ((1, 0), (365, 26)):
        q = first if lo == 1 else activity.restore(read("before-365"), 17520, first)
        chunk = column.subset(days, lo, lo + 28)
        fn = partial(phase_scan.integrate, observe=True, snapshots=True)
        z, (daily, _, _, trace, _) = invoke("inspect", fn, jax.device_put((site, q, start["params"], chunk)))
        values = pkg.flatten(daily)
        after.exact(log, f"daily-{lo}", {k: expected[k][lo : lo + 28] for k in values}, values)
        if lo == 365:
            after.exact(log, "next", read("before-393"), pkg.flatten(z))
        trace = jax.device_get(trace)
        snap = trace["snapshot"]
        air, plant, inund = jax.tree.map(lambda v: v[i], (chunk.air, snap["plant"], snap["inundation"]))
        pack = lag(snap["pack"], i, q.pack)
        fast = lag(snap["fast"], i, q.column.fast)
        liquid = lag(trace["liquid"], i, q.liquid)
        fixed.append((fast, liquid, pack, plant, inund, air, chunk.precip_snow[i]))
        targets.append({k: trace[k][i] for k in (*DETAIL, "albedo", "z0m", "exit_humrel", "exit_qsurf", "ae")})
        times.append(chunk.end_clock[i] - 47 + np.arange(48))
    rows = jax.tree.map(lambda *a: np.concatenate(a), *fixed)
    fast, _, pack, _, _, _, snowfall = rows
    verify(not pack.snow.any() and not pack.snowdz.any() and not snowfall.any(), "not bare")
    times = np.concatenate(times)
    verify(18791 in times and 18792 in times, "missing source step")
    output = dict(clock=times, tile=fast.soil.ae, grid=pack.ae_ns[:, 0], cap=fast.soil.limit, live=column.join(targets))
    log["local"] = {}
    for tracked, replay_site in ((True, site), (False, original)):
        args = jax.device_put((replay_site, rows, False))
        fn = partial(matched, tracked=tracked)
        program, build = compact_run.compile_checked(physical.bind2(fn) if cls == 2 else fn, *args)
        for tag, grid in (("same", False), ("zero", False)) if tracked else (("old", False), ("scaled", True)):
            values, timing = compact_run.execute(program, *args[:2], jax.device_put(grid))
            output[tag] = jax.device_get(values)
            log["local"][tag] = dict(timing=timing, build=build if not grid and tag != "zero" else None)
    for name in ("live", "old", "scaled", "zero"):
        log["local"].setdefault(name, {})["vs_same"] = control.delta(output["same"], output[name])
    column.save(folder, log, "fixed", pkg.flatten(output))
    log["ctrl_exact"] = not log["local"]["zero"]["vs_same"]["bits_different"]
    verify(log["ctrl_exact"], "fixed state replay changed")
