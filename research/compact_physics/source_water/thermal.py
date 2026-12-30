"""Bounded training-site diagnostics. No mixed state ever advances a trajectory.

Replay the actual full-JAX inlet with a one-step Compact function. Preserve
the original continuous differences and separately record the numerical
effect of changing from the continuous Compact scan to the replay.
"""

import argparse
import gc
import json
import os
import platform
import re
import tempfile
import time
import traceback
from functools import partial
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.driver import orchestration as driver
from research.compact_physics import activity, native_capture, native_cycle, phase_scan, snow
from research.compact_physics.renewal import alignment, annual, confirm, events, records, windows
from research.compact_physics.source_water.worker import HOME
from research.compact_physics.supply import quota, remote
from research.compact_physics.winter import forcing, matched
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_prepare as cp
from research.monthly_coarse_graining import compact_run, multisoil_control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, sha, verify

EXEC = "21f8b010c6aaecdc2f91222a789e3af35c25bf24"
REF = "bd1f84f5380591daf47703168c04f5eeff86bf42"
NATIVE = dict(
    leaf221="9a7f196f4158caefda52f0636736f3ae9eb3a503d2c101d0ea238fffb1b8387e",
    snow329="feea1ca14ba32d3ed97273c500f2525bff3f63db8c8a84ea2cac88da729e8473",
)
# Include pre-event, event and recovery. Do not infer on unobserved intervals.
WINDOWS = {
    "leaf221": (
        (49, 64),
        (150, 164),
        (579, 594),
        (5997, 6016),
        (7197, 7224),
        (9297, 9322),
        (20768, 20802),
        (21022, 21042),
        (21713, 21731),
        (22620, 22645),
        (22704, 22738),
    ),
    "snow329": ((49, 56), (63, 99), (3770, 3810), (6067, 6090)),
}
DETAIL = (
    "temperature pcapa_en soilflx soilcap surface growth gpp wet transpir bare roots us rootsink "
    "ground shumdiag stempdiag liquid mc bare_charge snowdz melt soilcap_in soilflx_in netrad "
    "sensible latent_flux"
).split()
TARGET = ("growth", "shumdiag", "stempdiag", "exit_humrel", "exit_qsurf")
CAPTURE = native_capture.hook


class Plant(NamedTuple):
    lai: object
    veget: object
    vcmax: object
    temp_growth: object
    height: object


class Inlet(NamedTuple):
    fast: object
    liquid: object
    pack: object
    plant: object
    inundation: object


def times(key, year, count):
    start = (year - 1961) * 17520
    return np.array(
        [k for lo, hi in WINDOWS[key] for k in range(lo, hi + 1) if start + 48 < k <= start + 48 * (count + 1)]
    )


def native_inlet(previous, controls, emis, *, roots=None):
    """Only fields read by the half hour. Mirror packet_fields(..., step=True).

    The previous tile AE is not separately available in the full packet.
    With a Pack, transition.solve replaces this slot with the actual grid AE
    before use. Check this on the Compact replay. No inactive PFT1 roughness
    is used in place of the observed PFT14 value.
    """

    def get(k):
        return driver._previous_state_component_fields(previous, k + "_previous_step_state")

    h, t, d, e, v = (get(k) for k in ("hydrol", "thermosoil", "diffuco", "enerbil", "driver"))
    slow = driver._previous_state_component_fields(previous, SLOW)
    ix = jnp.array([0, 13])

    def take(x):
        return jnp.take(x, ix, axis=-1)

    pack = snow.Pack(
        **{k: h[k] for k in snow.Pack._fields if k not in ("gtemp", "ae_ns")}, gtemp=t["gtemp"], ae_ns=h["ae_ns"][:, 3]
    )
    heat = cp.t.CompactHeatState(
        **{k: take(t[k]) for k in ("ptn", "cgrnd", "dgrnd", "pcapa_en", "shum_ngrnd_permalong")},
        **{
            k: t[k]
            for k in ("cgrnd_snow", "dgrnd_snow", "lambda_snow", "temp_sol_beg", "soilcap", "soilflx", "stempdiag")
        },
        **{k: take(e[k]) for k in ("soilcap_pft", "soilflx_pft")},
    )
    rough = take(d["roughheight_pft"]).at[:, 0].set(0.0)
    surf = cp.s.CompactSurfaceState(
        albedo=v["albedo"],
        emis=emis,
        roughheight_pft=rough,
        **{k: d[k] for k in ("z0m", "z0h", "roughheight", "frac_snow_veg", "frac_snow_nobio")},
    )
    # At executable year start, nroot is absent from the restart file.
    # Observe the actual Hydrol diagnostic input after hydrol_var_init.
    soil = cp.Soil(h["mc"][0, :, 3], h["nroot"][0, 13] if roots is None else roots, h["us"][0, 13, 3])
    water = cp.w.WaterState(soil, d["qsintveg"][0, 13], d["evap_bare_lim"][0], pack.ae_ns[0])
    fast = cp.Fast(water, heat, surf, d["temp_sol"][0], d["qsurf"][0], d["rstruct"][0, 13], d["humrel"][0, 13])
    plant = Plant(
        slow["lai"][0, 13],
        slow["veget"][0, 13],
        controls.assim_param[0, 13, 0],
        controls.temp_growth[0],
        controls.height[0, 13],
    )
    return Inlet(fast, h["mcl"][0, :, 3], pack, plant, controls.control_inudate[0])


def native_hook(selected, collected, original, captured, *, annual_start=False):
    """Observe the actual binding. Require the archived block hashes and values independently."""

    def save(clock, pre, extra):
        k = int(clock)
        verify(k not in collected, "duplicate full clock")
        collected[k] = jax.tree.map(lambda x: np.array(x, copy=True), (pre, extra))

    def read(*args, **kw):
        controls = kw.get("compiled_diffuco_day_inputs")
        if controls is None:
            controls = driver._compiled_diffuco_day_inputs(kw["diffuco_day_static_cache"])
        name = "_runtime_next_state_from_components"
        call = getattr(driver, name)
        row = {}

        def tap(**fields):
            hyd = fields["hydrol_module"]
            h = hyd.module_inputs
            s = hyd.module.split
            en = fields["enerbil_local"]
            tile = hyd.module.soil.tile_results[3]
            if annual_start:
                row["initialized_roots"] = hyd.diagnostic_inputs["nroot"][0, 13]
            row.update(
                wet=h["vevapwet"][0, 13],
                bare=h["vevapnu"][0],
                transpir=h["transpir"][0, 13],
                rootsink=s.rootsink[0, :, 3],
                ground=s.precisol_ns[0, 3],
                bare_charge=s.ae_ns[0, 3],
                melt=h["tot_melt"][0],
                soilflx_in=en.payload["soilflx"][0],
                soilcap_in=en.payload["soilcap"][0],
                netrad=en.step.flux.netrad[0],
                sensible=en.step.flux.fluxsens[0],
                latent_flux=en.step.flux.fluxlat[0],
                top=tile.surface.flux_top[0],
                bin=tile.coef_after_infilt.bin_i[0],
                tri=tile.solve.mcl_after_tridiag[0],
                after_infiltration=tile.infilt.mc[0],
                under=tile.solve.under_mcr.is_under_mcr[0],
                emissivity=en.payload["emis"],
                qsintmax=controls.qsintmax[0, 13],
            )
            return call(**fields)

        with patch.object(driver, name, tap):
            result = original(*args, **kw)
        packet = result.next_state
        pre = native_inlet(
            kw["previous_state"], controls, row.pop("emissivity"), roots=row.pop("initialized_roots", None)
        )
        clock = (
            packet.source_clock_runtime.last_applied_istp if kw.get("source_clock") is None else kw["source_clock"].istp
        )
        fields = packet.fields_by_component
        d = fields["diffuco_previous_step_state"]
        row.update(
            limit=d["evap_bare_lim"][0],
            store=d["qsintveg"][0, 13],
            grid_ae=fields["hydrol_previous_step_state"]["ae_ns"][0, 3],
            gsmean=d["gsmean"][0, 13],
        )

        def keep():
            jax.debug.callback(save, clock, pre, row, ordered=True)

        jax.lax.cond(jnp.any(clock == jnp.asarray(selected)), keep, lambda: None)
        return result

    return CAPTURE(read, captured)


def arrays(items):
    return jax.tree.map(lambda *xs: np.stack(xs), *items)


def full_trace(ctx, days, m, old, base, work, year, previous, count, selected):
    native_cycle.release()
    archive = records.load(base, old, "native-" + str(year))
    watch = old[str(year)]["watch"]
    local = m.setdefault(str(year), {})["full"] = {}
    p, state, one, _, initial = windows.first(ctx, year, previous, m, work, watch=False)
    local.update(initial=initial, first=digest_state(state))
    print("full", year, "first", local["first"], flush=True)
    native_cycle.release()
    traces = {}
    with patch.object(native_capture, "hook", partial(native_hook, selected, traces)):
        later, rows, end = native_capture.after_first(
            ctx.config_path,
            p,
            state,
            year,
            m["january"][year - 1961],
            days,
            local,
            observe=True,
            count=count,
            block=28,
            explicit=True,
        )
    offset = (year - 1961) * 17520
    expected = ["initial", "first"] + [str(offset + 48 * (i + 1)) for i in range(28, count + 1, 28)]
    local["block_changes"] = [k for k in expected if local[k] != watch[k]]
    local["daily"] = multisoil_control.delta({"days": archive["days"][: count + 1]}, {"days": np.vstack([one, later])})
    obs = native_capture.stack(rows)
    np.testing.assert_array_equal(obs["clock"], offset + 49 + np.arange(count * 48))
    verify(sorted(traces) == selected.tolist(), "missing native inlet")
    ref = {}
    for key, name in (
        ("moisture", "step_mc"),
        ("roots", "step_roots"),
        ("shumdiag", "shumdiag"),
        ("stempdiag", "stempdiag"),
        ("surface", "surface"),
        ("soilcap", "soilcap"),
        ("soilflx", "soilflx"),
        ("temperature", "temperature"),
        ("liquid", "liquid"),
        ("gpp", "gpp"),
        ("growth", "growth"),
        ("exit_qsurf", "exit_qsurf"),
        ("exit_humrel", "exit_humrel"),
        ("us", "us"),
        ("pcapa_en", "pcapa_en"),
        ("snowdz", "snowdz"),
    ):
        ref[key] = archive[name].reshape(17520, *obs[key].shape[1:])[48 : 48 * (count + 1)]
    local["prior"] = multisoil_control.delta(ref, {k: obs[k] for k in ref})
    pre, extra = arrays([traces[int(k)] for k in selected])
    ix = selected - offset - 49
    extra.update(
        {k: obs["moisture" if k == "mc" else k][ix] for k in (*DETAIL, "exit_qsurf", "exit_humrel") if k not in extra}
    )
    previous = driver.previous_packet_from_fast_state(end)
    local["end"] = digest_state(previous)
    verify(local["end"] == local[expected[-1]], "native endpoint")
    print(
        "full",
        year,
        local["block_changes"],
        local["prior"]["bits_different"],
        local["daily"]["bits_different"],
        flush=True,
    )
    return previous, pre, extra


def compact_trace(site, start, days, anchor, base, m, year, count, selected):
    """Recover only the Compact arm's own first-day or its observed December."""
    native_cycle.release()
    log = m[str(year)]["compact"] = {}
    origin = activity.origin(site, start["column"])
    offset = 365 * (year - 1961)
    cut = (
        alignment.by_stage(records.load(base, anchor, "first"), "day")
        if not offset
        else records.load(base, anchor, "obs-1961")
    )
    lo = offset or 1
    hi = offset + count + 1
    state = activity.restore(cut, lo * 48, origin)
    log["initial"] = records.tree_signature(cut)
    chunk = annual.frame(days, lo, hi)
    fn = partial(phase_scan.integrate, observe=True, labels=True, snapshots=True)
    a = jax.device_put((site, state, start["params"], chunk))
    run, log["build"] = compact_run.compile_checked(physical.bind2(fn) if int(site.heat.njsc[0]) == 2 else fn, *a)
    (end, out), log["calls"] = compact_run.execute(run, *a)
    daily, _, _, x, _ = jax.device_get(out)
    snap = x["snapshot"]
    mother = records.load(base, anchor, "mother")
    side = records.load(base, anchor, "side")
    ref = {"obs": mother["obs"][lo:hi], **{k: side[k][lo:hi] for k in events.SIDE}}
    for k in ("shumdiag", "stempdiag", "gpp", "temp_sol", "gsmean", "transpir", "wet", "bare", "growth"):
        ref[k] = mother[k][lo:hi]
    log["prior"] = multisoil_control.delta(ref, {k: daily.obs if k == "obs" else x[k] for k in ref})
    if count == 364:
        before = {k: v[year - 1961] for k, v in records.load(base, anchor, "dec").items()}
        log["end"] = multisoil_control.delta(before, pkg.flatten(end))
    print("compact", year, log["prior"]["bits_different"], flush=True)
    i = selected - lo * 48 - 1

    def current(v):
        return v.reshape((-1, *v.shape[2:]))[i]

    def lag(series, first):
        def pick(v, head):
            return np.concatenate((head[None], v.reshape((-1, *v.shape[2:]))))[i]

        return jax.tree.map(pick, series, first)

    pre = Inlet(
        lag(snap["fast"], state.column.fast),
        lag(x["liquid"], state.liquid),
        lag(snap["pack"], state.pack),
        Plant(*(current(getattr(snap["plant"], k)) for k in Plant._fields)),
        current(snap["inundation"]),
    )
    live = {k: current(x[k]) for k in (*DETAIL, "exit_humrel", "exit_qsurf", "gsmean")}
    live.update(
        limit=current(snap["fast"].soil.limit), store=current(snap["fast"].soil.store), grid_ae=current(x["ae_next"])
    )
    return pre, live


def single(site, inputs):
    """No carry between rows. The additional probes are pure reads of HYDROL."""
    from jax_orchidee.sechiba import hydrol

    tile = hydrol.hydrol_soil_tile_explicit_step

    def call(_, x):
        row, air, snowfall = x
        saved = {}

        def take(**kw):
            result = tile(**kw)
            saved.update(
                top=result.surface.flux_top[0],
                bin=result.coef_after_infilt.bin_i[0],
                tri=result.solve.mcl_after_tridiag[0],
                after_infiltration=result.infilt.mc[0],
                under=result.solve.under_mcr.is_under_mcr[0],
            )
            return result

        with patch.object(hydrol, "hydrol_soil_tile_explicit_step", take):
            (out, _, pack), (_, _, _, _, detail) = phase_scan.interval(
                site, row.plant, row.inundation, row[:3], air, observe=True, snowfall=snowfall
            )
        saved.update(
            **{k: detail[k] for k in (*DETAIL, "gsmean")},
            exit_humrel=out.humrel,
            exit_qsurf=out.qsurf,
            limit=out.soil.limit,
            store=out.soil.store,
            grid_ae=pack.ae_ns[0],
            qsintmax=site.water.interception_capacity * row.plant.veget * row.plant.lai,
        )
        return None, saved

    return jax.lax.scan(call, None, inputs)[1]


def variants(x, y):
    """All perturbations replace a single field or a named coupled group at one instant."""
    # x = native. y = Compact. The two actual paths continue independently.
    yield "native", x
    yield "compact", y
    a, b = x.fast, y.fast
    for k in ("ground_temperature", "qsurf", "humrel", "surface", "rstruct", "thermal"):
        yield k, x._replace(fast=a._replace(**{k: getattr(b, k)}))
    for k in ("soilflx", "soilcap", "cgrnd_snow", "dgrnd_snow"):
        yield k, x._replace(fast=a._replace(thermal=a.thermal._replace(**{k: getattr(b.thermal, k)})))
    for k in ("store", "limit"):
        yield k, x._replace(fast=a._replace(soil=a.soil._replace(**{k: getattr(b.soil, k)})))
    yield "moisture", x._replace(liquid=y.liquid, fast=a._replace(soil=a.soil._replace(soil=b.soil.soil)))
    yield "plant", x._replace(plant=y.plant, inundation=y.inundation)
    yield "pack", x._replace(pack=y.pack)
    yield "ae_unused", y._replace(fast=b._replace(soil=b.soil._replace(ae=y.pack.ae_ns[:, 0])))
    yield "limit_reverse", y._replace(fast=b._replace(soil=b.soil._replace(limit=a.soil.limit)))
    yield "store_reverse", y._replace(fast=b._replace(soil=b.soil._replace(store=a.soil.store)))
    yield "skin_reverse", y._replace(fast=b._replace(ground_temperature=a.ground_temperature))


def compare_native(actual, replay, log):
    """Compare 1-based CWRR bin IDs as integers. Keep both original arrays unmodified."""
    sides = []
    for name, raw in (("full", actual), ("one_step", replay)):
        ids = np.asarray(raw["bin"])
        verify(ids.dtype in (np.dtype("int32"), np.dtype("int64")), "integer CWRR bins")
        verify(ids.ndim == 2 and ids.shape[1] == 11 and ((ids >= 1) & (ids <= 50)).all(), "mineral CWRR bins")
        log[name + "_bin_dtype"] = str(ids.dtype)
        sides.append(dict(raw, bin=ids.astype(np.int64, casting="safe", copy=False)))
    return multisoil_control.delta(*sides)


def paired(folder, site, days, m, year, selected, full, actual, own, live):
    native_cycle.release()
    clock = selected - 1
    atmosphere = jax.tree.map(lambda v: v.reshape(-1)[clock], days.air)
    snow_input = days.precip_snow.reshape(-1)[clock]
    expected = pkg.flatten(full)
    observed = pkg.flatten(own)
    log = m[str(year)]["same"] = {}
    log["independent_inlets"] = multisoil_control.delta(expected, observed)

    def args(data):
        return jax.device_put((site, (data, atmosphere, snow_input)))

    fn = physical.bind2(single) if int(site.heat.njsc[0]) == 2 else single
    run, log["build"] = compact_run.compile_checked(fn, *args(full))

    def again(row):
        out, cost = compact_run.execute(run, *args(row))
        log.setdefault("cpu_s", []).append(cost["cpu_s"])
        return jax.device_get(out)

    output = {}
    for name, pre in variants(full, own):
        output[name] = again(pre)
    log["repeat"] = {
        k: multisoil_control.delta(output[k], again(row)) for k, row in (("native", full), ("compact", own))
    }
    log["unused"] = multisoil_control.delta(output["compact"], output["ae_unused"])
    log["same"] = compare_native(actual, output["native"], log)
    log["self"] = multisoil_control.delta(live, {k: output["compact"][k] for k in live})
    verify(all(not v["bits_different"] for v in (*log["repeat"].values(), log["unused"])), "nonrepeatable one step")
    fields = pkg.flatten(dict(clock=selected, own=own, live=live, replay=output, air=atmosphere, snow=snow_input))
    records.save(folder, m, "paired-" + str(year), fields)
    print("paired", year, len(clock), log["same"]["max_abs"], log["self"]["max_abs"], flush=True)


def experiment(folder, key, m, work, sample):
    site, pin = windows.SOURCES[key]
    base = confirm.BASE / "probes-01/train" / site
    other = confirm.BASE / "window-01" / key
    cm = records.data(base / "run.json", pin)
    old = records.data(other / "run.json", NATIVE[key])
    verify(
        old["code"] == REF
        and old["job"] == "17788649"
        and old["ctrl_exact"]
        and old["compact_trial"] == pin
        and cm["input"]["role"] == "train"
        and cm["witness"]["unchanged"]
        and not old["release"],
        "prior comparison",
    )
    m.update(key=key, compact=pin, native=NATIVE[key])
    with forcing.bind(key, work, m["input"], years=2) as (start, days, ctx):
        m["january"] = start["january"]
        confirm.anchor(key, m)
        verify(json.loads(records.encode(m["input"])) == old["input"], "native deck or met")
        current, _ = matched.control_sites(start)
        physical.check_texture(current, int(current.heat.njsc[0]))
        prev = None
        for year, count in (
            [(1961, 28)] if sample else ([(1961, 364), (1962, 112)] if key == "leaf221" else [(1961, 140)])
        ):
            selected = times(key, year, count)
            print("selection", key, year, len(selected), selected[0], selected[-1], flush=True)
            prev, full, actual = full_trace(ctx, days, m, old, other, work, year, prev, count, selected)
            records.save(folder, m, "full-" + str(year), pkg.flatten(dict(clock=selected, full=full, actual=actual)))
            own, live = compact_trace(current, start, days, cm, base, m, year, count, selected)
            paired(folder, current, days, m, year, selected, full, actual, own, live)
            gc.collect()


def read(folder, key, sample):
    token = (folder / "receipt").read_text().strip()
    m = records.data(folder / "run.json", token)
    verify(
        m["code"] == EXEC
        and m["script"] == sha(Path(__file__).read_bytes())
        and m["key"] == key
        and m["sample"] == sample
        and not m["release"]
        and m["finished"],
        "diagnostic result",
    )
    for name in m["files"]:
        z = records.load(folder, m, name)
        year = int(name[-4:])
        selected = times(key, year, 28 if sample else 364)
        np.testing.assert_array_equal(z["clock"], selected)
        trial = m[str(year)]
        print(
            "read",
            name,
            len(selected),
            trial["full"]["block_changes"],
            trial["full"]["prior"]["bits_different"],
            trial["compact"]["prior"]["bits_different"],
            flush=True,
        )
        if sample:
            verify(
                not trial["full"]["block_changes"]
                and not trial["full"]["prior"]["bits_different"]
                and not trial["full"]["daily"]["bits_different"]
                and not trial["compact"]["prior"]["bits_different"],
                "pilot observer change",
            )
    print("receipt", key, token, flush=True)


def main(label, mode):
    import resource

    sample = label.startswith("diag-")
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    job = os.environ.get("SLURM_JOB_ID")
    host = platform.node().split(".")[0]
    verify(
        re.fullmatch("(diag|thermal)-[0-9]{2}", label)
        and len(os.sched_getaffinity(0)) == 1
        and HOME.resolve(strict=True) == HOME
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu",
        "identity",
    )
    if sample:
        verify(re.fullmatch("ibtest0[1-4]", host) and not job and not rank, "test node")
    else:
        verify(
            job
            and job.isdecimal()
            and rank in (0, 1)
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_NTASKS"] == "2",
            "shared CPU only",
        )
    key = ("leaf221", "snow329")[rank]
    folder = HOME / label / key
    verify(folder.parent.resolve(strict=True) == folder.parent and folder.resolve() == folder, "folder")
    if mode == "read":
        return read(folder, key, sample)
    folder.mkdir()
    start = time.monotonic(), time.process_time()
    m = dict(
        code=EXEC,
        script=sha(Path(__file__).read_bytes()),
        sample=sample,
        job=job,
        host=host,
        rank=rank,
        input={},
        finished=False,
        release=False,
        teacher=False,
        files={},
    )
    try:
        m["quota"] = quota.capture(folder, 1080 if sample else 4800, paired=True)
        m["runtime"] = remote.environment()
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            experiment(folder, key, m, Path(tmp), sample)
        m["finished"] = True
    except Exception:
        m["failure"] = traceback.format_exc()
        raise
    finally:
        m.update(
            wall_s=time.monotonic() - start[0],
            cpu_s=time.process_time() - start[1],
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        records.write(folder / "receipt", (records.write(folder / "run.json", records.encode(m)) + "\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("mode", choices=("run", "read"))
    args = cli.parse_args()
    main(args.label, args.mode)
