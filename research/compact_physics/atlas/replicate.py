"""Independent matched half-hours and reciprocal measured-state substitutions. Never advances a station."""

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_prepare as cp
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_scan, transition
from . import inlet, sensor
from .dry_native import SITES, registered

FIELDS = (
    "gpp wet bare transpir ground tile_ae sink rhs tri changed_mc pre_under excess under moisture liquid sm smw roots us exit_humrel growth surface exit_qsurf runoff bottom"
).split()


def unpack(x, ae):
    def read(kind, prefix):
        return kind(**{k: x[prefix + k] for k in kind._fields})

    plant = read(inlet.Canopy, "plant_")
    soil = cp.Soil(x["old_mc"], x["old_roots"], x["old_us"])
    water = cp.w.WaterState(soil, x["old_store"], x["old_limit"], ae)
    fast = cp.Fast(
        water,
        read(cp.t.CompactHeatState, "thermal_"),
        read(cp.s.CompactSurfaceState, "surface_"),
        x["old_ground"],
        x["qsurf"],
        x["old_rstruct"],
        x["humrel"],
    )
    return plant, x["old_inundation"], fast, x["old_liquid"]


def carry_checks(x):
    for before, after in (
        ("old_mc", "moisture"),
        ("old_liquid", "liquid"),
        ("old_roots", "roots"),
        ("old_us", "us"),
        ("humrel", "exit_humrel"),
        ("qsurf", "exit_qsurf"),
    ):
        np.testing.assert_array_equal(x[before][1:], x[after][:-1], err_msg=before)
    np.testing.assert_array_equal(x["under"], x["excess"] > 1e-8)
    np.testing.assert_array_equal(x["frozen"], 0)
    np.testing.assert_array_equal(x["snow"], 0)


def inputs(case, year, full, unified):
    """Recover the actual tile AE from its previous write, including across midnight."""
    for x in (full, unified):
        carry_checks(x)
    np.testing.assert_array_equal(full["clock"], unified["clock"])
    a, b, _ = registered(case.site, year, full["clock"][0], full["clock"][-1])
    start, days = case.inputs(2010)
    site = start["site"]
    sl = slice((year - 1961) * 365 + a - 1, (year - 1961) * 365 + b)
    np.testing.assert_array_equal(days.end_clock[sl], full["clock"][47::48])
    air = jax.tree.map(lambda v: np.asarray(v[sl]).reshape(-1), days.air)
    np.testing.assert_array_equal(air.temp_air, full["temp_air"])
    np.testing.assert_array_equal(air.precip_rain, full["rain"])
    np.testing.assert_array_equal(full["old_grid"], full["old_ae"])
    np.testing.assert_array_equal(unified["old_ae"][1:], unified["tile_ae"][:-1])
    np.testing.assert_array_equal(full["cover"], 1)
    np.testing.assert_allclose(full["salt"], float(site.salt), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(full["weight"], 1 - full["plant_veget"], atol=1e-14, rtol=1e-14)
    expected = full["tile_ae"][:-1] * full["weight"][:-1]
    np.testing.assert_allclose(full["old_grid"][1:], expected, atol=1e-14, rtol=1e-14)
    for k in ("force_change", "extra_water", "infiltration", "extracold", "rain_salvage"):
        np.testing.assert_array_equal(full[k], 0, err_msg=k)
    return site, air


def count(mask, t):
    active = np.asarray(mask).reshape(len(t), -1).any(axis=1)
    return dict(steps=int(active.sum()), first=int(t[active][0]) if active.any() else None)


def compare(a, b, t):
    """Include absolute errors and exact event mismatches separately."""
    result = {}
    for k in a:
        d = abs(a[k].astype(float) - b[k])
        result[k] = dict(peak=float(d.max()), above=count(d > 1e-8, t), changed=count(d > 0, t))
    for k, h in (
        ("roots", 0),
        ("us", 0),
        ("sink", 0),
        ("exit_humrel", 1e-8),
        ("exit_limit", 1e-8),
        ("gpp", 0),
        ("next_gpp", 0),
    ):
        if k in a:
            result[k]["gate"] = count((a[k] > h) != (b[k] > h), t)
            if "gpp" in k:
                result[k]["zero"] = count((a[k] == 0) != (b[k] == 0), t)
    if "sm" in a:
        result["surplus_gate"] = count((a["sm"] > a["smw"]) != (b["sm"] > b["smw"]), t)
    return result


def select(tree, sl):
    return jax.tree.map(lambda v: v[sl], tree)


def independent(site, inlets, following):
    """Each callback receives two measured inlets. No output is passed to the next row."""
    instrument = inlet.compact(phase_scan.interval)

    def one(row):
        before, after = row
        plant, flood, fast, liq, air = before
        (end, _), (_, _, _, _, d) = instrument(site, plant, flood, (fast, liq), air, observe=True)
        nxt, level, base, _, met = after
        # Change only the DIFFUCO supply on the real following clock. This is not a restarted day.
        _, x, _ = model.exchange_step(site, nxt, base._replace(humrel=d["exit_humrel"]), met, level)
        d["moisture"] = d["mc"]
        return dict(
            **{k: d[k] for k in FIELDS},
            exit_limit=end.soil.limit,
            exit_store=end.soil.store,
            exit_rstruct=end.rstruct,
            active=d["active"],
            next_active=x.assimilate,
            next_gpp=x.gpp,
        )

    return jax.lax.map(one, (inlets, following))


def replace_water(before, other, key):
    """Substitute matched physical coordinates, never a synthetic epsilon."""
    plant, flood, fast, liquid, air = before
    soil = fast.soil
    old = soil.soil
    alt = other[2]
    if key == "profile":
        liquid = other[3]
        old = old._replace(mc=alt.soil.soil.mc)
    elif key == "roots":
        old = old._replace(roots=alt.soil.soil.roots)
    elif key == "supply":
        old = old._replace(us=alt.soil.soil.us)
        fast = fast._replace(humrel=alt.humrel)
    elif key == "ae":
        soil = soil._replace(ae=alt.soil.ae)
    elif key == "limit":
        soil = soil._replace(limit=alt.soil.limit)
    else:
        raise ValueError(key)
    return plant, flood, fast._replace(soil=soil._replace(soil=old)), liquid, air


def smooth(site, pre, mc, liquid, weights, under):
    """Two disconnected probes at exact recorded boundaries of the source functions."""

    def one(row):
        original, total, fluid, old, flag = row
        corr = hy.hydrol_soil_smooth_under_mcr(
            mc=original,
            mcr=jnp.array([hy.USDA_MCR[1]]),
            dz_mm=site.water.dz,
            zmaxh_m=2.0,
            mask_soiltile=jnp.ones(1),
            soil_tile_index=4,
        )
        diag, _, _ = transition.diagnostics(site, total, fluid, old, flag)
        return dict(
            moisture=corr.mc[0],
            under=corr.is_under_mcr[0],
            excess=corr.excess_top[0],
            roots=diag.nroot[0, 1],
            us=diag.us[0, 1],
            exit_humrel=diag.humrelv[0, 1],
        )

    return jax.lax.map(one, (pre, mc, liquid, weights, under))


def measured_flux(site, fast, liquid, flux):
    """HYDROL only, with measured native surface fluxes and the actual entering states."""

    def one(row):
        before, fluid, met = row
        water, liq, _, supply, growth, _, _, _, _, _ = transition.solve(site, before, fluid, met)
        return dict(
            moisture=water.soil.mc,
            liquid=liq,
            roots=water.soil.roots,
            us=water.soil.us,
            exit_humrel=supply,
            growth=growth,
            tile_ae=water.ae,
            exit_limit=water.limit,
            exit_store=water.store,
        )

    return jax.lax.map(one, (fast, liquid, flux))


def active(site, air, x):
    # diffuco_trans_co2_activity, diffuco.py:2374-2383. OK_LAIDEV is false for PFT14.
    p = site.exchange.parameters
    return (
        (x["plant_lai"] > 0.01)
        & (x["plant_veget"] > 1e-8)
        & (air.swdown > 1e-8)
        & (x["humrel"] > 1e-8)
        & (x["plant_temp_growth"] > float(p["tphoto_min"]))
        & (x["plant_temp_growth"] < float(p["tphoto_max"]))
    )


def run(args, record):
    case, r, full, unified = sensor.read_pair(args, record)
    site, air = inputs(case, r["year"], full, unified)
    clocks = full["clock"][1:-1]
    recorded = {}
    scenes = {}
    after = {}
    sample = dict(clock=clocks)
    focus = slice(1, -1)
    for name, x in (("full", full), ("compact", unified)):
        mask = active(site, air, x)
        np.testing.assert_array_equal(x["gpp"][~mask], 0)
        if name == "compact":
            np.testing.assert_array_equal(mask, x["active"])
        out = recorded[name] = {k: x[k][focus] for k in FIELDS}
        # These are the actual next-step reads, before the next surface exchange.
        out.update({"exit_" + k: x["old_" + k][2:] for k in ("limit", "store", "rstruct")})
        out.update(active=mask[focus], next_active=mask[2:], next_gpp=x["gpp"][2:])
        # Index zero is not an inlet for any replay. It supplies the previous tile evaporation.
        ae = np.asarray(x["old_ae"]).copy()
        ae[1:] = x["tile_ae"][:-1]
        all_rows = (*unpack(x, ae), air)
        scenes[name] = select(all_rows, focus)
        after[name] = select(all_rows, slice(2, None))
        sample.update({name + "_" + k: v for k, v in out.items()})
    record.update(
        site=case.site,
        identity=case.identity,
        year=r["year"],
        window=args.candidate,
        diagnostic=True,
        usable_for_restart=False,
        clocks=[int(clocks[0]), int(clocks[-1])],
        steps=len(clocks),
        evolved=compare(recorded["full"], recorded["compact"], clocks),
        modes={},
    )
    record["projection"] = dict(
        max_ae=float(abs(full["old_grid"][1:] - full["weight"][:-1] * full["tile_ae"][:-1]).max()),
        old_ae_gate=count((full["old_grid"][focus] > 1e-8) != (full["tile_ae"][:-2] > 1e-8), clocks),
        max_inactive_mc=float(np.max(abs(np.delete(full["tile_mc"], 3, axis=2)))),
        max_inactive_liquid=float(np.max(abs(np.delete(full["tile_liquid"], 3, axis=2)))),
        root_before_tile=compare(dict(roots=full["old_roots"]), dict(roots=full["before_active"]), full["clock"]),
        root_after_tile=compare(dict(roots=full["after_active"]), dict(roots=full["roots"]), full["clock"]),
        root_carry=float(np.max(abs(full["old_roots"] - full["input_root"]))),
        beta=float(np.max(abs(full["old_limit"] - full["old_beta"]))),
        supply=float(np.max(abs(full["humrel"] - full["old_supply"]))),
        aggregate=float(np.max(abs(full["old_aggregate"] - full["old_grid"]))),
        capacity=float(
            np.max(
                abs(
                    full["capacity"] - float(site.water.interception_capacity) * full["plant_veget"] * full["plant_lai"]
                )
            )
        ),
        height=float(np.max(abs(full["plant_height"] - full["tree_height"]))),
    )
    values = jax.device_put((site, scenes["full"], after["full"]))
    exe, record["build"] = compact_run.compile_checked(physical.bind2(independent), *values)
    for name, opposite, x in (("full", "compact", full), ("compact", "full", unified)):
        before = scenes[name]
        base = recorded[name]

        def apply(rows):
            data = jax.device_put((site, rows, after[name]))
            result, _ = compact_run.execute(exe, *data)
            return jax.device_get(result)

        same = apply(before)
        zero = apply(replace_water(before, before, "profile"))
        mode = record["modes"][name] = dict(
            zero=control.delta(same, zero), matched=compare(base, same, clocks), swaps={}
        )
        verify(mode["zero"]["bits_different"] == 0, "identity intervention changed a step")
        sample.update({name + "_same_" + k: v for k, v in same.items()})
        for key in ("profile", "roots", "supply", "ae", "grid", "limit"):
            if key == "grid":
                # Test sensitivity to a raw grid AE representation, including the activation gate.
                grid = (
                    full["old_grid"][focus]
                    if name == "full"
                    else unified["tile_ae"][:-2] * (1 - unified["plant_veget"][:-2])
                )
                alt = select(unpack(x, x["old_ae"]), focus)
                alt = (*alt[:2], alt[2]._replace(soil=alt[2].soil._replace(ae=grid)), alt[3], before[4])
            else:
                alt = replace_water(before, scenes[opposite], key)
            trial = apply(alt)
            mode["swaps"][key] = compare(same, trial, clocks)
            for k in (
                "moisture",
                "exit_limit",
                "tile_ae",
                "excess",
                "under",
                "roots",
                "us",
                "exit_humrel",
                "gpp",
                "sink",
                "next_gpp",
                "next_active",
            ):
                sample[name + "_" + key + "_" + k] = trial[k]
        closure = jax.jit(smooth)(
            site, *[x[k][focus] for k in ("pre_under", "moisture", "liquid", "old_roots", "under")]
        )
        closure = jax.device_get(closure)
        mode["local"] = compare({k: base[k] for k in closure}, closure, clocks)
        sample.update({name + "_local_" + k: v for k, v in closure.items()})
        if name == "full":
            flux = cp.w.WaterExchange(
                *(
                    x[k][focus]
                    for k in ("rain", "wet", "bare", "transpir", "potential", "penman", "plant_veget", "plant_lai")
                )
            )
            vals = jax.device_put((site, before[2], before[3], flux))
            hydro, record["water_build"] = compact_run.compile_checked(physical.bind2(measured_flux), *vals)
            h = jax.device_get(compact_run.execute(hydro, *vals)[0])
            mode["water"] = compare({k: base[k] for k in h}, h, clocks)
            sample.update({name + "_water_" + k: v for k, v in h.items()})
        print(
            name,
            "same",
            *[mode["matched"][k]["peak"] for k in ("moisture", "roots", "exit_humrel", "next_gpp")],
            "profile",
            mode["swaps"]["profile"]["next_gpp"]["peak"],
            flush=True,
        )
    record["replicas"] = store.saved(args.output / "probes.npz", sample)
    case.db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=SITES, candidate=True)
