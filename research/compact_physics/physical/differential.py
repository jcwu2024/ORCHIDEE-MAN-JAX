"""Separated counterfactuals at HYDROL write, DIFFUCO read and STOMATE debit.

Each intervention is discarded at once. Neither annual trajectory receives
values from the other one. See inlets.py for the uninterrupted controls.
"""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, multisoil_control
from research.monthly_coarse_graining.delivery_capture import verify

from .. import decline, native_cycle, transition
from ..renewal import records
from ..source_water import thermal

VARIANTS = thermal.variants


def variants(a, b):
    for k, x in VARIANTS(a, b):
        if k in (
            "native",
            "compact",
            "humrel",
            "limit",
            "store",
            "thermal",
            "ground_temperature",
            "qsurf",
            "ae_unused",
            "moisture",
            "plant",
            "pack",
            "limit_reverse",
            "skin_reverse",
        ):
            yield k, x
    yield "humrel_reverse", b._replace(fast=b.fast._replace(humrel=a.fast.humrel))
    yield "moisture_reverse", a_reverse(a, b)
    yield "plant_reverse", b._replace(plant=a.plant, inundation=a.inundation)
    for target, donor, suffix in ((a, b, ""), (b, a, "_reverse")):
        t, d = target.fast.soil, donor.fast.soil
        for name in ("mc", "roots", "us"):
            value = t.soil._replace(**{name: getattr(d.soil, name)})
            changed = target._replace(fast=target.fast._replace(soil=t._replace(soil=value)))
            if name == "mc":
                changed = changed._replace(liquid=donor.liquid)
            yield "profile_" + name + suffix, changed


def a_reverse(a, b):
    return b._replace(liquid=a.liquid, fast=b.fast._replace(soil=b.fast.soil._replace(soil=a.fast.soil.soil)))


def layer(site, inputs):
    """hydrol_soil, lines 6558–6722. Roots refer to pre-normalization input."""

    def one(_, values):
        water, liquid, roots, under = values
        h, shum, _ = transition.diagnostics(site, water, liquid, roots, under)
        return None, dict(
            roots=h.nroot[0, 1], us=h.us[0, 1], exit_humrel=h.humrelv[0, 1], growth=h.vegstressv[0, 1], shumdiag=shum
        )

    return jax.lax.scan(one, None, inputs)[1]


def debit(params, geometry, inputs):
    """Only the day's 48 measured GPP values are exchanged. No canopy state transplant."""

    def one(_, values):
        state, forcing = values
        _, _, _, _, _, aa, rr, _ = carbon.fold(forcing, params[1], geometry.root_weights)
        cost = carbon.maintenance_parts(state.carbon[:12], aa, rr).sum()
        end, c = decline.carbon_step(state, forcing, params, geometry)
        return None, dict(
            obs=jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth)),
            valid=c.valid,
            demand=cost,
            balance=c.balance,
            carbon=end.carbon,
            reserve=state.carbon[7],
        )

    return jax.lax.scan(one, None, inputs)[1]


def measure(log, fn, *args):
    values = jax.device_put(args)
    execute, log["build"] = compact_run.compile_checked(fn, *values)

    def run(*data):
        output, cost = compact_run.execute(execute, *jax.device_put(data))
        log.setdefault("cost", []).append(cost)
        return jax.device_get(output)

    return run


def stress(site, x, y, meta):
    def args(record):
        inlet, observed = record[:2]
        return observed["mc"], observed["liquid"], inlet.fast.soil.soil.roots, observed["under"]

    a, b = args(x), args(y)
    notes = meta["diagnostic"] = {}
    run = measure(notes, layer, site, a)
    results = {}
    for key, ox, base, donor in (("native", x[1], a, b), ("compact", y[1], b, a)):

        def apply(*u):
            return run(site, u)

        self = apply(*base)
        out = {k: ox[k] for k in self}
        notes[key] = multisoil_control.delta(out, self)
        notes[key + "_control"] = multisoil_control.delta(self, apply(*base))
        results[key] = dict(
            measured=self,
            profile=apply(donor[0], donor[1], base[2], base[3]),
            flag=apply(*base[:3], donor[3]),
            roots=apply(*base[:2], donor[2], base[3]),
            profile_flag=apply(donor[0], donor[1], base[2], donor[3]),
        )
    return results


def charges(start, wanted, x, y, meta):
    notes = meta["debit"] = {}
    base = (start["params"], start["site"].geometry)
    run = measure(notes, debit, *base, x[2:4])
    results = {}
    for k, rec, other in (("native", x, y), ("compact", y, x)):
        slow, forcing = rec[2:4]
        live = rec[5][wanted - 1, :6]
        actual = run(*base, (slow, forcing))
        swap = run(*base, (slow, forcing._replace(gpp=other[3].gpp)))
        notes[k] = multisoil_control.delta(dict(obs=live), dict(obs=actual["obs"]))
        notes[k + "_control"] = multisoil_control.delta(actual, run(*base, (slow, forcing)))
        results[k] = dict(measured=actual, swap=swap, inlet=slow, forcing=forcing, day=live)
    return results


def observation(home, meta, year, selected, wanted, arm, data):
    verify(arm in ("native", "compact"), "unknown observer")
    arrival, actual, plant, forcing, record, daily = data
    indices = selected - (year - 1961) * 17520 - 49
    np.testing.assert_array_equal(arrival.fast.humrel, record["humrel"][indices])
    np.testing.assert_array_equal(actual["exit_humrel"], record["exit_humrel"][indices])
    np.testing.assert_array_equal(actual["gpp"], record["gpp"][indices])
    records.save(
        home,
        meta,
        arm,
        pkg.flatten(
            dict(
                clock=selected,
                day=wanted,
                full=arrival,
                actual=actual,
                plant=plant,
                forcing=forcing,
                daily=daily,
            )
        ),
    )


def compare(home, start, days, meta, year, selected, wanted, x, y):
    site = start["site"]
    offset = (year - 1961) * 17520
    verify(np.all(np.diff(selected) > 0) and selected[0] > offset + 48 and selected[-1] <= offset + 17520, "selection")
    meta[str(year)] = {}
    clocks = offset + 49 + np.arange(364 * 48)
    daily = {name: rec[5] for name, rec in (("native", x), ("compact", y))}
    records.save(home, meta, "continuous", pkg.flatten(dict(clock=clocks, native=x[4], compact=y[4], daily=daily)))
    with patch.object(thermal, "variants", variants):
        thermal.paired(home, site, days, meta, year, selected, x[0], x[1], y[0], y[1])
    native_cycle.release()
    result = stress(site, x, y, meta)
    records.save(home, meta, "supply", pkg.flatten(dict(clock=selected, **result)))
    charges_result = charges(start, wanted, x, y, meta)
    records.save(home, meta, "debit", pkg.flatten(dict(day=wanted, **charges_result)))
    for key in ("native", "compact"):
        for j in ("debit", "diagnostic"):
            verify(not meta[j][key + "_control"]["bits_different"], "unrepeatable " + j)
    print("debit", meta["debit"]["native"]["max_abs"], meta["debit"]["compact"]["max_abs"], flush=True)
