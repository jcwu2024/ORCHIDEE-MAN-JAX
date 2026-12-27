"""Replay an isolated midnight-to-midnight transition, retaining live physical decisions."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol
from research.monthly_coarse_graining import carbon_pilot, compact_run
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import experiment, native_check, phase_long, phase_scan, transition


def observe_interval(original):
    """Intercept the unmodified tile outputs inside the half-hour scan during tracing."""
    tile = hydrol.hydrol_soil_tile_explicit_step

    def wrapper(*args, **kwargs):
        calls = []

        def measured(**values):
            result = tile(**values)
            calls.append(result)
            return result

        with patch.object(hydrol, "hydrol_soil_tile_explicit_step", measured):
            state, out = original(*args, **kwargs)
        (result,) = calls
        forcing, ledger, ice, stats, detail = out
        fields = dict(detail)
        for prefix, coeff in (("before", result.coef_before_infilt), ("after", result.coef_after_infilt)):
            for name in ("mc_used", "bin_i", "a", "b", "d", "k"):
                fields[prefix + "_" + name] = getattr(coeff, name)[0]
        fields.update(flux_top=result.surface.flux_top[0], flux_infilt=result.surface.flux_infilt[0])
        return state, (forcing, ledger, ice, stats, fields)

    return wrapper


def observed(site, state, params, day):
    """Carbon masks use the actual day inputs and outputs, with no value overriding."""
    calls = []
    original = carbon_pilot.day

    def carbon(start, forcing, p):
        out = original(start, forcing, p)
        calls.append((start, forcing, out[1]))
        return out

    with (
        patch.object(phase_scan, "interval", observe_interval(phase_scan.interval)),
        patch.object(carbon_pilot, "day", carbon),
    ):
        _, (daily, _, _, detail, _) = phase_scan.advance(site, state, params, day, observe=True)
    ((start, inputs, budget),) = calls
    gpp = inputs[0]
    c = daily.carbon
    masks = dict(
        gpp_zero=gpp == 0,
        clipped_maintenance=~c.maintenance_uncut,
        maintenance_cap=inputs[1:13].sum() >= 0.8 * gpp,
        positive=budget.allocation > 0,
        negative=budget.allocation < 0,
        credited=budget.credit > 0,
        water=c.limit_w < c.limit_n,
        water_bound=(c.limit_w == 0.1) | (c.limit_w == 1.0),
        nitrogen_bound=(c.limit_n == 0.1) | (c.limit_n == 1.0),
        canopy_cut=state.column.plant.lai > 12,
        live_roots=detail["roots"] > 0,
        active=detail["active"],
        hydro=detail["entering"] > 0,
        phase=detail["thermal_ice"] > 0,
    )
    detail.update(
        available=c.available_carbon,
        resource=c.resource,
        allocation=budget.allocation,
        credit=budget.credit,
        leaf_age=start[13:17],
        lai=state.column.plant.lai,
        vcmax=state.column.plant.vcmax,
    )
    return daily.obs, (masks, detail)


def step(z, v, site, state, params, air, direction):
    def shifted(x, dx):
        return x + z * dx if jnp.issubdtype(x.dtype, jnp.floating) else x

    inlet = jax.tree.map(shifted, state, direction)
    return observed(site, inlet, params * (1 + z * v), air)


def tangent(v, *args):
    return jax.jvp(lambda z: step(z, v, *args), (jnp.asarray(0.0),), (jnp.asarray(1.0),), has_aux=True)


def fields(data, day):
    return {k.removeprefix("states."): v[day - 2] for k, v in data.items() if k.startswith("states.")}


def packet(data, day):
    verify(2 <= day <= 730, "midnight-to-midnight only")
    return phase_long.restore(fields(data, day), 48 * (day - 1))


def direction(data, base, day):
    template = fields(base, day)
    deriv = fields(data, day)
    verify(set(deriv) == {k for k, v in template.items() if v.dtype.kind == "f"}, "missing real tangent")
    # Discrete leaves are ignored by shifted. Keep their original shape for the pytree.
    return transition.Phase(**pkg.rebuild({k: deriv.get(k, np.zeros_like(v)) for k, v in template.items()}))


def changes(base, other):
    keys = [k for k, v in base.items() if v.dtype.kind in "biu"]
    return {k: (np.argwhere(base[k] != other[k]) + 1).tolist() for k in keys if np.any(base[k] != other[k])}


def targets(sweep, axis):
    """The day of the largest early error and the first visibly separated days in each original sweep."""
    pick = {15, 28} if axis != "VCMAX25" else {28}
    for probe in sweep["axes"][axis]["probes"][:2]:
        if probe["first_daily_miss"]:
            pick.add(probe["first_daily_miss"][0])
        pick.update(d for d in probe["first_daily_over"][:3] if d)
    return sorted(d for d in pick if 2 <= d <= 730 and d != 366)


def run(args, record):
    """No interval from an edited inlet is propagated to any production trajectory."""
    protocol, row, _, start, met = ec.prepare(args, record)
    folder, trace = native_check.linked(args, args.candidate)
    _, sweep = native_check.linked(args, trace["sweep"])
    verify(trace["files"] == sweep["files"] == row["files"] and trace["site"] == args.case, "wrong scenario")
    invoke = ec.execute(record)
    record.update(
        trace=args.candidate, through=1962, last_clock=35040, probes={}, bounds_order=["left", "right", "central"]
    )

    def load(label):
        return pkg.read_npz(folder / (label + ".npz"), trace["files_by_call"][label])

    base = load("base")
    for axis in row["focus"]:
        deriv, prim = load(axis), load(axis + "-primal")
        v = np.eye(4)[compact_run.PARAMS.index(axis)]
        actual = {h: [load(f"{axis}-{h:g}-" + k) for k in ("minus", "plus")] for h in protocol["original_h"]}
        for d in targets(sweep, axis):
            key = axis + "-" + str(d)
            info = record["probes"][key] = dict(day=d, end_clock=48 * d, axis=axis, control={}, modes={})
            prior = packet(base, d)
            day = jax.tree.map(lambda a: a[d - 1], met)
            dx = direction(deriv, base, d)
            empty = jax.tree.map(np.zeros_like, dx)

            def call(z, state, tan, label):
                values = ec.device(v, start["site"], state, start["params"], day, tan)
                if z is None:
                    obs, jvp, _ = invoke("tangent", tangent, key + " " + label, *values)
                    return np.asarray(obs), np.asarray(jvp)
                obs, (masks, detail) = invoke("step", step, key + " " + label, jax.device_put(np.float64(z)), *values)
                return np.asarray(obs), pkg.flatten(dict(masks=masks, detail=detail))

            nominal, meta = call(0.0, prior, empty, "base")
            samples = {"base": meta}

            def compare(label, obs, source):
                expected = source["daily.obs"][d - 1]
                info["control"][label] = ec.zero(obs, expected)
                np.testing.assert_allclose(obs, expected, atol=2e-9, rtol=1e-10)

            compare("base", nominal, base)
            real = dict(base)
            real.update(prim)
            primal, propagated = call(None, packet(real, d), dx, "chain")
            compare("continuous_primal", primal, prim)
            compare("continuous_jvp", propagated, deriv)
            for mode in ("fixed", "linear", "trajectory"):
                variation = empty if mode == "fixed" else dx
                q0, jvp = call(None, prior, variation, mode) if mode != "trajectory" else (primal, propagated)
                out = info["modes"][mode] = dict(jvp=jvp.tolist(), primal_delta=ec.zero(q0, nominal), steps=[])
                for h in protocol["original_h"] + ([] if mode == "trajectory" else protocol["extra_h"]):
                    values = []
                    switches = []
                    for i, s in enumerate((-1, 1)):
                        label = f"{mode}_{h:g}_{i}"
                        if mode == "trajectory":
                            source = actual[h][i]
                            obs, fields = call(s * h, packet(source, d), empty, label)
                            compare(label, obs, source)
                            samples[label] = fields
                        else:
                            obs, fields = call(s * h, prior, variation, label)
                        values.append(obs)
                        switches.append(changes(meta, fields))
                    fds = np.stack(ec.differences(values[0], nominal, values[1], h))
                    out["steps"].append(
                        dict(h=h, values=fds.tolist(), scaled=ec.gap(jvp, fds[-1]).tolist(), changes=switches)
                    )
            info["file"] = store.saved(
                args.output / (key + ".npz"),
                {name + "." + k: v for name, item in samples.items() for k, v in item.items()},
            )
            print(key, "control", max(m["max_abs"] for m in info["control"].values()), flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES, candidate=True)
