"""Resolve daily FD error into entry history, intraday propagation and local step residual.

Every reference exposure is taken from its own autonomous run. No perturbed
trajectory is continued from a substituted state. Local linear maps apply to
directions only, including the independently measured input secants.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import eco_probes, experiment, native_check, phase_scan


class Canopy(NamedTuple):
    lai: object
    vcmax: object
    veget: object
    temp_growth: object
    height: object


def opening(state):
    col = state.column
    plant = Canopy(*(getattr(col.plant, k) for k in Canopy._fields))
    return (col.fast, state.liquid), (plant, col.inundation)


def hop(site, air, fast, cover):
    new, (forcing, *_) = phase_scan.interval(site, *cover, fast, air, observe=False)
    return new, forcing.gpp


def rollout(site, air, initial, cover):
    def step(fast, met):
        new, gpp = hop(site, met, fast, cover)
        return new, (fast, gpp)

    return jax.lax.scan(step, initial, air)


def linear(site, air, path, cover, secants, dcover, propagate):
    """Use either actual interval-specific inlet secants or the propagated day-start tangent."""

    def step(carry, rows):
        met, fast, sampled = rows
        entering = jax.tree.map(lambda x, y: jnp.where(propagate, x, y), carry, sampled)
        (_, primal), (new, gpp) = jax.jvp(lambda x, p: hop(site, met, x, p), (fast, cover), (entering, dcover))
        return new, (entering, gpp, primal, local_view(new))

    return jax.lax.scan(step, jax.tree.map(lambda x: x[0], secants), (air, path, secants))


def measured(series):
    (end, _), ((fast, _), gpp, *_) = series
    return dict(
        gpp=gpp,
        qsurf=jnp.append(fast.qsurf, end.qsurf),
        humrel=jnp.append(fast.humrel, end.humrel),
        surface=jnp.append(fast.ground_temperature, end.ground_temperature),
        mc=jnp.concatenate((fast.soil.soil.mc, end.soil.soil.mc[None])),
    )


def changes(series):
    """Extract the local output tangent at each step. The outgoing vector is not the next prescribed one."""
    _, (_, gpp, _, outgoing) = series
    return dict(gpp=gpp, **outgoing)


def local_view(new):
    fast, _ = new
    return dict(qsurf=fast.qsurf, humrel=fast.humrel, surface=fast.ground_temperature, mc=fast.soil.soil.mc)


def outputs(series):
    # Day rollout includes all incoming packets and the final outgoing one.
    measured_day = measured(series)
    return {k: v if k == "gpp" else v[1:] for k, v in measured_day.items()}


def run(args, record):
    """Targeted half-hour checks on the warm pilot, including the separate table switch."""
    _, row, _, start, met = ec.prepare(args, record)
    folder, trace = native_check.linked(args, args.candidate)
    verify(trace["files"] == row["files"] and trace["site"] == args.case, "link")
    invoke = ec.execute(record)
    record.update(trace=args.candidate, checks={}, through=1962, first_clock=193, last_clock=390 * 48)

    def read(name):
        return pkg.read_npz(folder / (name + ".npz"), trace["files_by_call"][name])

    base = read("base")
    site = start["site"]
    for axis, days in (("ALLOC_MIN", (5, 15, 22)), ("RESIDENCE_TIME", (15,)), ("MAINT_RESP_SLOPE_C", (227, 390))):
        derivative = read(axis)
        for h in (1e-5, 1e-6):
            pair = [read(f"{axis}-{h:g}-" + side) for side in ("minus", "plus")]
            for day in days:
                key = f"{axis}-{day}-{h:g}"
                index = trace["half_days"].index(day)
                sun = jax.tree.map(lambda a: a[day - 1], met.air)
                r = record["checks"][key] = dict(day=day, h=h, axis=axis, controls={}, primal={})

                def physical(data, name):
                    state = eco_probes.packet(data, day)
                    fast, cover = opening(state)
                    y = invoke("rollout", rollout, key + " " + name, *ec.device(site, sun, fast, cover))
                    expected = {k: data["half." + k][index] for k in ("gpp", "mc", "surface")}
                    expected.update(
                        {
                            k: np.append(data["half." + k][index, 1:], data["states.column.fast." + k][day - 1])
                            for k in ("qsurf", "humrel")
                        }
                    )
                    r["controls"][name] = {}
                    for k, values in outputs(y).items():
                        r["controls"][name][k] = ec.zero(values, expected[k])
                        np.testing.assert_allclose(values, expected[k], atol=2e-9, rtol=1e-10)
                    return cover, y

                cover, y = physical(base, "base")
                p0, y0 = physical(pair[0], "minus")
                p1, y1 = physical(pair[1], "plus")
                path = y[1][0]
                dx, dc = opening(eco_probes.direction(derivative, base, day))

                def secant(x, z):
                    return jax.tree.map(lambda a, b: (b - a) / (2 * h), x, z)

                dp = secant(p0, p1)
                observed = secant(y0[1][0], y1[1][0])
                prescribed = jax.tree.map(lambda a, b: jnp.broadcast_to(a, b.shape), dx, path)

                def apply(delta, dp, propagate, name):
                    result = invoke(
                        "linear", linear, key + " " + name, *ec.device(site, sun, path, cover, delta, dp, propagate)
                    )
                    r["primal"][name] = ec.zero(result[1][2], y[1][1])
                    return changes(result)

                # T is JVP from the true entry tangent, B from the measured entry FD.
                # C applies the local Jacobian to each independently measured inlet FD.
                # F is the actual FD. Thus F-T = (B-T) + (C-B) + (F-C).
                T = apply(prescribed, dc, True, "tangent")
                B = apply(observed, dp, True, "entry")
                C = apply(observed, dp, False, "each")
                F = secant(outputs(y0), outputs(y1))
                unit, liq = jax.tree.map(jnp.zeros_like, path)
                unit = unit._replace(qsurf=jnp.ones_like(unit.qsurf))
                G = apply((unit, liq), jax.tree.map(jnp.zeros_like, dp), False, "unit_qsurf")
                raw = dict(tangent=T, entry=B, each=C, fd=F, unit_qsurf=G, base=outputs(y))
                result = pkg.flatten(raw)
                r["file"] = store.saved(args.output / (key + ".npz"), result)
                r["tangent_error"] = ec.zero(T["gpp"], derivative["half.gpp"][index])
                r["gpp_gap"] = [float(np.sum(a["gpp"] - b["gpp"])) for a, b in ((F, T), (B, T), (C, B), (F, C))]
                r["qsurf_local_raw"] = float(2 * h * jnp.max(abs(F["qsurf"] - C["qsurf"])))
                r["qsurf_gap_raw"] = float(2 * h * jnp.max(abs(F["qsurf"] - T["qsurf"])))
                print(key, r["gpp_gap"], r["qsurf_local_raw"], r["qsurf_gap_raw"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES[:1], candidate=True)
