"""Follow local one-step remainders through the 141 half-hour recurrences.

Form F[t+1] - J[t] F[t] in state space, including the measured canopy
direction in J[t] F[t]. Apply the unmodified local maps to each residual
group separately. All injections are tangents. No trajectory is spliced.
"""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import diffuco
from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import eco_probes, experiment, native_check
from . import eco_round as day


def outgoing(run):
    y, (path, _) = run
    return jax.tree.map(lambda q, z: np.concatenate([q[1:], z[None]]), path, y)


def propagate(site, air, path, cover, sample, dcover, source, prescribe):
    """Prescribe observed inlet secants or propagate a source with zero initial tangent."""

    def step(carry, row):
        met, fast, measured, innovation = row
        entering = jax.tree.map(lambda x, y: jnp.where(prescribe, x, y), measured, carry)
        _, (dx, dg) = jax.jvp(lambda s, c: day.hop(site, met, s, c), (fast, cover), (entering, dcover))
        dt = jax.tree.map(jnp.add, dx, innovation)
        return dt, (dt, dg)

    zero = jax.tree.map(lambda v: jnp.zeros_like(v[0]), path)
    return jax.lax.scan(step, zero, (air, path, sample, source))[1]


def parts(source):
    """All components of (Fast,liquid) exactly once."""
    zero = jax.tree.map(np.zeros_like, source)
    for field, value in source[0]._asdict().items():
        yield field, (zero[0]._replace(**{field: value}), zero[1])
    yield "liquid", (zero[0], source[1])


def exchange(site, air, path, cover, shift):
    """Previous temperature and specific humidity as independent local inputs.

    zri is observed inside diffuco_aero_explicit. The equality mask reports
    contact with the qair floor in enerbil_flux_local_diagnostics, including ties.
    """
    aero = diffuco.diffuco_aero_explicit

    def step(_, row):
        met, old = row
        past = old._replace(qsurf=old.qsurf + shift[0], ground_temperature=old.ground_temperature + shift[1])
        seen = []

        def collect(**kw):
            v = aero(**kw)
            seen.append(v.zri[0])
            return v

        plant, flood = cover
        with patch.object(diffuco, "diffuco_aero_explicit", collect):
            a, x, e = model.exchange_step(site, plant, past, met, flood)
        (ri,) = seen
        values = jnp.stack([e.qsurf, e.temp_sol, x.gpp, a.q_cdrag, ri, e.qair])
        masks = jnp.stack(
            [ri >= 0, jnp.abs(ri) == 5, e.qsurf == e.qair, x.assimilate, x.vbeta4 == 0, x.vbeta3 == 0, x.vbeta2 == 0]
        )
        return None, (values, masks)

    return jax.lax.scan(step, None, (air, path[0]))[1]


def rates(site, air, path, cover, v):
    return jax.jvp(lambda z: exchange(site, air, path, cover, z), (jnp.zeros_like(v),), (v,), has_aux=True)


def physical(feed, cover, states, site, sun, label):
    """Same rollout as eco_round, plus local probes at each actual inlet."""
    y = feed("rollout", day.rollout, label, site, sun, states, cover)
    obs, masks = feed("exchange", exchange, label, site, sun, y[1][0], cover, np.zeros(2))
    ref = day.outputs(y)
    diff = ec.zero(obs[:, :3], np.column_stack([ref[k] for k in ("qsurf", "surface", "gpp")]))
    np.testing.assert_allclose(
        obs[:, :3], np.column_stack([ref[k] for k in ("qsurf", "surface", "gpp")]), atol=2e-9, rtol=1e-10
    )
    return cover, y, np.asarray(obs), np.asarray(masks), diff


def local(inputs, feed, key, out):
    """Do not confuse these physical-state differences with multiplier step sizes."""
    for axis, v in zip(("qsurf", "temperature"), np.diag([0.02, 1.0]), strict=True):
        primal, tan, flags = feed("rates", rates, key + " " + axis, *inputs, v)
        out[axis + ".jvp"] = np.asarray(tan)
        out[axis + ".primal"] = np.asarray(primal)
        out[axis + ".flags"] = np.asarray(flags)
        for h in (1e-4, 1e-5, 1e-6, 1e-7):
            sides = [feed("exchange", exchange, f"{key} {axis} {s * h:g}", *inputs, v * s * h) for s in (-1, 1)]
            out[f"{axis}.{h:g}.pair"] = np.stack([x[0] for x in sides])
            out[f"{axis}.{h:g}.masks"] = np.stack([x[1] for x in sides])


def run(args, record):
    _, row, _, start, met = ec.prepare(args, record)
    prior, rounds = native_check.linked(args, args.candidate)
    folder, trace = native_check.linked(args, rounds["trace"])
    verify(
        rounds["files"] == trace["files"] == row["files"] and rounds["site"] == trace["site"] == args.case,
        "trace chain",
    )
    record.update(
        trace=rounds["trace"],
        interval=args.candidate,
        through=1962,
        first_clock=193,
        last_clock=18720,
        checks={},
        outputs=["qsurf", "surface", "gpp", "drag", "ri", "qair"],
        decisions=["stable", "ri_bound", "qair_floor", "active", "bare_zero", "trans_zero", "wet_zero"],
    )
    invoke = ec.execute(record)

    def feed(label, fn, tag, *items):
        return invoke(label, fn, tag, *ec.device(*items))

    def read(label):
        return pkg.read_npz(folder / (label + ".npz"), trace["files_by_call"][label])

    site = start["site"]
    for axis, dd, h in (
        ("ALLOC_MIN", 5, 1e-6),
        ("ALLOC_MIN", 15, 1e-6),
        ("ALLOC_MIN", 15, 1e-5),
        ("RESIDENCE_TIME", 15, 1e-6),
        ("MAINT_RESP_SLOPE_C", 390, 1e-6),
    ):
        sun = jax.tree.map(lambda x: x[dd - 1], met.air)
        key = f"{axis}-{dd}-{h:g}"
        rec = record["checks"][key] = dict(day=dd, axis=axis, h=h)
        comp = pkg.read_npz(prior / (key + ".npz"), rounds["checks"][key]["file"])

        def actual(tag):
            inlet = eco_probes.packet(read(tag), dd)
            state, cover = day.opening(inlet)
            return physical(feed, cover, state, site, sun, key + " " + tag)

        cover, base, value, mask, check = actual("base")
        arms = [actual(f"{axis}-{h:g}-" + label) for label in ("minus", "plus")]
        (cl, yl, *_), (cr, yr, *_) = arms
        rec["exchange_control"] = [check, arms[0][-1], arms[1][-1]]
        rec["decision_changes"] = [(np.argwhere(arm[3] != mask) + 1).tolist() for arm in arms]

        def difference(a, b):
            return jax.tree.map(lambda x, y: (np.asarray(y) - np.asarray(x)) / (2 * h), a, b)

        path = base[1][0]
        inputs = (site, sun, path, cover)
        secant = difference(yl[1][0], yr[1][0])
        dy = difference(outgoing(yl), outgoing(yr))
        dg = difference(yl[1][1], yr[1][1])
        zero = jax.tree.map(np.zeros_like, path)
        dc = difference(cl, cr)

        def push(innovation, prescribe, tag):
            slopes = dc if prescribe else jax.tree.map(np.zeros_like, dc)
            return feed("transfer", propagate, key + " " + tag, *inputs, secant, slopes, innovation, prescribe)

        local_y, local_g = push(zero, True, "local")
        errors = jax.tree.map(lambda a, b: a - np.asarray(b), dy, local_y)
        rem = dg - np.asarray(local_g)
        arrays = dict(
            mask=mask,
            exchange=value,
            arms=np.stack([a[2] for a in arms]),
            arm_masks=np.stack([a[3] for a in arms]),
            direct=rem,
            fd=dg,
            enter=comp["entry.gpp"],
        )
        arrays.update({"error." + k: v for k, v in pkg.flatten(dict(fast=errors[0], liquid=errors[1])).items()})
        arrays.update(
            {"nominal." + k: v for k, v in pkg.flatten(dict(fast=outgoing(base)[0], liquid=outgoing(base)[1])).items()}
        )
        np.testing.assert_allclose(dg, comp["fd.gpp"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(local_g, comp["each.gpp"], rtol=1e-10, atol=1e-10)
        effects = {}
        for group, item in parts(errors):
            _, response = push(item, False, group)
            arr = np.asarray(response)
            effects[group] = float(arr.sum())
            arrays["via." + group] = arr
        total = rem + sum(arrays["via." + k] for k in effects)
        gap = dg - comp["entry.gpp"]
        rec.update(via=effects, residual=float(rem.sum()), gap=float(gap.sum()), recovery=ec.zero(total, gap))
        np.testing.assert_allclose(total, gap, atol=2e-10, rtol=1e-9)
        if axis == "ALLOC_MIN" and h == 1e-6:
            local(inputs, feed, key, arrays)
            # Keep source time separate from observation time. Decompose only
            # in tangent space. A source at half-hour t first alters t+1 GPP.
            rows = []
            for t in range(48):
                innovation = jax.tree.map(
                    lambda a: np.where((np.arange(48) == t).reshape((48,) + (1,) * (a.ndim - 1)), a, 0.0), errors
                )
                _, r = push(innovation, False, "time " + str(t + 1))
                rows.append(np.asarray(r))
            arrays["by_step"] = np.stack(rows)
            np.testing.assert_allclose(arrays["by_step"].sum(0) + rem, gap, atol=2e-10, rtol=1e-9)
        rec["file"] = store.saved(args.output / (key + ".npz"), arrays)
        print(key, rec["gap"], effects, rec["recovery"], rec["decision_changes"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES[:1], candidate=True)
