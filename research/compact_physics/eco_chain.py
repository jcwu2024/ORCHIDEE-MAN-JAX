"""A local chain-rule decomposition through the canopy and carbon physics retained by D7.

Inputs are observed on each unmodified Compact trajectory. Nothing from this
diagnostic is fed back to that trajectory. No decoder, fit, loss or weights.
"""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import diffuco as df
from research.monthly_coarse_graining import compact_carbon as cc
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, daily_canopy
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import experiment, native_check

GROUPS = ("plant", "inundation", "qsurf", "humrel", "growth", "stempdiag", "shumdiag", "params")


def view(data, params, keep):
    # First day and the annual reset have their own opening operators.
    verify(np.all((keep > 1) & (keep % 365 != 1)), "requires ordinary previous midnight")
    plant = {
        k.removeprefix("states.column.plant."): v[keep - 2]
        for k, v in data.items()
        if k.startswith("states.column.plant.") and v.dtype.kind == "f"
    }
    if "states.column.plant.firstcall_season" in data:
        verify(not data["states.column.plant.firstcall_season"][keep - 2].any(), "unexpected first call")
    return dict(
        plant=plant,
        inundation=data["daily.inundation"][keep - 1],
        params=np.broadcast_to(params, (len(keep), 4)),
        **{k: data["half." + k] for k in GROUPS[2:-1]},
    )


def replay(site, air, observed):
    """Return the 48 GPP outputs, daily ledger and masks, using unmodified physical functions."""
    plant = cc.CompactCarbonState(**observed["plant"], firstcall_season=jnp.asarray(False))
    photosynthesis = df.diffuco_c3_canopy_layer_integrals
    vpd = df.diffuco_vpd_boundary_conductance
    diagnostics = {}

    def layers(**kw):
        y = photosynthesis(**kw)
        diagnostics.update(
            illuminated=y.info_limitphoto != 0,
            limitation=y.info_limitphoto,
            fallback=y.fallback,
            vc_floor=kw["water_lim"] < 1.0 - kw["stress_vcmax"],
        )
        return y

    def conductance(**kw):
        y = vpd(**kw)
        raw = kw["a1"][0] - kw["b1"][0] * y.vpd
        diagnostics.update(vpd_low=raw <= df.MIN_SECHIBA, vpd_high=raw >= 1.0 - df.MIN_SECHIBA)
        return y

    with (
        patch.object(df, "diffuco_c3_canopy_layer_integrals", layers),
        patch.object(df, "diffuco_vpd_boundary_conductance", conductance),
    ):
        canopy = daily_canopy.evaluate(site, plant, air, observed["inundation"], observed["humrel"], observed["qsurf"])

    def ledger(gpp):
        item = cc.CompactCarbonForcing(
            gpp, air.temp_air, observed["growth"], observed["stempdiag"], observed["shumdiag"]
        )
        _, c = cc.carbon_step(plant, item, observed["params"], site.geometry)
        return jnp.stack((c.gpp, c.npp, c.agb, c.bgb, c.resp_maint, c.resp_growth)), c

    values, c = ledger(canopy.gpp)
    diagnostics.update(active=canopy.assimilate, valid=c.valid, uncut=c.maintenance_uncut, water=c.limit_w < c.limit_n)
    return jnp.concatenate((values, canopy.gpp)), diagnostics


def evaluate(site, air, data):
    return jax.vmap(replay, in_axes=(None, 0, 0))(site, air, data)


def diff(site, air, data, dx):
    return jax.jvp(lambda x: evaluate(site, air, x), (data,), (dx,), has_aux=True)[:2]


def masks(base, other):
    return {k: int(np.sum(v != other[k])) for k, v in base.items() if np.any(v != other[k])}


def run(args, record):
    """First-order transfers by physical input, preserving residuals and switch counts."""
    protocol, row, _, start, met = ec.prepare(args, record)
    folder, trace = native_check.linked(args, args.candidate)
    verify(trace["files"] == row["files"] and trace["site"] == args.case, "wrong trace")
    keep = np.array(trace["half_days"])
    params = start["params"]
    site, air = ec.device(start["site"], jax.tree.map(lambda a: a[keep - 1], met.air))
    invoke = ec.execute(record)
    record.update(
        trace=args.candidate,
        axes={},
        days=keep.tolist(),
        groups=list(GROUPS),
        through=1961 + int(keep[-1] > 365),
        first_clock=int(keep[0] * 48 - 47),
        last_clock=int(keep[-1] * 48),
    )

    def fields(label, p):
        data = pkg.read_npz(folder / (label + ".npz"), trace["files_by_call"][label])
        obs = np.column_stack((data["daily.obs"][keep - 1], data["half.gpp"]))
        return view(data, p, keep), obs

    def forward(data, obs, label):
        predicted, flags = invoke("replay", evaluate, label, site, air, jax.device_put(data))
        verify(np.all(flags["valid"]), "carbon support")
        np.testing.assert_allclose(predicted, obs, atol=2e-9, rtol=1e-10)
        return np.asarray(predicted), jax.tree.map(np.asarray, flags)

    nominal, base = fields("base", params)
    value, flags = forward(nominal, base, "base")
    record["control"] = ec.zero(value, base)
    record["flags"] = {k: int(np.count_nonzero(v)) for k, v in flags.items()}
    result = dict(base=base, replay=value, **{"mask." + k: v for k, v in flags.items()})
    for axis in row["focus"]:
        v = np.eye(4)[compact_run.PARAMS.index(axis)]
        dx, jvp = fields(axis, params * v)

        def derivative(label, direction):
            return np.asarray(
                invoke("direction", diff, label, site, air, jax.device_put(nominal), jax.device_put(direction))[1]
            )

        y = derivative(axis, dx)
        rec = record["axes"][axis] = dict(chain=ec.zero(y, jvp), probes=[])
        result[axis + ".jvp"] = jvp
        result[axis + ".chain"] = y
        for h in protocol["original_h"]:
            key = f"{axis}-{h:g}"
            pair = []
            switches = []
            for word, sign in (("minus", -1), ("plus", 1)):
                label = key + "-" + word
                data, obs = fields(label, params * (1 + sign * h * v))
                pred, other = forward(data, obs, label)
                pair.append((data, obs, pred))
                switches.append(masks(flags, other))
            left, right = pair
            fd = (right[1] - left[1]) / (2 * h)
            replay_fd = (right[2] - left[2]) / (2 * h)
            error = jax.tree.map(lambda a, b, d: (b - a) / (2 * h) - d, left[0], right[0], dx)
            empty = jax.tree.map(np.zeros_like, error)
            pieces = []
            for name in GROUPS:
                direction = {**empty, name: error[name]}
                pieces.append(derivative(key + " " + name, direction))
            transferred = np.stack(pieces)
            residual = fd - jvp - transferred.sum(0)
            result.update(
                {
                    key + ".fd": fd,
                    key + ".replay_fd": replay_fd,
                    key + ".transfer": transferred,
                    key + ".residual": residual,
                }
            )
            rec["probes"].append(dict(h=h, changes=switches, max_residual=float(abs(residual).max())))
            print(key, "chain", rec["chain"], "residual", abs(residual).max(), switches, flush=True)
    record["result"] = store.saved(args.output / "chain.npz", result)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES, candidate=True)
