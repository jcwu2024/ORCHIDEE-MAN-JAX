"""Recover a discrete C3 layer crossing in the stored two-year M96 initial-weight check.

Replay only the original three step sizes. No optimizer call or change to the physical forward rules.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import large_check, large_fit
from . import large_results as res
from .delivery_capture import sha, verify


def canopy_layers(lai, lights, active):
    """Fortran diffuco.f90, diffuco_trans_co2 L2503–2558, L2788–2832. Count active layers only."""
    lai, lights, active = map(np.asarray, (lai, lights, active))
    verify(lai.ndim == 1 and active.shape == (len(lai), 48), "day alignment")
    verify(lights.ndim == 1 and len(lights) > 1 and np.all(np.diff(lights) > 0), "LAI levels")
    layers = (lights[None, :-1] <= lai[:, None]).sum(axis=1)
    return np.where(active, layers[:, None], 0)


def traced(p, norm, site, column, params, seed, days, target):
    """Read dawn LAI and actual assimilation flags from the same daily transition as bridge_origin_loss."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import bridge_origin_loss as original

    state, daily0, pred0 = original.cold.hybrid_first(
        site, column, params, seed, jax.tree.map(lambda x: x[0], days), p, norm
    )
    first = jax.tree.map(lambda x: x[None], (daily0, pred0))
    encoded = original.rooted_model.encode(p, norm, jax.tree.map(lambda x: x[1:], days))

    def step(old, day):
        new, (daily, pred, canopy) = original.signed_rooted.advance(site, old, params, day, p, norm, trace=True)
        dawn = original.signed_rooted.daily_reduced.opening(site, old, day)
        return new, (daily, pred, dawn.plant.lai, canopy.assimilate)

    _, (rest, suffix, lai, active) = jax.lax.scan(jax.checkpoint(step), state, encoded)
    daily, pred = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), first, (rest, suffix))
    checkify.check(jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < 1e-8), "live carbon")
    loss, (parts, stats) = original.projection_fit.original(daily, pred, target, norm)
    return dict(
        loss=loss,
        parts=parts,
        stats=stats,
        obs=daily.obs,
        lai=lai,
        active=active,
        wet=pred.wet > 0,
        root_support=pred.roots != 0,
        supplied=pred.end.humrel > 1e-8,
    )


def inspect(entry, levels, sides):
    """The cold first day has no assimilating foliage, so suffix index 0 denotes day 2."""
    minus, base, plus = sides
    h = entry["h"]
    slope = float((plus["loss"] - minus["loss"]) / (2 * h))
    np.testing.assert_allclose(slope, entry["slope"], rtol=1e-7, atol=1e-9)
    counts = [canopy_layers(x["lai"], levels, x["active"]) for x in sides]
    changed = np.flatnonzero(np.any(counts[0] != counts[2], axis=1))
    events = []
    for i in changed:
        layers = [int(n[i].max()) for n in counts]
        events.append(
            dict(
                day=int(i + 2),
                lai=[float(x["lai"][i]) for x in sides],
                layers=layers,
                changed_half_hours=int(np.sum(counts[0][i] != counts[2][i])),
                gpp=[float(x["obs"][i + 1, 0]) for x in sides],
            )
        )
    gap = abs(plus["obs"][:, 0] - minus["obs"][:, 0])
    return dict(
        original=entry,
        replay=slope,
        masks_changed={k: int(np.sum(plus[k] != minus[k])) for k in ("wet", "root_support", "supplied", "active")},
        peak_gpp_day=int(np.argmax(gap) + 1),
        peak_gpp_gap=float(gap.max()),
        layer_events=events,
    )


def render(root):
    import jax
    import jax.numpy as jnp

    from . import large_boundary, large_loss

    manifest = (res.bulk.HERE / "LARGE_MANIFEST.json").read_bytes()
    training = json.loads(manifest)["models"]["P3-m96"]["training"]
    folder, record, pin = large_fit.stage_record(root, "P3", "m96", "check", training["check"]["report"])
    evidence = res.training.checks._probe(folder, record, True)["joint"]
    check = record["checks"]["joint"]
    ds, norm, _ = large_fit.run.prepared(root, "P3", record["release"], record["prepare"])
    sample = large_check.prefix(ds.sample(large_fit.cost.SITE, "base"), 2)
    p = large_boundary.initialize("m96", seed=large_fit.plan.SEED)
    args = jax.device_put((p, norm, *sample.item("joint")))
    arrays = res.training.checks.compact_package.read_npz(folder / "joint-grad.npz", evidence["gradient"])
    leaves, tree = jax.tree.flatten(p)
    gradient = jax.tree.unflatten(tree, [jnp.asarray(arrays[str(i)]) for i in range(len(leaves))])
    direction = jax.tree.map(lambda v: v / check["grad_norm"], gradient)
    levels = np.asarray(args[2].exchange.parameters["lai_light"].laitab)
    kernel = large_check.compact_run
    exe, _ = kernel.compile_checked(traced, *args)

    def trial(delta):
        moved = jax.tree.map(lambda a, v: a + delta * v, p, direction)
        return jax.device_get(kernel.execute(exe, moved, *args[1:])[0])

    base = trial(0.0)
    normal, _ = kernel.compile_checked(large_loss.unroll, *args[:-1])
    _, (daily, _) = kernel.execute(normal, *args[:-1])[0]
    difference = float(np.max(abs(base["obs"] - np.asarray(daily.obs))))
    verify(
        difference < 1e-8 and np.array_equal(base["obs"][:, 0] == 0, np.asarray(daily.obs)[:, 0] == 0),
        "zero change control",
    )
    for a, b in ((base["loss"], check["loss"]), (base["parts"], check["parts"]), (base["stats"], check["stats"][:-1])):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    sweeps = [inspect(e, levels, (trial(-e["h"]), base, trial(e["h"]))) for e in check["fd"]]
    report = dict(
        source=sha(manifest),
        script=sha(Path(__file__).read_bytes()),
        probe=pin,
        site=large_fit.cost.SITE,
        calendar=[1961, 1962],
        model="P3-m96",
        direction="unit initial joint loss gradient",
        d_weight=evidence["gradient"],
        vjp=check["grad_norm"],
        jvp=check["jvp"],
        daily_control_max=difference,
        order=["minus", "base", "plus"],
        levels=levels.tolist(),
        sweeps=sweeps,
    )
    return {"LARGE_PROBE_TRACE.json": json.dumps(report, indent=2, allow_nan=False) + "\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    tables = render(args.root)
    res.files.output(res.bulk.HERE, tables, create=args.create)
    print(tables["LARGE_PROBE_TRACE.json"])
