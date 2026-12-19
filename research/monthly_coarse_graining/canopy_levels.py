"""Test leaf-area and optical-layer supervision without changing the physical canopy.

Uses the identical initializing weights, three training columns, calendar,
parameter arms and update schedule of long_fit span24. Thresholds enter
only the loss. The original DIFFUCO Boolean test still determines GPP.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_joint as joint
from . import long_fit, long_labels, long_panel
from . import shared_data as data
from . import shared_fit as trainer
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

SOURCES = long_fit.SOURCES + ("canopy_levels",)
TEMPERATURE = 0.1  # in units of the optical layer width, in the auxiliary loss only
AUXILIARY = ("leaf", "levels")
STATS = ("entry_lai_mae", "wrong_count_days", "too_few_days", "too_many_days", "first_mismatch_day")


def counts(lai, table):
    """Number of included optical layers conditional on photosynthesis being active."""
    import jax.numpy as jnp

    return jnp.sum(lai[..., None] >= table[:-1], axis=-1)


def leaf_terms(prediction, target, table):
    """Huber regression and ordered threshold KL on the same physical LAI scale.

    The continuous regression uses the reference bin width. For ordinal
    supervision each internal boundary gets the width of the layer it opens.
    Multiplying by temperature cancels the inverse temperature in the
    gradient, keeping a one-level mistake on the scale of regression.
    """
    import jax
    import jax.numpy as jnp
    import optax

    if prediction.ndim != 1 or prediction.shape != target.shape or table.ndim != 1 or len(table) < 3:
        raise ValueError("expected paired entry LAI series and a one-dimensional layer grid")
    true_count = counts(target, table)
    diff = counts(prediction, table) - true_count
    width = jnp.diff(table)
    index = jnp.clip(true_count - 1, 0, len(width) - 1)
    regression = optax.huber_loss((prediction - target) / width[index]).mean()

    def logits(x):
        return (x[:, None] - table[1:-1]) / (TEMPERATURE * width[1:])

    a, b = logits(prediction), logits(target)
    # KL(Ber(sigmoid(b)) || Ber(sigmoid(a))) in a stable logit form.
    kl = jax.nn.softplus(a) - jax.nn.softplus(b) - jax.nn.sigmoid(b) * (a - b)
    levels = TEMPERATURE * kl.sum(axis=1).mean()
    bad = diff != 0
    day = jnp.where(bad.any(), jnp.argmax(bad) + 1, 0)
    stats = jnp.stack((jnp.abs(prediction - target).mean(), bad.sum(), (diff < 0).sum(), (diff > 0).sum(), day))
    return jnp.stack((regression, levels)), stats


def trajectory(p, norm, site, column, params, days, block=long_fit.BLOCK):
    """Read entry LAI from the existing carry, with no extra forward input."""
    import jax

    from . import daily_reduced as model

    n = len(days.end_clock)
    if not n or block < 1 or n % block:
        raise ValueError("incomplete time block")
    chunks = jax.tree.map(lambda a: a.reshape((n // block, block, *a.shape[1:])), days)

    def day(old, inputs):
        state, (d, y, _) = model.advance(site, old, params, inputs, p, norm, trace=True)
        # The annual opening updates inundation and firstcall, not entry LAI.
        return state, (d.obs, d.carbon.balance, y, old.plant.lai)

    def advance(old, chunk):
        encoded = model.encode(p, norm, chunk)
        return jax.lax.scan(jax.checkpoint(day), old, encoded)

    initial = model.begin(p, column)
    end, records = jax.lax.scan(jax.checkpoint(advance), initial, chunks)
    return end, jax.tree.map(lambda a: a.reshape((n, *a.shape[2:])), records)


def objective(p, norm, site, state, params, days, target, lai, *, emphasis, auxiliary):
    import jax.numpy as jnp

    _, (obs, balance, pred, actual) = trajectory(p, norm, site, state, params, days)
    main = joint.carbon_terms(obs, target.obs)
    aux = fit.loss_terms(pred, target.end, norm, target.moisture, target.roots)
    terms, extra = leaf_terms(actual, lai, site.exchange.parameters["lai_light"].laitab)
    ref = target.obs[:, 0] == 0.0
    z = obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            obs[:, 0].sum(),
            obs[:, 1].sum(),
            obs[-1, 2],
            obs[-1, 3],
            z.sum(),
            (z & ~ref).sum(),
            (~z & ref).sum(),
            jnp.max(jnp.abs(balance)),
        )
    )
    loss = main.mean() + emphasis * aux.mean()
    if auxiliary != "control":
        loss = loss + terms[AUXILIARY.index(auxiliary)]
    return loss, (jnp.concatenate((main, aux, terms)), jnp.concatenate((stats, extra)))


class Dataset(long_fit.Dataset):
    def get(self, code, arm):
        verify(code in self.rows and arm in fit.FIT_ARMS, "outside long training roster")
        row = self.rows[code]
        if code not in self.cases:
            self.cases[code] = long_fit.case_input(self.args.physical, row, self.ident, long_labels.DAYS)
        case = self.cases[code]
        params, z = data.reference(self.args.labels, row, case, arm)
        sample = fit.sample(case.site, case.state, case.days, z)
        target = joint.Target(z["obs"], sample.target, sample.moisture, sample.roots)
        table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
        verify(
            table.shape == (21,)
            and table[0] == 0
            and np.all(np.diff(table) > 0)
            and z["lai"].shape == (long_labels.DAYS,)
            and np.all(np.isfinite(z["lai"]))
            and np.all(z["lai"] >= 0),
            "original optical geometry and entry labels",
        )
        np.testing.assert_allclose(z["lai"][0], case.state.plant.lai, rtol=0, atol=1e-12)
        return case.site, case.state, params, case.days, target, z["lai"]


def check(args, proc, record, ds, p, norm, fn, begin):
    """Compare a complete 24-year weight gradient to the saved span24 control."""
    import jax

    t, c = begin
    site = long_labels.SITES[0]
    ref = (args.control / "run.json").read_bytes()
    check = json.loads(ref)
    verify(
        check["source"] == scripts(long_fit.SOURCES + ("long_check",))
        and check["physics"] == record["physics"]
        and check["mode"] == "span24"
        and check["start"] == record["starting"]
        and check["row"]["case"] == ds.rows[site]["case"]
        and check["row"]["arms"]["base"] == ds.rows[site]["arms"]["base"],
        "gradient control identity",
    )
    arrays = package.read_npz(args.control / "weights-grad.npz", check["saved"])
    inputs = jax.device_put((p, norm, *ds.get(site, "base")))
    exe, build = compile_checked(jax.value_and_grad(fn, has_aux=True), *inputs)
    ((value, (parts, stats)), g), sample = execute(exe, *inputs)
    same = dict(loss=np.asarray(value), parts=parts[: -len(AUXILIARY)], stats=stats[: -len(STATS)])
    same.update({f"leaf{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(g))})
    verify(set(arrays) == set(same), "gradient control schema")
    errors = {}
    for k, a in arrays.items():
        np.testing.assert_allclose(same[k], a, rtol=1e-10, atol=1e-10)
        errors[k] = float(np.max(abs(same[k] - a)))
    record.update(
        gradient_record=sha(ref),
        errors=errors,
        build=build,
        sample=sample,
        stats=stats.tolist(),
        parts=parts.tolist(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    print(
        "neutral control",
        max(errors.values()),
        "gradient",
        max(v for k, v in errors.items() if k.startswith("leaf")),
        flush=True,
    )


def run(args):
    verify(
        args.fit is not None
        and args.step is None
        and args.prefix is None
        and args.years == 6
        and args.seed == 17
        and args.batch == 1
        and args.epochs == 8
        and args.rate == 0.0001
        and args.emphasis == 1.0,
        "matched span24 schedule",
    )
    verify((args.auxiliary == "control") == bool(args.control), "control directory is only for a neutral run")
    proc, r, original, begin = trainer.setup(args)
    verify(r["physics"] == long_panel.PHYSICS, "physical implementation")
    p, norm, receipt = long_fit.start(args.fit, original.roster, r["network"])
    ds = Dataset(args, r["runtime"], original.roster)
    r.update(
        kind="optical_supervision",
        source=scripts(SOURCES),
        starting=receipt,
        days=long_labels.DAYS,
        arms=list(fit.FIT_ARMS),
        components=joint.TERMS + AUXILIARY,
        summary=joint.SUMMARY + STATS,
        experiment=dict(auxiliary=args.auxiliary, temperature=TEMPERATURE, block=long_fit.BLOCK, training=ds.admission),
    )
    fn = partial(objective, auxiliary=args.auxiliary, emphasis=args.emphasis)
    if args.control:
        return check(args, proc, r, ds, p, norm, fn, begin)
    tasks = list(trainer.steps(ds, args.epochs, args.seed, args.batch))
    trainer.train(args, proc, r, ds, (p, norm), ds.get, fn, tasks, begin, sources=SOURCES, recheck=ds.recheck)


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--auxiliary", choices=(*AUXILIARY, "control"), required=True)
    parser.add_argument("--control", type=Path)
    for name in ("physical", "labels"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
