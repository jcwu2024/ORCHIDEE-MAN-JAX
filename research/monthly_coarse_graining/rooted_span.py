"""Mixed-horizon rooted training on the original full training cohort."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import daily_joint as joint
from . import long_fit, long_labels, long_panel, rooted_fit
from . import shared_assess as assess
from . import shared_data as data
from . import shared_fit as trainer
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

SOURCES = tuple(dict.fromkeys(rooted_fit.SOURCES + long_fit.SOURCES + ("rooted_span",)))
BLOCK = 6 * 365
LONG = 24 * 365
MODES = ("span6", "cut24", "span24")
EPOCHS = 4
SEED = 17
FIT_REPORT_SHA = "0d4f44ea1234b987fa7c81375439ca8caacbe2852e70eb32c3a51cadebff6704"
WEIGHT_SHA = "bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065"


def trajectory(p, norm, site, column, params, days, *, cut, block=BLOCK):
    """Contiguous rooted state and complete prediction records across blocks."""
    import jax

    from . import rooted_model as model

    n = len(days.end_clock)
    if not n or block < 1 or n % block:
        raise ValueError("incomplete time block")
    chunks = jax.tree.map(lambda a: a.reshape((n // block, block, *a.shape[1:])), days)

    def advance(state, part):
        encoded = model.encode(p, norm, part)
        end, (daily, prediction, _) = model.scan(site, state, params, encoded, p, norm, trace=True, remat=True)
        # Stop only the carry derivative. Preserve all numeric state and
        # every derivative of the outputs within the current block.
        carry = jax.tree.map(jax.lax.stop_gradient, end) if cut else end
        return carry, (daily.obs, daily.carbon.balance, prediction)

    initial = model.begin(p, column)
    end, records = jax.lax.scan(jax.checkpoint(advance), initial, chunks)
    return end, jax.tree.map(lambda a: a.reshape((n, *a.shape[2:])), records)


def objective(p, norm, site, state, params, days, target, *, emphasis, cut, block=BLOCK):
    """Original rooted coupled objective, evaluated over the complete horizon."""
    import jax.numpy as jnp

    from . import rooted_boundary as b

    _, (obs, balance, pred) = trajectory(p, norm, site, state, params, days, cut=cut, block=block)
    main = joint.carbon_terms(obs, target.obs)
    aux = b.losses(pred, target.end, norm, target.moisture, target.roots)
    miss, z = target.obs[:, 0] == 0.0, obs[:, 0] == 0.0
    stats = jnp.stack(
        (
            obs[:, 0].sum(),
            obs[:, 1].sum(),
            obs[-1, 2],
            obs[-1, 3],
            z.sum(),
            (z & ~miss).sum(),
            (~z & miss).sum(),
            jnp.max(jnp.abs(balance)),
        )
    )
    return main.mean() + emphasis * aux.mean(), (jnp.concatenate((main, aux)), stats)


def tasks(sites, long_sites=long_labels.SITES):
    """Five balanced sweeps through 29 original and three extra training slots."""
    original, extra = tuple(sites), tuple(long_sites)
    verify(
        len(original) == len(set(original)) == 29
        and len(extra) == len(set(extra)) == 3
        and set(extra) <= set(original),
        "fixed original 29 sites with three long sites",
    )
    slots = original + extra
    order = data.schedule(list(range(len(slots))), EPOCHS, SEED)
    schedule = []
    for epoch in range(1, EPOCHS + 1):
        for _ in range(len(slots) * len(trainer.fit.FIT_ARMS)):
            slot, arm = next(order)
            schedule.append((epoch, [(slots[slot], arm)]))
    verify(len(schedule) == 640, "fixed four-round schedule")
    return schedule


def starting_receipt(folder, roster, config):
    raw = (folder / "run.json").read_bytes()
    meta = json.loads(raw)
    verify(
        sha(raw) == FIT_REPORT_SHA
        and meta["kind"] == "rooted_joint"
        and meta["completed"] == 730
        and meta["network"] == config
        and meta["source"] == scripts(rooted_fit.SOURCES)
        and meta["days"] == BLOCK
        and meta["physics"] == long_panel.PHYSICS,
        "first-round frozen rooted starting fit",
    )
    receipt = assess.provenance(folder, None, roster)
    verify(
        receipt["report"] == FIT_REPORT_SHA and receipt["step"] == 730 and receipt["weights"] == WEIGHT_SHA,
        "frozen rooted starting checkpoint",
    )
    checkpoint = folder / meta["checkpoints"]["730"]["file"]
    verify(long_panel.file_sha(checkpoint) == WEIGHT_SHA, "starting checkpoint changed")
    return receipt


def start(folder, roster, config):
    """Load the first-round completed roots_joint weight and normalizer packet."""
    from . import rooted_boundary as b

    expected = starting_receipt(folder, roster, config)
    p, norm, receipt = b.load_fit(folder, 730)
    verify(receipt == expected, "rooted starting weight receipt")
    return p, norm, receipt


class Dataset:
    """All ordinary rows stay in the six-year training dataset."""

    def __init__(self, args, original):
        self.args, self.original = args, original
        self.roster, self.rows = original.roster, original.rows
        verify(
            self.roster["group"] == "train"
            and self.roster["prefix"] is None
            and len(self.roster["rows"]) == 32
            and len(self.rows) == 29,
            "full original training roster",
        )
        self.admission = long_fit.admitted(args.physical, args.labels, self.roster)
        verify(
            tuple(self.admission["rows"]) == long_labels.SITES and set(long_labels.SITES) <= set(self.rows),
            "fixed long training sites",
        )
        self.long_cases = {}

    def length(self, code):
        verify(code in self.rows, "outside original training cohort")
        return LONG if self.args.mode != "span6" and code in self.admission["rows"] else BLOCK

    def get(self, code, arm):
        verify(arm in trainer.fit.FIT_ARMS, "outside training arms")
        if self.length(code) == BLOCK:
            return self.original.coupled(code, arm)
        row = self.admission["rows"][code]
        if code not in self.long_cases:
            self.long_cases[code] = long_fit.case_input(self.args.physical, row, self.original.ident, LONG)
        return long_fit.example(self.args.labels, row, self.long_cases[code], arm)

    def recheck(self):
        current = data.roster(self.args.panel, "train")
        verify(
            current == self.roster
            and long_fit.admitted(self.args.physical, self.args.labels, current) == self.admission,
            "original or long training admission changed",
        )
        return current


def signature(values):
    import jax

    tree, leaves = jax.tree.structure(values), jax.tree.leaves(values)
    return tree, tuple((a.shape, a.dtype, getattr(a, "weak_type", False)) for a in leaves)


def train(args, proc, record, dataset, initial, schedule, begin):
    """The shared optimizer/checkpoint protocol with two fixed trajectory lengths."""
    import jax

    from . import rooted_boundary as b

    t, c = begin
    dest = args.output
    p, norm = initial
    init, update = trainer.optimizer(args.rate)
    moments = init(p)
    contract = {k: record[k] for k in ("source", "network", "roster", "kind", "days", "starting", "physics")}
    contract.update(
        experiment=record["experiment"],
        seed=args.seed,
        rate=args.rate,
        batch=args.batch,
        emphasis=args.emphasis,
        schedule=sha(json.dumps(schedule).encode()),
    )
    record.update(
        contract=contract, checkpoints={}, history=[], parameters=sum(x.size for x in jax.tree.leaves(p)), builds={}
    )
    if args.resume:
        p, norm, moments, record["history"], record["resume"] = trainer.resume_training(
            args.resume, contract, moments, b.load_fit
        )
        jax.tree.map(np.testing.assert_array_equal, norm, initial[1])
    offset = len(record["history"])
    verify(0 <= offset < len(schedule), "no pending updates")
    dest.mkdir(exist_ok=False, parents=True)
    gradients = {
        BLOCK: jax.value_and_grad(partial(rooted_fit.coupled, emphasis=args.emphasis), has_aux=True),
        LONG: jax.value_and_grad(partial(objective, emphasis=args.emphasis, cut=args.mode == "cut24"), has_aux=True),
    }
    executables = {}
    record["load_cpu_s"] = process_time() - c
    last_saved = None

    def checkpoint(i):
        nonlocal last_saved
        name, opt = f"weights-{i:05d}.npz", f"optimizer-{i:05d}.npz"
        digest = trainer.fit.save(dest / name, p, norm)
        od = trainer.save_tree(dest / opt, moments)
        jax.tree.map(np.testing.assert_array_equal, (p, norm), b.restore(dest / name, digest, record["network"]))
        jax.tree.map(np.testing.assert_array_equal, moments, trainer.load_tree(dest / opt, od, moments))
        record["checkpoints"][str(i)] = dict(file=name, sha=digest, optimizer=opt, optimizer_sha=od)
        record.update(
            completed=i,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
        )
        write(dest / "run.json", record)
        last_saved = i

    try:
        checkpoint(offset)
    except Exception as exc:
        write(
            dest / "failure.json",
            dict(stage="initial_checkpoint", last_saved=last_saved, error=f"{type(exc).__name__}: {exc}"),
        )
        raise
    for i, (epoch, keys) in enumerate(schedule[offset:], offset + 1):
        tick, work = perf_counter(), process_time()
        (key,) = keys
        stage = "sample"
        try:
            item = jax.device_put(dataset.get(*key))
            length = len(item[3].end_clock)
            verify(length == dataset.length(key[0]), "training horizon changed")
            schema = signature((p, norm, *item))
            stage = "compile"
            if length not in executables:
                exe, build = compile_checked(gradients[length], p, norm, *item)
                executables[length] = (schema, exe)
                record["builds"][str(length)] = build
                print("built", length, record["parameters"], build, flush=True)
            expected, exe = executables[length]
            verify(expected == schema, "training schema changed within horizon")
            stage = "gradient"
            ((loss, (parts, summary)), g), timing = execute(exe, p, norm, *item)
            verify(
                np.isfinite(loss) and np.isfinite(parts).all() and np.isfinite(summary).all(), "nonfinite trajectory"
            )
            example = dict(
                key=key, days=length, loss=float(loss), parts=parts.tolist(), stats=summary.tolist(), **timing
            )
            del item
            stage = "optimizer"
            p, moments, gn, dn = jax.block_until_ready(update(p, moments, g))
            verify(np.isfinite(gn) and np.isfinite(dn), "nonfinite gradient or update")
            row = dict(
                step=i,
                epoch=epoch,
                examples=[example],
                loss=example["loss"],
                norm=float(gn),
                update=float(dn),
                cpu_s=process_time() - work,
                wall_s=perf_counter() - tick,
            )
            record["history"].append(row)
            if i in (1, 5, 10, len(schedule)) or i % args.save_every == 0 or schedule[i][0] != epoch:
                stage = "checkpoint"
                checkpoint(i)
                print(i, epoch, key, length, row["loss"], row["norm"], row["cpu_s"], record["peak_mib"], flush=True)
        except Exception as exc:
            write(
                dest / "failure.json",
                dict(
                    step=i,
                    epoch=epoch,
                    key=key,
                    stage=stage,
                    last_saved=last_saved,
                    error=f"{type(exc).__name__}: {exc}",
                    builds=record["builds"],
                ),
            )
            raise
    try:
        verify(scripts(SOURCES) == record["source"], "source changed while training")
        current = dataset.recheck()
        verify(current == record["roster"], "training roster changed")
        verify(
            starting_receipt(args.fit, current, record["network"]) == record["starting"],
            "frozen initialization changed",
        )
        write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes()), updates=len(schedule)))
    except Exception as exc:
        write(
            dest / "failure.json",
            dict(stage="final_verification", last_saved=last_saved, error=f"{type(exc).__name__}: {exc}"),
        )
        raise


def run(args):
    verify(
        args.fit is not None
        and args.step in (None, 730)
        and args.prefix is None
        and args.years == 6
        and args.epochs == EPOCHS
        and args.seed == SEED
        and args.batch == 1,
        "fixed full rooted span comparison settings",
    )
    proc, record, original, begin = trainer.setup(args)
    from . import rooted_boundary as b

    verify(record["physics"] == long_panel.PHYSICS, "physical implementation")
    p, norm, receipt = start(args.fit, original.roster, record["network"])
    dataset = Dataset(args, original)
    schedule = tasks(dataset.rows)
    record.update(
        kind="rooted_span",
        source=scripts(SOURCES),
        starting=receipt,
        days=BLOCK if args.mode == "span6" else LONG,
        arms=list(trainer.fit.FIT_ARMS),
        components=joint.TERMS[:5] + b.TERMS,
        summary=joint.SUMMARY,
        experiment=dict(
            mode=args.mode,
            cut=args.mode == "cut24",
            block=BLOCK,
            training=dataset.admission,
            site_days={code: dataset.length(code) for code in dataset.rows},
            original_sites=list(dataset.rows),
            extra_slots=list(long_labels.SITES),
            examples_per_epoch=160,
            epochs=EPOCHS,
        ),
    )
    train(args, proc, record, dataset, (p, norm), schedule, begin)


if __name__ == "__main__":
    parser = trainer.inputs(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--mode", choices=MODES, required=True)
    for name in ("physical", "labels"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
