"""B18 controls on unchanged B10 batches and all three supplemental physical directions."""

import numpy as np

from . import bridge_direction_fit as fit
from . import bridge_pair_control as oracle
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

BASE = ("original_6", "original_24")
FIELDS = (
    "A",
    "B",
    "D",
    "loss",
    "smooth",
    "scales",
    "adjoint",
    "daily",
    "labels",
    "gradients",
    "gradient",
    "adam",
    "counts",
    "parts",
    "statistics",
)


def comparisons(tasks, contract):
    examples = fit.pair.representatives(tasks, contract["years"])
    entries = {"original_" + n: [(s, a) for a in fit.SLOTS] for n, s in examples.items()}
    s = contract["rotated_sites"][0]
    for ax in fit.PAIRS[1:]:
        expected = [(s, a) for a in fit.arms(ax)]
        verify(sum(keys == expected for _, keys in tasks) == 1, "B18 pilot direction not scheduled")
        entries[ax] = expected
    return entries


def run_update(src, p, norm, adam, update, name, keys):

    site = keys[0][0]
    meta = src.spec["contract"]
    # The unchanged pair.Source reads the ordinary physical slots. It cannot
    # exercise a supplemental batch, so repeat the complete latter batch instead.
    if name in BASE:
        reference, timer = measured(src.station, p, norm, site, "joint")
    else:
        reference, timer = measured(src.evaluate, p, norm, keys)
    trial, elapsed = measured(src.evaluate, p, norm, keys)
    detail = compare(reference, trial, p, adam, update)
    for value in (reference, trial):
        row = value[0]
        verify([e["key"] for e in row["examples"]] == [list(pair) for pair in keys], "B18 selected arm order")
        full = dict(**row, step=1, epoch=1, wall_s=0.0, cpu_s=0.0, norm=detail["norm"], update=detail["update"])
        fit.pair.check_row(full, 1, (1, keys), meta)
    return dict(
        **detail,
        keys=[list(pair) for pair in keys],
        years=meta["years"][site],
        reference=timer,
        execution=elapsed,
        reference_type="original_joint" if name in BASE else "repeated_update",
    )


def compare(reference, trial, p, adam, update):
    import jax

    first, old, prior = reference
    row, g, extra = trial
    gap = oracle.gap
    independent = oracle.numpy_terms(extra["obs"], extra["labels"])
    errors = {k: gap(row[k], independent[k]) for k in ("A", "B", "D")}
    terms = independent["term"]
    actual = np.asarray([v["term"] for v in row["examples"]])
    loss = np.mean([v["loss"] for v in row["examples"]]) + terms[0] + terms[1:].mean()
    earlier = first["examples"]
    observed = row["examples"]
    a, b = (np.asarray([v["stats"] for v in group]) for group in (earlier, observed))
    counts = [4, 5, 6, 8]
    np.testing.assert_array_equal(a[:, counts], b[:, counts])
    for x, y in zip(prior["obs"], extra["obs"], strict=True):
        np.testing.assert_array_equal(np.sign(x[:, 0]), np.sign(y[:, 0]))
    first_step = jax.block_until_ready(update(p, adam, old))
    second_step = jax.block_until_ready(update(p, adam, g))
    fit.pair.finite((first_step, second_step, g, old))
    errors.update(
        loss=max(gap(row["loss"], loss), gap(first["loss"], row["loss"])),
        smooth=gap(actual, terms),
        scales=gap(np.asarray(row["scales"]), independent["scales"]),
        adjoint=max(gap(extra["adj"], independent["adj"]), gap(prior["adj"], extra["adj"])),
        daily=gap(prior["obs"], extra["obs"]),
        labels=gap(prior["labels"], extra["labels"]),
        gradients=gap(prior["grads"], extra["grads"]),
        gradient=gap(old, g),
        adam=gap(first_step, second_step),
        counts=gap(a[:, counts], b[:, counts]),
        statistics=gap(a, b),
        parts=gap([r["parts"] for r in earlier], [r["parts"] for r in observed]),
    )
    verify(set(errors) == set(FIELDS), "incomplete B18 checks")
    return dict(
        errors=errors,
        max_abs=max(errors.values()),
        discrete_equal=True,
        norm=float(second_step[-2]),
        update=float(second_step[-1]),
        base_repeat=row["base_repeat"],
        cotangent_norm=row["cotangent_norm"],
    )


def validate(checks, tasks, contract):
    expected = comparisons(tasks, contract)
    verify(set(checks) == set(expected), "B18 control grid")
    for name, keys in expected.items():
        r = checks[name]
        verify(
            r["keys"] == [list(pair) for pair in keys]
            and r["years"] == contract["years"][keys[0][0]]
            and r["reference_type"] == ("original_joint" if name in BASE else "repeated_update")
            and r["discrete_equal"] is True
            and set(r["errors"]) == set(FIELDS)
            and r["errors"]["counts"] == 0
            and all(0 <= v <= oracle.ATOL for v in r["errors"].values())
            and r["max_abs"] == max(r["errors"].values())
            and 0 <= r["base_repeat"] <= oracle.ATOL
            and all(np.isfinite(r[k]) and r[k] > 0 for k in ("norm", "update", "cotangent_norm")),
            "B18 control evidence",
        )


def checked(path, seed, contract, spec, tasks):
    digest = sha(path / "run.json")
    r = read_json(path / "run.json", digest)
    verify(
        read_json(path / "complete.json") == dict(run=digest)
        and not (path / "failure.json").exists()
        and r["physics"] == fit.replay.PHYSICS
        and r["contract"] == dict(contract, control=True, control_report=None)
        and r["source"] == contract["source"]
        and r["starting"] == spec["starting"]
        and r["control"] is True
        and r["rotation"] == "rotate"
        and r["network"] == spec["network"]
        and r["contract"]["seed"] == seed
        and r["runtime"] == spec["expected_runtime"]
        and r["backend"] == "cpu"
        and r["precision"] == "float64"
        and r["initial"] == spec["initial"]
        and set(r["checkpoints"]) == {"0"}
        and all(r["checkpoints"]["0"][k] == v for k, v in spec["initial"].items()),
        "B18 control identity",
    )
    validate(r["checks"], tasks, contract)
    fit.pair.old.batch.check_files(path, r)
    return digest


def run(args):
    import jax

    path = args.output
    verify(path.resolve() == fit.location(args.root, "control", args.seed).resolve(), "B18 control directory")
    src = fit.Source(args, control=True)
    path.mkdir(parents=True, exist_ok=False)
    r = src.record
    r["checks"] = {}
    try:
        p, norm, state, update = src.initial()
        name, opt = fit.window_fit.ck_files(0)
        r["checkpoints"]["0"] = dict(
            file=name,
            optimizer=opt,
            sha=fit.shared_fit.fit.save(path / name, p, norm),
            optimizer_sha=fit.shared_fit.save_tree(path / opt, state),
        )
        jax.tree.map(np.testing.assert_array_equal, (p, norm, state), fit.parents.restore(path, r, 0))
        verify(all(r["checkpoints"]["0"][k] == v for k, v in r["initial"].items()), "B18 initial state")
        src.prepare(p, norm)
        for key, keys in comparisons(src.tasks, r["contract"]).items():
            result = run_update(src, p, norm, state, update, key, keys)
            r["checks"][key] = result
            r.update(**src.info())
            write(path / "run.json", r)
            print(key, args.seed, result["max_abs"], result["update"], r["cpu_s"], flush=True)
        validate(r["checks"], src.tasks, r["contract"])
        verify(r["source"] == scripts(fit.SOURCES), "B18 changed source")
        r.update(**src.info())
        write(path / "run.json", r)
        write(path / "complete.json", dict(run=sha(path / "run.json")))
        print("complete", args.seed, src.info(), flush=True)
    except Exception as exc:
        write(path / "failure.json", dict(reason=repr(exc), checks=r["checks"], **src.info()))
        raise


if __name__ == "__main__":
    run(fit.options(control=True))
