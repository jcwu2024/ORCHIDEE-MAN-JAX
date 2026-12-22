"""B23 equivalence to the frozen B10 prefix, representative windows and paired CO2 updates."""

import numpy as np

from . import bridge_direction_control as comparison
from . import bridge_enrich_fit as fit
from . import bridge_pair_control as oracle
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

ROW = (
    "scales",
    "base_repeat",
    "cotangent_norm",
    "loss",
    "original",
    "smooth_B",
    "smooth_D",
    "A",
    "B",
    "D",
    "norm",
    "update",
)
SAMPLE = ("loss", "parts", "stats", "years", "term", "trajectory", "error")


def comparisons(tasks, contract):
    """The first five steps are sequential. Add missing window lengths and one elevated batch at the initial state."""
    entries = {f"step_{i}": (i, keys[0][0], 1.0) for i, (_, keys) in enumerate(tasks[:5], 1)}
    seen = {contract["years"][site] for _, site, _ in entries.values()}
    for n, site in fit.pair.representatives(tasks, contract["years"]).items():
        if int(n) not in seen:
            entries[f"original_{n}"] = (0, site, 1.0)
    entries["high"] = (0, contract["rotated_sites"][0], fit.HIGH)
    return entries


def history_error(row, baseline):
    verify(
        row["step"] == baseline["step"]
        and row["epoch"] == baseline["epoch"]
        and len(row["examples"]) == len(baseline["examples"]) == 5,
        "B23 reference step",
    )
    worst = max(oracle.gap(row[k], baseline[k]) for k in ROW)
    for before, after in zip(baseline["examples"], row["examples"], strict=True):
        verify(before["key"] == after["key"], "B23 B10 reference arm order")
        counts = [4, 5, 6, 8]
        np.testing.assert_array_equal(np.asarray(before["stats"])[counts], np.asarray(after["stats"])[counts])
        worst = max(worst, *(oracle.gap(before[k], after[k]) for k in SAMPLE))
    return worst


def run_update(src, p, norm, adam, update, item, historical):
    import jax

    step, site, factor = item
    meta = src.spec["contract"]
    if factor == 1.0:
        initial, timer = measured(src.station, p, norm, site, "joint")
    else:
        initial, timer = measured(fit.Exposure(src, site, factor).evaluate, p, norm)
    trial, elapsed = measured(fit.Exposure(src, site, factor).evaluate, p, norm)
    detail = comparison.compare(initial, trial, p, adam, update)
    keys = [(site, arm) for arm in fit.SLOTS]
    row = dict(**trial[0], step=step or 1, epoch=1, wall_s=0.0, cpu_s=0.0, norm=detail["norm"], update=detail["update"])
    fit.pair.check_row(row, step or 1, (1, keys), meta)
    fit.check_concentration(row, (1, site, factor), src.years)
    delta = history_error(row, historical[step - 1]) if step else None
    new_p, new_state, _, _ = jax.block_until_ready(update(p, adam, trial[1]))
    result = dict(
        **detail,
        site=site,
        step=step,
        keys=[list(pair) for pair in keys],
        factor=factor,
        co2=row["co2"],
        years=src.years[site],
        reference=timer,
        execution=elapsed,
        history_max_abs=delta,
        reference_type="original_joint" if factor == 1.0 else "repeated_update",
    )
    return result, new_p, new_state


def validate(checks, tasks, contract):
    expected = comparisons(tasks, contract)
    verify(set(checks) == set(expected), "B23 control grid")
    for name, (step, site, factor) in expected.items():
        r = checks[name]
        verify(
            r["site"] == site
            and r["step"] == step
            and r["factor"] == factor
            and r["keys"] == [[site, a] for a in fit.SLOTS]
            and r["years"] == contract["years"][site]
            and r["reference_type"] == ("original_joint" if factor == 1.0 else "repeated_update")
            and (0 <= r["history_max_abs"] <= oracle.ATOL if step else r["history_max_abs"] is None)
            and r["discrete_equal"] is True
            and set(r["errors"]) == set(comparison.FIELDS)
            and r["errors"]["counts"] == 0
            and all(0 <= v <= oracle.ATOL for v in r["errors"].values())
            and r["max_abs"] == max(r["errors"].values())
            and 0 <= r["base_repeat"] <= oracle.ATOL
            and all(np.isfinite(r[k]) and r[k] > 0 for k in ("norm", "update", "cotangent_norm")),
            "B23 control evidence",
        )
        fit.check_concentration(
            dict(r, epoch=1, examples=[dict(key=k) for k in r["keys"]]), (1, site, factor), contract["years"]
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
        and r["rotation"] == "enrich"
        and r["network"] == spec["network"]
        and r["contract"]["seed"] == seed
        and r["runtime"] == spec["expected_runtime"]
        and r["backend"] == "cpu"
        and r["precision"] == "float64"
        and r["initial"] == spec["initial"]
        and set(r["checkpoints"]) == {"0"}
        and all(r["checkpoints"]["0"][k] == v for k, v in spec["initial"].items()),
        "B23 control identity",
    )
    validate(r["checks"], tasks, contract)
    fit.pair.old.batch.check_files(path, r)
    return digest


def run(args):
    import jax

    path = args.output
    verify(path.resolve() == fit.location(args.root, "control", args.seed).resolve(), "B23 control directory")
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
        verify(all(r["checkpoints"]["0"][k] == v for k, v in r["initial"].items()), "B23 initial state")
        src.prepare(p, norm)
        initial = p, state
        joint = args.root / fit.pair.BASE / "fit/joint" / str(args.seed) / "run.json"
        historical = read_json(joint, fit.JOINT[args.seed])["history"][:5]
        for key, item in comparisons(src.tasks, r["contract"]).items():
            if not item[0]:
                p, state = initial
            result, p, state = run_update(src, p, norm, state, update, item, historical)
            r["checks"][key] = result
            r.update(**src.info())
            write(path / "run.json", r)
            print(key, args.seed, result["max_abs"], result["update"], r["cpu_s"], flush=True)
        validate(r["checks"], src.tasks, r["contract"])
        verify(r["source"] == scripts(fit.SOURCES), "B23 changed source")
        r.update(**src.info())
        write(path / "run.json", r)
        write(path / "complete.json", dict(run=sha(path / "run.json")))
        print("complete", args.seed, src.info(), flush=True)
    except Exception as exc:
        write(path / "failure.json", dict(reason=repr(exc), checks=r["checks"], **src.info()))
        raise


if __name__ == "__main__":
    run(fit.options(control=True))
