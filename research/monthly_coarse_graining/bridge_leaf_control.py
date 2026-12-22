"""B24b: compare zero-weight gradients to B10, check both new losses and paired cotangents."""

from time import perf_counter, process_time

import numpy as np

from . import bridge_direction_control as comparison
from . import bridge_leaf_fit as fit
from .compact_audit import read_json, sha
from .compact_run import measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

pair, leaf = fit.pair, fit.leaf


def carbon_view(trial):
    info, gradient, extra = trial
    carbon = dict(extra)
    for k in ("obs", "labels"):
        carbon[k] = [a[:, :6] for a in extra[k]]
    carbon["adj"] = extra["adj"][:, :6]
    return info, gradient, carbon


def audit(src, old, p, norm, adam, update, site):
    import jax

    previous, elapsed = measured(old.station, p, norm, site, "joint")
    baseline, timer = measured(src.evaluate, p, norm, site, "control")
    control = comparison.compare(previous, carbon_view(baseline), p, adam, update)
    results = {"control": dict(leaf=baseline[0]["leaf"], elapsed=timer)}
    verify(not np.any(baseline[2]["adj"][:, 6]), "B24b zero coefficient leaves no LAI adjoint")
    gap = comparison.oracle.gap
    for name in ("leaf", "leaf_pair"):
        current, timing = measured(src.evaluate, p, norm, site, name)
        row, g, extra = current
        # Changing weights of loss terms must not change any forward trajectory.
        errors = {k: gap(extra[k], baseline[2][k]) for k in ("obs", "labels")}
        errors["carbon_adjoint"] = gap(extra["adj"][:, :6], previous[2]["adj"])
        for k in ("level", "response", "lai_mae", "wrong_days"):
            errors[k] = gap(row["leaf"][k], baseline[0]["leaf"][k])
        for x, z in zip(extra["obs"], baseline[2]["obs"], strict=True):
            np.testing.assert_array_equal(np.sign(x[:, 0]), np.sign(z[:, 0]))
        step = jax.block_until_ready(update(p, adam, g))
        pair.finite(step)
        difference = float(
            np.sqrt(
                sum(np.sum((a - b) ** 2) for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(baseline[1]), strict=True))
            )
        )
        results[name] = dict(
            leaf=row["leaf"],
            elapsed=timing,
            errors=errors,
            gradient_change=difference,
            norm=float(step[-2]),
            update=float(step[-1]),
        )
    return dict(site=site, years=src.years[site], old=elapsed, comparison=control, experiments=results)


def validate(checks, tasks, years):
    expected = pair.representatives(tasks, years)
    verify(set(checks) == set(expected) == {"6", "24"}, "B24b control windows")
    for n, site in expected.items():
        item = checks[n]
        c = item["comparison"]
        verify(
            item["site"] == site
            and item["years"] == int(n)
            and c["discrete_equal"] is True
            and c["errors"]["counts"] == 0
            and set(c["errors"]) == set(comparison.FIELDS)
            and max(c["errors"].values()) == c["max_abs"] <= fit.ATOL
            and all(np.isfinite(x) and x >= 0 for x in c["errors"].values())
            and set(item["experiments"]) == set(leaf.WEIGHTS),
            "B24b B10 identity",
        )
        for name, entry in item["experiments"].items():
            q = entry["leaf"]
            verify(
                q["mode"] == name
                and set(q["checks"]) == {"level", "response", "adjoint", "objective", "dawn"}
                and all(0 <= v <= fit.ATOL for v in q["checks"].values())
                and q["adjoint_norm"] >= 0
                and (q["adjoint_norm"] > 0) == (name == "leaf_pair")
                and (q["added"] > 0) == (name != "control"),
                "B24b actual supervision proof",
            )
            if name != "control":
                verify(
                    set(entry["errors"])
                    == {"obs", "labels", "level", "response", "wrong_days", "carbon_adjoint", "lai_mae"}
                    and all(0 <= v <= fit.ATOL for v in entry["errors"].values())
                    and all(np.isfinite(entry[k]) and entry[k] > 0 for k in ("gradient_change", "norm", "update")),
                    "B24b checked derivatives",
                )


def checked(path, contract, spec, tasks):
    digest = sha(path / "run.json")
    r = read_json(path / "run.json", digest)
    expected = dict(contract, control=True, control_report=None, leaf_mode="control", leaf_weights=[0, 0])
    verify(
        read_json(path / "complete.json") == dict(run=digest)
        and not (path / "failure.json").exists()
        and r["contract"] == expected
        and r["source"] == contract["source"]
        and r["starting"] == spec["starting"]
        and r["control"] is True
        and r["runtime"] == spec["expected_runtime"]
        and r["network"] == spec["network"]
        and r["physics"] == pair.replay.PHYSICS
        and r["backend"] == "cpu"
        and r["precision"] == "float64"
        and r["initial"] == spec["initial"]
        and set(r["checkpoints"]) == {"0"}
        and all(r["checkpoints"]["0"][k] == v for k, v in r["initial"].items()),
        "B24b control receipt",
    )
    validate(r["checks"], tasks, contract["years"])
    pair.old.batch.check_files(path, r)
    return digest


class Original(pair.Source):
    def __init__(self, src):
        # Same input catalog, unmodified B10 data loader, compiled step and adjoints.
        self.start, self.c = perf_counter(), process_time()
        self.cpu, self.proc, self.runtime = src.cpu, src.proc, src.runtime
        self.dataset, self.years, self.tasks = src.dataset, src.years, src.tasks
        self.pre = False
        self.kernels = {}
        self.record = dict(builds={})


def run(args):
    path = args.output
    verify(
        args.name == "control" and path.resolve() == fit.location(args.root, "control", args.seed).resolve(),
        "B24b control location",
    )
    src = fit.Source(args)
    r = src.record
    path.mkdir(parents=True, exist_ok=False)
    r["checks"] = {}
    try:
        p, norm, adam, update = src.initial()
        fit.checkpoint(src, path, 0, p, norm, adam)
        old = Original(src)
        old.prepare(p, norm)
        r["original_builds"] = old.record["builds"]
        src.prepare(p, norm)
        for n, site in pair.representatives(src.tasks, src.years).items():
            result = audit(src, old, p, norm, adam, update, site)
            r["checks"][n] = result
            r.update(**src.info())
            write(path / "run.json", r)
            print(args.seed, site, n, result["comparison"]["max_abs"], src.info(), flush=True)
        validate(r["checks"], src.tasks, src.years)
        verify(r["source"] == scripts(fit.SOURCES) and sha(leaf.PLAN) == leaf.PLAN_SHA, "B24b unchanged source")
        r.update(**src.info())
        write(path / "run.json", r)
        write(path / "complete.json", dict(run=sha(path / "run.json")))
        print("complete", args.seed, src.info(), flush=True)
    except Exception as exc:
        write(path / "failure.json", dict(reason=repr(exc), checks=r["checks"], **src.info()))
        raise


if __name__ == "__main__":
    run(fit.options(control=True))
