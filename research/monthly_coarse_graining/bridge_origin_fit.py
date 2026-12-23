"""D1 paired preflight, six-year conditional fit and uninterrupted joint fit."""

import argparse
import json
import traceback
from pathlib import Path
from time import perf_counter, process_time

from . import bridge_origin_check as pilot
from . import bridge_origin_data as data
from . import bridge_origin_teacher as t
from . import daily_joint, rooted_fit, shared_fit
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

EPOCHS = dict(conditional=20, joint=10)
SOURCES = tuple(
    dict.fromkeys(
        (
            *rooted_fit.SOURCES,
            *t.SOURCES,
            "checked_fit",
            "projection_fit",
            "signed_rooted",
            "training_probe",
            "negative_gpp",
            "bridge_origin_data",
            "bridge_origin_loss",
            "bridge_origin_check",
            "bridge_origin_fit",
        )
    )
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--group", required=True, choices=tuple(data.START))
    parser.add_argument("--stage", required=True, choices=("check", *EPOCHS))
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    verify((args.previous is None) == (args.stage == "check"), "previous stage")
    return args


def schedule(ds, stage):
    steps = list(shared_fit.steps(ds, EPOCHS[stage], data.NET["seed"], 2))
    verify(len(steps) == 8 * EPOCHS[stage], "update count")
    expected = sorted((site, arm) for site in data.SITES for arm in data.ARMS)
    for i in range(EPOCHS[stage]):
        chunk = steps[8 * i : 8 * (i + 1)]
        verify(
            [len(batch) for epoch, batch in chunk if epoch == i + 1] == [2] * 7 + [1]
            and sorted(key for _, batch in chunk for key in batch) == expected,
            "unbalanced epoch",
        )
    return steps


def sealed(folder, group, stage):
    seal = json.loads((folder / "complete.json").read_bytes())
    digest = seal["run"]
    r = json.loads(t.verified(folder / "run.json", digest))
    verify(
        not (folder / "failure.json").exists()
        and r["group"] == group
        and r["stage"] == stage
        and r["roster"]["protocol"] == t.PROTOCOL
        and r["network"] == data.NET
        and r["source"] == scripts(SOURCES)
        and r["physics"] == t.native.PHYSICS
        and r["backend"] == "cpu"
        and r["precision"] == "float64",
        "training record",
    )
    if stage == "check":
        verify(seal["updates"] == r["retained_updates"] == 0 and set(r["checks"]) == set(EPOCHS), "probe")
    else:
        n = EPOCHS[stage] * 8
        verify(seal["updates"] == r["completed"] == len(r["history"]) == n and r["parameters"] == 34512, "complete fit")
    return r, digest


def weights(folder, group, stage="joint"):
    from . import rooted_boundary

    r, digest = sealed(folder, group, stage)
    p, norm, stamp = rooted_boundary.load_fit(folder, r["completed"])
    verify(
        stamp["report"] == digest and stamp["weights"] == r["checkpoints"][str(r["completed"])]["sha"],
        "last checkpoint",
    )
    return p, norm, stamp


def initialize(dataset):
    import jax

    from . import rooted_boundary

    p = rooted_boundary.initialize(**data.NET)
    norm = jax.device_put(dataset.normalize())
    verify(sum(x.size for x in jax.tree.leaves(p)) == 34512, "M48 size")
    return p, norm


def run(args):
    start = perf_counter(), process_time()
    verify(not args.output.exists(), "new run only")
    stage, group = args.stage, args.group
    r = dict(stage=stage, group=group, network=data.NET, source=scripts(SOURCES))
    try:
        proc, ident = runtime(args)
        from . import rooted_boundary

        r.update(identity(args), runtime=ident, gate=t.GATE)
        verify(
            r["physics"] == t.native.PHYSICS
            and json.loads(t.verified(args.root / t.OUT / "runtime03/runtime.json", t.GATE))["passed"],
            "runtime gate",
        )
        kind = "joint" if stage == "joint" else "conditional"
        ds = data.Dataset(args.root, ident, group, kind)
        r.update(roster=ds.roster, days=ds.years * 365, arms=list(data.ARMS), kind="origin_" + kind)
        print("ready", group, stage, r["days"], proc.memory_info().peak_wset / 2**20, flush=True)
        if stage == "check":
            args.output.mkdir(parents=True, exist_ok=False)
            p, norm = initialize(ds)
            r.update(pilot.check(args.root, ident, group, p, norm))
            ds.recheck(args.root)
            verify(scripts(SOURCES) == r["source"], "pilot source changed")
            r.update(
                peak_mib=proc.memory_info().peak_wset / 2**20,
                wall_s=perf_counter() - start[0],
                cpu_s=process_time() - start[1],
            )
            write(args.output / "run.json", r)
            write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), updates=0))
            return
        previous = "conditional" if kind == "joint" else "check"
        before, digest = sealed(args.previous, group, previous)
        verify(before["runtime"] == ident, "previous runtime")
        for site, entry in ds.roster["sites"].items():
            original = before["roster"]["sites"][site]
            verify(all(original[k] == entry[k] for k in ("first", "case", "report", "labels")), "teacher change")
        if kind == "conditional":
            init = initialize(ds)
            r.update(starting=None, components=rooted_boundary.TERMS, summary=["supply_gate_misses", "support_misses"])
        else:
            p, norm, stamp = weights(args.previous, group, previous)
            init = p, norm
            r.update(
                starting=stamp,
                components=daily_joint.TERMS[:5] + rooted_boundary.TERMS,
                summary=daily_joint.SUMMARY + ("negative_days",),
            )
        args.seed, args.rate, args.batch, args.emphasis = data.NET["seed"], pilot.RATE[kind], 2, 1.0
        args.resume, args.save_every = None, 8
        steps = schedule(ds, kind)
        r.update(experiment=dict(previous=digest, protocol=t.PROTOCOL, epochs=EPOCHS[kind], group=group))

        def recheck():
            verify(sealed(args.previous, group, previous)[1] == digest, "previous stage changed")
            return ds.recheck(args.root)

        shared_fit.train(
            args,
            proc,
            r,
            ds,
            init,
            ds.get,
            pilot.objective(group, kind),
            steps,
            start,
            sources=SOURCES,
            recheck=recheck,
            restore=rooted_boundary.restore,
            load_fit=rooted_boundary.load_fit,
        )
        sealed(args.output, group, stage)
    except Exception:
        args.output.mkdir(parents=True, exist_ok=True)
        fail = args.output / "failure.json"
        info = json.loads(fail.read_bytes()) if fail.exists() else {}
        info.update(
            traceback=traceback.format_exc(),
            group=group,
            stage=stage,
            source=r["source"],
            wall_s=perf_counter() - start[0],
            cpu_s=process_time() - start[1],
        )
        write(fail, info)
        raise


if __name__ == "__main__":
    run(options())
