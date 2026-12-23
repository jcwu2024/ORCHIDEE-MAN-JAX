"""D3 fit receipts and input preparation, separate from the physical teacher publication."""

import argparse
import json
import re
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

from . import large_cost as cost
from . import large_data as data
from . import large_schedule as plan
from . import teacher50_store as store
from . import teacher_bulk as bulk
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PROTOCOL = "749bada319d3870025e6ce61268d51c4665131a1461e4af0123d4314acd77491"
OUT = bulk.inventory.BASE / "large_f660541f"
SOURCES = tuple(dict.fromkeys((*cost.SOURCES, *data.SOURCES, "large_schedule", "large_run")))


def contract(root):
    store.origin.verified(bulk.HERE / "LARGE_FIT_PROTOCOL.md", PROTOCOL)
    cost.check_run(root)
    return dict(protocol=PROTOCOL, gate=cost.GATE, cost=cost.PROTOCOL, teacher=bulk.contract(), seed=plan.SEED)


def base(root, cohort, model):
    verify(cohort in plan.MODELS and (model is None or model in plan.MODELS[cohort]), "outside model comparison")
    group = root / OUT / cohort
    return group if model is None else group / model


def successful(root, cohort, model, stage):
    parent = base(root, cohort, model)
    found = [p for p in parent.glob(stage + "-[0-9][0-9]") if (p / "complete.json").is_file()]
    verify(len(found) == 1, "require a single completed " + stage)
    return found[0]


def read(root, cohort, model, stage, sources, *, pin=None):
    folder = successful(root, cohort, model, stage)
    r, digest = store.sealed(folder, pin)
    verify(
        (r["cohort"], r["model"], r["stage"]) == (cohort, model, stage)
        and r["contract"] == contract(root)
        and r["backend"] == "cpu"
        and r["precision"] == "float64"
        and r["runtime"]["x64"]
        and r["runtime"]["source_sha256"] == store.PACKAGE
        and r["physics"] == store.native.PHYSICS,
        "changed D3 identity",
    )
    verify(r["source"] == scripts(sources), "changed D3 modules")
    launched = json.loads((folder / "inputs.json").read_bytes())
    verify(all(r.get(k) == v for k, v in launched.items()), "changed launch receipt")
    return folder, r, digest


def options(doc, stages):
    p = argparse.ArgumentParser(description=doc)
    for key in ("root", "cache", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--cohort", choices=tuple(plan.MODELS), required=True)
    p.add_argument("--stage", choices=stages, required=True)
    p.add_argument("--release", required=True, help="digest of the selected teacher release")
    p.add_argument("--model", choices=tuple(cost.COUNTS), required="prepare" not in stages)
    return p


def job(args, sources, work):
    t = perf_counter(), process_time()
    folder = args.output
    parent = base(args.root, args.cohort, args.model)
    verify(
        folder.resolve().parent == parent.resolve()
        and re.fullmatch(re.escape(args.stage) + r"-\d{2}", folder.name)
        and not any((p / "complete.json").is_file() for p in parent.glob(args.stage + "-[0-9][0-9]")),
        "unexpected path or completed stage",
    )
    folder.mkdir(parents=True, exist_ok=False)
    r = dict(cohort=args.cohort, model=args.model, stage=args.stage, release=args.release)
    proc = None
    try:
        proc, ident = runtime(args)
        r.update(identity(args), runtime=ident, contract=contract(args.root), source=scripts(sources))
        verify(
            r["physics"] == store.native.PHYSICS
            and ident["source_sha256"] == store.PACKAGE
            and Path(r["module"]).resolve().parents[1] == bulk.HERE.resolve().parents[1],
            "D3 physical delivery",
        )
        subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(folder / "inputs.json", r)
        work(args, r)
        verify(r["source"] == scripts(sources) and r["contract"] == contract(args.root), "inputs changed")
        r.update(**store.elapsed(t), peak_mib=proc.memory_info().peak_wset / 2**20)
        pin = store.seal(folder, r)
        print("complete", args.cohort, args.model, args.stage, pin, r["wall_s"], r["cpu_s"], r["peak_mib"], flush=True)
        return pin
    except BaseException as exc:
        r.update(**store.elapsed(t), reason=str(exc), traceback=traceback.format_exc(), error_type=type(exc).__name__)
        if proc is not None:
            r["peak_mib"] = proc.memory_info().peak_wset / 2**20
        write(folder / "failure.json", r)
        raise


def preparation(args, record):
    verify(args.model is None and args.stage == "prepare", "shared preparation")
    dataset = data.Dataset(args.root, args.cohort, args.release)
    planned = {kind: plan.describe(dataset.roster, kind) for kind in plan.PASSES}
    record.update(roster=dataset.roster, schedules=planned)
    record["verified"] = dataset.prepare()
    verify(dataset.roster == data.Dataset(args.root, args.cohort, args.release).roster, "changed teacher")
    print("roster", len(dataset.sites), record["verified"]["examples"], record["verified"]["years"], flush=True)


def prepared(root, cohort, release, pin=None):
    _, r, digest = read(root, cohort, None, "prepare", SOURCES, pin=pin)
    dataset = data.Dataset(root, cohort, release)
    check = r["verified"]
    schedules = {kind: plan.describe(dataset.roster, kind) for kind in plan.PASSES}
    verify(
        check["release"] == r["release"] == release
        and check["cohort"] == cohort
        and tuple(check["sites"]) == dataset.sites
        and r["roster"] == dataset.roster
        and check["examples"] == sum(len(data.arms(v)) for v in dataset.roster.values())
        and r["schedules"] == schedules,
        "unverified examples",
    )
    return dataset, data.restore(check["norm"]), digest


if __name__ == "__main__":
    args = options(__doc__, ["prepare"]).parse_args()
    verify(args.model is None, "use shared preparation")
    job(args, SOURCES, preparation)
