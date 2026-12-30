"""D16 B entry point for one separately authorized, frozen first epoch and evaluation.

No implicit split, weights, legacy reader or data search. A sample receipt is never a training permission.
"""

import argparse
import json
import os
import platform
import re
from pathlib import Path
from time import perf_counter

from .. import forge_pool
from ..delivery_capture import verify
from . import access, epoch, intake, packets, panel

STAGES = ("prepare", "train", "evaluate", "all")


def checked_metadata(path, context, step):
    raw = path.read_bytes()
    seal = json.loads(path.with_suffix(".receipt").read_bytes())
    verify(seal["context"] == context and seal["stage"] == step, "wrong run")
    return access.signed(raw, seal["sha256"])


def close(path, context, step, record):
    epoch.atomic(path, epoch.encode(record))
    seal = dict(context=context, stage=step, sha256=forge_pool.digest(path))
    epoch.atomic(path.with_suffix(".receipt"), epoch.encode(seal))
    verify(checked_metadata(path, context, step) == record, "artifact readback")


def validate(args):
    code = os.environ.get("ORCHIDEE_BENCH_GIT", "")
    verify(
        os.getenv("SLURM_JOB_ID")
        and os.getenv("D16_APPROVED_ASSIGNMENT") == args.group_sha
        and re.fullmatch("[0-9a-f]{40}", code)
        and code == args.code
        and code not in ("fa2231ed1c584db0edca6d62fd53370de46f311b", "a13da283025f08718539e7b6b75f59ace6777105")
        and not platform.node().startswith(("cln", "gln", "ibtest")),
        "later approved allocation and committed entry required",
    )
    parent = access.REMOTE.parent
    verify(
        args.home.parent.resolve(strict=True) == parent
        and not args.home.is_symlink()
        and re.fullmatch("hybrid-d16-run-[a-z0-9-]+", args.home.name),
        "isolated experiment",
    )
    verify(args.index.name == "index.json" and args.assignment != args.index, "supply an independent grouping")
    if args.resume:
        verify(args.home.is_dir() and not (args.home / "closed.receipt").exists(), "not open for resume")
    else:
        args.home.mkdir(exist_ok=False)
    return code


def run(a):
    code = validate(a)
    start = perf_counter()
    db, source = intake.open_store(a.rosters, a.index, a.index_sha, a.assignment, a.group_sha, probe=False)
    context = dict(
        code=code,
        group=a.group_sha,
        index=a.index_sha,
        protocol=forge_pool.digest(Path(__file__).with_name("FIRST.md")),
        batch=8,
        seed=101,
        native=panel.DEV_SHA if a.native else None,
    )
    ledger = a.home / "intake.json"
    if not ledger.with_suffix(".receipt").exists():
        verify(a.stage in ("all", "prepare"), "missing frozen enrollment")
        record = intake.freeze(db, source)
        close(ledger, context, "prepare", record)
    record = checked_metadata(ledger, context, "prepare")
    binding = intake.read_frozen(record, source)
    if a.stage == "prepare":
        return
    import jax

    if not hasattr(jax, "enable_x64"):
        jax.enable_x64 = jax.experimental.enable_x64
    from . import fit

    verify(
        jax.config.jax_enable_x64 and len(jax.devices()) == 1 and not jax.config.jax_disable_jit,
        "single-device binary64",
    )
    reader = packets.TrainingReader(db, binding["windows"], record["normalization"])
    engine = fit.Engine(reader)
    cfg = dict(**binding, epoch=0, batch=context["batch"])
    folder = a.home / "fit"
    if a.stage == "evaluate":
        template, token = fit.fresh("epoch", cfg)
        state, history, remaining = epoch.restore(folder, token, template)
        verify(not remaining, "incomplete epoch")
        plan = epoch.schedule("epoch", cfg)
        report = dict(
            binding=token, final=epoch.state_id(state), remaining=0, summary=epoch.summary(plan["order"], history)
        )
    else:
        state, _, report = fit.train(engine, reader, "epoch", cfg, folder, resume=(folder / "head.json").exists())
    verify(report["summary"]["updates"] > 0, "all batches rejected")
    if a.stage == "train":
        return
    result = panel.evaluate(db, engine, state, report, a.home, a.native)
    close(
        a.home / "closed.json",
        context,
        "evaluate",
        dict(
            final=report["final"],
            fit=report["summary"],
            endpoint=forge_pool.digest(folder / "head.json"),
            development=forge_pool.digest(a.home / "development.json"),
            result=result["summary"],
            last_invocation_s=perf_counter() - start,
        ),
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("rosters", "index", "assignment", "home"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("index-sha", "group-sha", "code"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--native", type=Path, help="Optional verified public development annual.tsv")
    p.add_argument("--stage", choices=STAGES, default="all")
    p.add_argument("--resume", action="store_true", help="Also required between completed stages in the same home")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
