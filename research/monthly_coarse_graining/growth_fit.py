"""D4. Exactly nine additional joint passes from the two P3 Adam checkpoints."""

from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import compact_run, large_check, shared_fit
from . import growth_plan as plan
from . import growth_run as run
from . import large_checkpoint as ck
from . import large_fit as fit
from . import large_run as d3
from . import large_training_report as audit
from .delivery_capture import verify

SOURCES = (*fit.SOURCES, "large_training_report", "growth_plan", "growth_run", "growth_fit")
SUFFIX = "cc8494ca37743582649cafc836f4dec052ccd1aec303714c1e082f8444bffb5b"
OFFSET = 702


def adam_step(state, expected):
    import jax

    counts = [int(x) for x in jax.tree.leaves(state) if x.shape == () and x.dtype.kind in "iu"]
    verify(counts == [expected], "unexpected Adam step")


def start(root, model, runtime):
    """Authenticate from the tracked D3 manifest through the network AND both Adam moments."""
    import jax

    verify(model in plan.MODELS, "outside continuation")
    manifest = plan.manifest()
    prior = manifest["models"]["P3-" + model]["training"]["joint"]
    old, r, pin = fit.stage_record(root, "P3", model, "joint", prior["report"])
    ds, norm, prepare = d3.prepared(root, "P3", manifest["release"], r["prepare"])
    verify(
        r["release"] == manifest["release"] and runtime == r["runtime"]
        and r["completed"] == OFFSET and r["rate"] == large_check.RATE["joint"] == 0.00025
        and r["admission"] == fit.gate(root, model, runtime),
        "prior fit, runtime or learning rate",
    )
    history = ck.history(old, OFFSET, prior["history"])
    audit.validate(history, ds.roster, "joint")
    verify(r["binding"] == fit.binding(r) and ck.fingerprint(history) == r["last"]["history"], "prior history")
    p, loaded, stamp = fit.weights(root, "P3", model, pin=pin)
    jax.tree.map(np.testing.assert_array_equal, loaded, norm)
    verify(stamp == prior["final"] and prepare == stamp["prepare"], "wrong D3 endpoint")
    init, update = shared_fit.optimizer(r["rate"])
    path = old / ck.name(OFFSET)
    sealed, _ = d3.store.sealed(path, r["last"]["digest"])
    verify(all(r["last"][k] == v for k, v in sealed.items()), "Adam seal")
    moments = shared_fit.load_tree(path / "adam.npz", sealed["adam"], init(p))
    adam_step(moments, OFFSET)
    return ds, p, loaded, moments, init, update, stamp, r


def work(args, r):
    import jax

    ds, p, norm, moments, init, update, prior, old = start(args.root, args.model, r["runtime"])
    steps = plan.extension(ds.roster)
    verify(plan.plan.fingerprint(steps) == SUFFIX, "wrong next samples")
    r.update({k: old[k] for k in ("release", "prepare", "admission", "parameters", "rate", "norm")})
    r.update(
        previous=dict(terminal=prior, adam=old["last"]["adam"], checkpoint=old["last"]["digest"]),
        schedule=dict(phase="joint", first_pass=10, passes=9, steps=len(steps), years=23526, schedule=SUFFIX),
        builds={}, checkpoints={},
    )
    r["binding"] = fit.binding(r)
    signature = ck.fingerprint(r["binding"])
    history = []
    if args.resume is not None:
        folder = args.resume.resolve()
        verify(
            folder.parent == args.output.resolve().parent and folder.name.startswith("fit-")
            and folder != args.output.resolve() and args.resume_pin, "invalid continuation attempt",
        )
        p, moments, history = ck.resume(folder, args.resume_pin, signature, args.model, norm, init, steps)
        r["resumed"] = dict(source=folder.name, checkpoint=args.resume_pin, step=len(history))
    else:
        verify(args.resume_pin is None, "unpaired resume pin")
    offset = len(history)
    grad = jax.value_and_grad(large_check.objective("joint"), has_aux=True)
    exes = {}

    def save(i):
        adam_step(moments, OFFSET + i)
        item = ck.save(args.output, signature, i, p, norm, moments, history)
        if i == 0:
            # The seed checkpoint is archived again, without taking even a discarded update.
            for field in ("network", "adam"):
                verify(item[field] == old["last"][field], "initial arrays differ: " + field)
        r["checkpoints"][str(i)] = item["digest"]
        r.update(last=item, completed=i, global_step=OFFSET + i)
        print(args.model, i, len(steps), history[-1]["loss"] if i else 0, item["digest"], flush=True)

    with (args.output / "history.jsonl").open("x", encoding="utf8") as stream:
        for row in history:
            ck.append(stream, row)
        save(offset)
        for i, key in enumerate(steps[offset:], offset + 1):
            cycle, site, arm = key
            tick = perf_counter(), process_time()
            r["active"] = dict(step=i, key=key)
            x = ds.sample(site, arm)
            n = len(x.obs)
            verify(n == 365 * (ds.roster[site]["last"] - 1960), "window length")
            batch = jax.block_until_ready(jax.device_put(x.item("joint")))
            del x
            io = d3.store.elapsed(tick)
            if n not in exes:
                exes[n], build = compact_run.compile_checked(grad, p, norm, *batch)
                r["builds"][str(n)] = build
                print(args.model, n, "compiled", build, flush=True)
                if psutil.virtual_memory().available < build["temp_bytes"] + 3 * 2**30:
                    raise MemoryError("insufficient trajectory margin")
            p, moments, stats = fit.advance("joint", update, exes[n], p, norm, moments, batch)
            del batch
            row = dict(step=i, key=list(key), days=n, read=io, **stats, **d3.store.elapsed(tick))
            ck.append(stream, row)
            history.append(row)
            del r["active"]
            if i == 1 or i == len(steps) or i % fit.INTERVAL == 0 or steps[i][0] != cycle:
                save(i)
    verify(ck.history(args.output, len(steps), r["last"]["history"]) == history, "history readback")
    r["trained_years"] = sum(row["days"] // 365 for row in history)
    verify(r["trained_years"] == r["schedule"]["years"] and r["global_step"] == 1404, "exposure")
    renewed, _, _ = d3.prepared(args.root, "P3", r["release"], r["prepare"])
    verify(renewed.roster == ds.roster, "changed training roster")
    audit.check_files(args.output, r, history)


if __name__ == "__main__":
    parser = run.options(__doc__, plan.MODELS)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-pin")
    run.job(parser.parse_args(), "fit", SOURCES, work)
