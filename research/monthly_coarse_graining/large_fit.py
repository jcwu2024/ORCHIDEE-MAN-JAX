"""D3 matched fresh training with one native full-trajectory gradient per update."""

from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from . import compact_run, large_check, shared_fit
from . import large_checkpoint as ck
from . import large_cost as cost
from . import large_data as data
from . import large_run as run
from . import large_schedule as plan
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_inputs as source
from .delivery_capture import verify
from .fit_horizon import write

SOURCES = (*run.SOURCES, "large_checkpoint", "large_fit")
INTERVAL = 24


def gate(root, model, ident):
    """The exact network, complete-update evidence and calibration runtime must all match."""
    proof = {}
    for kind in cost.KINDS:
        stage = f"cost-{model}-{kind}"
        row, pin = bulk.receipt(source.successful(root, cost.SITE, stage), stage, cost.SITE, cost.SOURCES)
        verify(
            row["protocol"] == cost.PROTOCOL
            and row["architecture"] == model
            and row["runtime"] == ident
            and row["parameters"] == cost.COUNTS[model]
            and row["seed"] == plan.SEED,
            "cost identity",
        )
        if kind != "probe":
            verify(row["probe"] == proof["probe"], "unmatched two-year probe")
        if kind in plan.PASSES:
            verify(row["days"] == 12775 and len(row["optimizer"]["history"]) == 4, "35-year updates")
        if kind == "speed":
            verify(
                row["speed"]["status"] == "ok"
                and row["speed"]["days"] == 18250
                and row["speed"]["signed"]["duality"]["passed"],
                "50-year derivative",
            )
        proof[kind] = pin
    return proof


def check(folder, record, ds, p, norm):
    """Two-year Adam and directional checks using this cohort's actual normalization."""
    import jax

    short = large_check.prefix(ds.sample(cost.SITE, "base"), 2)
    record.update(checks={}, references={}, retained_updates=0)

    def capture(grad, loss, gn, build, timing):
        key = record["active"]
        values = {str(i): np.asarray(x) for i, x in enumerate(jax.tree.leaves(grad))}
        pin = store.saved(folder / (key + "-grad.npz"), values)
        value = dict(gradient=pin, loss=loss, norm=gn, build=build, timing=timing)
        record["references"][key] = value
        write(folder / (key + "-reverse.json"), value)

    for kind in plan.PASSES:
        record["active"] = kind
        r = large_check.compare(p, norm, short.item(kind), kind, capture=capture)
        record["checks"][kind] = r
        print(kind, r["loss"], r["grad_norm"], r["jvp"], r["fd"], flush=True)
        del record["active"]


def stage_record(root, cohort, model, kind, digest=None):
    folder, r, pin = run.read(root, cohort, model, kind, SOURCES, pin=digest)
    if kind == "check":
        verify(tuple(r["checks"]) == tuple(plan.PASSES) and r["retained_updates"] == 0, "initial gradient checks")
    else:
        verify(
            r["schedule"]["phase"] == kind
            and r["completed"] == r["schedule"]["steps"]
            and r["completed"] == r["last"]["step"]
            and r["last"]["signature"] == ck.fingerprint(r["binding"]),
            "incomplete fit",
        )
    return folder, r, pin


def weights(root, cohort, model, kind="joint", *, pin=None):
    verify(kind in plan.PASSES, "no retained probe weights")
    folder, r, digest = stage_record(root, cohort, model, kind, pin)
    norm = data.restore(r["norm"])
    p, stamp = ck.load(folder, r["last"]["digest"], ck.fingerprint(r["binding"]), r["completed"], model, norm)
    verify(stamp["network"] == r["last"]["network"], "altered network archive")
    return (
        p,
        norm,
        dict(
            model=model,
            cohort=cohort,
            report=digest,
            step=r["completed"],
            weights=stamp["network"],
            release=r["release"],
            prepare=r["prepare"],
        ),
    )


def binding(record):
    keys = (
        "contract",
        "source",
        "runtime",
        "cohort",
        "model",
        "stage",
        "release",
        "prepare",
        "previous",
        "admission",
        "norm",
        "schedule",
        "rate",
        "parameters",
    )
    return {k: record[k] for k in keys}


def advance(fn, update, exe, p, norm, moments, batch):
    import jax

    ((loss, (parts, summary)), g), dt = compact_run.execute(exe, p, norm, *batch)
    p, moments, gn, dn = jax.block_until_ready(update(p, moments, g))
    verify(
        len(parts) == (10 if fn == "conditional" else 15)
        and all(np.isfinite(x).all() for x in jax.tree.leaves((loss, parts, summary, gn, dn, p, moments))),
        "nonfinite trajectory or optimizer",
    )
    if fn == "joint":
        verify(float(summary[7]) < 1e-8, "joint daily carbon closure")
    stats = dict(
        loss=float(loss),
        terms=parts.tolist(),
        summary=summary.tolist(),
        grad_norm=float(gn),
        update_norm=float(dn),
        compute=dt,
    )
    return p, moments, stats


def train(args, record, ds, p, norm):
    import jax

    kind = args.stage
    steps = plan.schedule(ds.roster, kind)
    record.update(schedule=plan.describe(ds.roster, kind), rate=large_check.RATE[kind], builds={}, checkpoints={})
    record["binding"] = binding(record)
    signature = ck.fingerprint(record["binding"])
    init, update = shared_fit.optimizer(record["rate"])
    folder = args.output
    history = []
    if args.resume is not None:
        verify(
            args.resume.resolve().parent == folder.resolve().parent
            and args.resume.name.startswith(kind + "-")
            and args.resume.resolve() != folder.resolve()
            and args.resume_pin,
            "invalid attempt for continuation",
        )
        p, moments, history = ck.resume(args.resume, args.resume_pin, signature, args.model, norm, init, steps)
        record["resumed"] = dict(source=args.resume.name, checkpoint=args.resume_pin, step=len(history))
    else:
        verify(args.resume_pin is None, "missing attempt")
        moments = init(p)
    offset = len(history)
    exes = {}
    grad = jax.value_and_grad(large_check.objective(kind), has_aux=True)
    proc = psutil.Process()

    def save(i):
        item = ck.save(folder, signature, i, p, norm, moments, history)
        record["checkpoints"][str(i)] = item["digest"]
        record.update(last=item, completed=i)
        print(
            args.cohort,
            args.model,
            kind,
            i,
            len(steps),
            history[-1]["loss"] if i else 0,
            round(proc.memory_info().peak_wset / 2**20),
            item["digest"],
            flush=True,
        )

    with (folder / "history.jsonl").open("x", encoding="utf8") as output:
        for row in history:
            ck.append(output, row)
        save(offset)
        for i, key in enumerate(steps[offset:], offset + 1):
            cycle, site, arm = key
            start = perf_counter(), process_time()
            record["active"] = dict(step=i, key=key)
            item = ds.sample(site, arm)
            n = len(item.obs)
            verify(n == 365 * (ds.roster[site]["last"] - 1960), "unexpected training length")
            batch = jax.block_until_ready(jax.device_put(item.item(kind)))
            del item
            io = store.elapsed(start)
            if n not in exes:
                exes[n], build = compact_run.compile_checked(grad, p, norm, *batch)
                record["builds"][str(n)] = build
                print(args.model, kind, n, "compile", build, flush=True)
                if psutil.virtual_memory().available < build["temp_bytes"] + 3 * 2**30:
                    raise MemoryError("training memory margin insufficient for additional trajectory")
            p, moments, stats = advance(kind, update, exes[n], p, norm, moments, batch)
            del batch
            row = dict(step=i, key=list(key), days=n, read=io, **stats, **store.elapsed(start))
            ck.append(output, row)
            history.append(row)
            del record["active"]
            if i == 1 or i == len(steps) or i % INTERVAL == 0 or steps[i][0] != cycle:
                save(i)
    verify(record["completed"] == len(steps), "wrong final step")
    verify(ck.history(folder, len(steps), record["last"]["history"]) == history, "written training history")
    record["trained_years"] = sum(r["days"] // 365 for r in history)
    verify(record["trained_years"] == record["schedule"]["years"], "sample count")


def work(args, record):
    import jax

    from . import large_boundary

    ds, norm, pin = run.prepared(args.root, args.cohort, args.release, args.prepare)
    model, kind = args.model, args.stage
    p = large_boundary.initialize(model, seed=plan.SEED)
    norm = jax.device_put(norm)
    count = sum(x.size for x in jax.tree.leaves(p))
    verify(count == cost.COUNTS[model] and cost.SITE in ds.roster, "initialization")
    record.update(
        admission=gate(args.root, model, record["runtime"]),
        prepare=pin,
        parameters=count,
        norm=data.encode(norm),
        previous=args.previous,
    )
    if kind == "check":
        verify(args.previous is None and args.resume is None and args.resume_pin is None, "check must start fresh")
        check(args.output, record, ds, p, norm)
    else:
        prior = "check" if kind == "conditional" else "conditional"
        _, old, old_pin = stage_record(args.root, args.cohort, model, prior, args.previous)
        verify(
            old_pin == args.previous
            and all(old[k] == record[k] for k in ("runtime", "parameters", "norm", "admission", "release", "prepare")),
            "changed predecessor",
        )
        if kind == "joint":
            p, restored, stamp = weights(args.root, args.cohort, model, prior, pin=old_pin)
            jax.tree.map(np.testing.assert_array_equal, norm, restored)
            record["initial_weights"] = stamp
        train(args, record, ds, p, norm)
    renewed, _, _ = run.prepared(args.root, args.cohort, args.release, args.prepare)
    verify(renewed.roster == ds.roster, "roster changed")


if __name__ == "__main__":
    parser = run.options(__doc__, plan.STAGES)
    parser.add_argument("--prepare", required=True)
    parser.add_argument("--previous")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-pin")
    args = parser.parse_args()
    run.job(args, SOURCES, work)
