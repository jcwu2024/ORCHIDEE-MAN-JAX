"""Reusable one-epoch launcher. Separate campaigns only, no writes to D10 or its teachers."""

import re
from time import perf_counter, process_time

from . import forge_checkpoint as ck
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import forge_train as fit
from . import teacher50_store as store
from .delivery_capture import verify


def schedule(counts):
    verify(len(counts) == 3 and all(type(n) is int and 0 <= n <= 1000 for n in counts), "stage counts")
    verify(counts[0] and (counts[1] or not counts[2]), "cannot skip the preceding training stage")
    return [(s, e) for s, n in zip(spec.STAGES, counts, strict=True) for e in range(n)]


def layout(root, name):
    verify(re.fullmatch("[a-z][a-z0-9-]{1,39}", name), "campaign name")
    parent = (root / spec.OUT.parent).resolve()
    dest = parent / ("forge-replay-" + name)
    verify(dest.resolve() == dest, "aliased output")
    return dest


def binding(info, arm, stage, epoch, parent, plan):
    cfg = ck.signature(info, arm, stage, parent)
    seed, order = spec.groups(stage, epoch)
    verify(sorted(sum(order, [])) == sorted(spec.pool()), "incomplete epoch")
    return dict(cfg, epoch=epoch, seed=seed, order=order, plan=plan)


def read_batches(base, cfg, first):
    """Verify the full prefix before loading weights. Adam need not start at zero."""
    stage, order = cfg["stage"], cfg["order"]
    verify((cfg["seed"], order) == spec.groups(stage, cfg["epoch"]), "sampling changed")
    steps, rows, last = first, [], None
    for i, sites in enumerate(order, 1):
        folder = ck.folder(base, i)
        if not (folder / "complete.json").exists():
            break
        row, pin = store.sealed(folder)
        verify(row["config"] == cfg and row["previous"] == last, "checkpoint branch")
        steps = ck.audit(row, sites, stage, i, steps)
        verify(spec.digest(folder / "state.npz") == row["state"], "checkpoint digest")
        rows.append(row)
        last = pin
    verify(len(rows) == len(list(base.glob("batch-*"))), "broken batch chain")
    return rows, last, steps


def totals(rows, cfg, first, clock):
    verify(len(rows) == len(cfg["order"]), "partial epoch")
    summary = fit.summarize(rows)
    verify(set(summary["coverage"]) == set(spec.pool()) and clock == first + summary["step"], "coverage or Adam drift")
    return dict(summary, adam_start=first, adam_end=clock)


def locations(dest, arm, slots):
    paths = [dest / arm / f"{s}-{i:03}" for s, i in slots]
    verify(all(p.resolve() == p for p in paths), "aliased epoch")
    for i, p in enumerate(paths):
        if not (p / "complete.json").exists():
            verify(not any(q.exists() for q in paths[i + 1 :]), "missing preceding epoch")
            break
    return paths


def next_epoch(a):
    """Advance ONE epoch, restoring the last batch and rechecking every historical link."""
    from . import forge_start

    start = perf_counter(), process_time()
    slots = schedule(a.epochs)
    dest = layout(a.root, a.name)
    proc, device, data, info = runtime.start(
        a, "forge_checkpoint", "forge_train", "forge_start", "training_timing", "forge_epochs"
    )
    verify(info["dataset"] == a.dataset, "unexpected dataset")
    import jax

    from . import forge_steps

    a.stage = "P"
    (p, opt, _), origin = forge_start.exact(a, data, a.initial)
    parent = origin["receipt"]
    plan = dict(
        name=a.name,
        epochs=a.epochs,
        initial=parent,
        dataset=a.dataset,
        source=info["source"],
        selection="last signed epoch of each planned stage",
    )
    if dest.exists():
        verify(store.sealed(dest)[0] == plan, "different experiment plan")
    else:
        dest.mkdir()
        store.seal(dest, plan)
    plan_pin = store.sealed(dest)[1]
    a.norm = jax.device_put(spec.norm(data))
    clock, prev = 0, None
    for (stage, epoch), base in zip(slots, locations(dest, a.arm, slots), strict=True):
        a.stage = stage
        cfg = binding(info, a.arm, stage, epoch, parent, plan_pin)
        first = clock if epoch else 0
        rows, last, clock = read_batches(base, cfg, first)
        if (base / "complete.json").exists():
            record, parent = store.sealed(base)
            summary = totals(rows, cfg, first, clock)
            verify(record["config"] == cfg and record["last"] == last and record["summary"] == summary, "epoch drift")
            prev = base, rows[-1]
            continue
        base.mkdir(parents=True, exist_ok=True)
        if rows:
            p, opt = ck.restore(base, rows[-1])
        elif prev is not None:
            p, opt = ck.restore(*prev)
            if epoch == 0:
                opt = forge_steps.optimizer(stage).init(p)
        verify(clock == ck.adam_count(opt), "restored Adam clock")
        info.update(resumed_batches=len(rows), resumed_steps=clock, nn=sum(x.size for x in jax.tree.leaves(p)))
        for i in range(len(rows) + 1, len(cfg["order"]) + 1):
            p, opt, row = fit.fit_batch(a, proc, device, data, cfg, p, opt, i, clock, last)
            last = ck.save(base, row, p, opt)
            clock = row["step"]
            print(a.name, a.arm, stage, epoch, i, row["sites"], row["updates"], clock, last, flush=True)
            verify(i < 3 or clock > first, "systematic rejected batches")
        runtime.finish(info)
        spec.catalog(a.root, a.dataset)
        rows, link, step = read_batches(base, cfg, first)
        verify(last == link and step == clock, "terminal batch")
        r = dict(config=cfg, last=link, summary=totals(rows, cfg, first, step), runtime=info, **store.elapsed(start))
        print("sealed epoch", store.seal(base, r), flush=True)
        return
    print("all planned epochs already complete", parent)


if __name__ == "__main__":
    cli = runtime.parser(__doc__)
    cli.add_argument("--epochs", nargs=3, type=int, metavar=("P", "J", "F"), required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--arm", choices=spec.ARMS, required=True)
    cli.add_argument("--dataset", required=True)
    cli.add_argument("--initial", required=True)
    next_epoch(cli.parse_args())
