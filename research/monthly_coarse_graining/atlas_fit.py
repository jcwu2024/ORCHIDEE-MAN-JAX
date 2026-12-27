"""Append-only rolling 50-year M96 epochs, each bound to a frozen, training-only panel."""

import json
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import compact_run, large_check, multisoil_net, shared_fit
from . import joint_common as jc
from . import joint_fit as old
from . import large_checkpoint as ck
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write

SOURCES = tuple(dict.fromkeys((*old.SOURCES, *data.SOURCES, "atlas_fit")))
SEED = 20261227


def schedule(epoch, sites):
    plan.fit_only(sites)
    verify(type(epoch) is int and epoch >= 1, "epoch starts at one")
    return np.random.default_rng(SEED + epoch - 1).permutation(sorted(sites)).tolist()


def panel(root, rows, ident):
    plan.fit_only(list(rows))
    for s, item in rows.items():
        r, _ = data.index(root, s, item["index"], item["pin"])
        verify(
            r["eligible"] and r["runtime"] == ident and r["site"] == s and r["batch"] == item["batch"], "panel binding"
        )
        if plan.SITES[s] in (1, 4):
            permit, _ = store.sealed(root / data.OUT / "assess" / item["permit_dir"], item["permit"])
            verify(
                permit["njsc"] == plan.SITES[s] and permit["method_pass"] and permit["protocol"] == plan.PROTOCOL,
                "no representative control",
            )
    return rows


def initial_panel(root):
    rows = {}
    for s in data.candidates(root):
        r, pin = data.index(root, s)
        if r["eligible"]:
            rows[s] = dict(index="index-01", pin=pin, batch=r["batch"])
    verify(len(rows) == 92, "verified starting roster")
    return rows


def folder(root, epoch, attempt):
    verify(1 <= epoch <= 999 and 1 <= attempt <= 99, "epoch / attempt")
    return root / data.OUT / "fit" / f"epoch-{epoch:03d}-{attempt:02d}"


def load(root, epoch, attempt, pin, norm):
    path = folder(root, epoch, attempt)
    row, actual = store.sealed(path, pin)
    b = row["binding"]
    verify(
        row["protocol"] == plan.PROTOCOL
        and row["physics"] == plan.meta.TREE
        and row["stage"] == "fit"
        and row["epoch"] == epoch
        and b["epoch"] == epoch
        and b["order"] == schedule(epoch, b["sites"])
        and b["normalization"] == jc.fingerprint(norm)
        and row["signature"] == ck.fingerprint(b)
        and row["completed"] == len(b["order"]),
        "epoch receipt",
    )
    p, last = ck.load(path, row["last"]["digest"], row["signature"], row["completed"], old.MODEL, norm)
    hist = ck.history(path, row["completed"], last["history"])
    verify(
        [x["key"][1] for x in hist] == b["order"] and row["updates"] == sum(x["updated"] for x in hist), "epoch history"
    )
    return p, last, hist, row, actual


def resume(root, a, norm, init):
    path = folder(root, a.epoch, a.attempt - 1)
    verify(a.restore and not (path / "complete.json").exists(), "use only an interrupted attempt")
    b = json.loads((path / "binding.json").read_bytes())
    verify(b["epoch"] == a.epoch and b["order"] == schedule(a.epoch, b["sites"]), "restore sequence")
    signature = ck.fingerprint(b)
    steps = [(a.epoch, s) for s in b["order"]]
    return b, ck.resume(path, a.restore, signature, old.MODEL, norm, init, steps)


def learn(a, row):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    p, norm = old.frozen(a.root)
    init, update = shared_fit.optimizer(old.RATE)
    moments, history = init(p), []
    if a.attempt > 1:
        b, (p, moments, history) = resume(a.root, a, norm, init)
        verify(b["source"] == row["source"] and b["normalization"] == jc.fingerprint(norm), "resume code")
        row["restored"] = dict(attempt=a.attempt - 1, pin=a.restore, step=len(history))
    else:
        verify(not a.restore, "unexpected checkpoint")
        parent = None
        if a.epoch == 1:
            verify(not a.panel and not a.parent, "fixed start")
            rows = initial_panel(a.root)
        else:
            verify(a.parent and a.panel and a.manifest, "supply parent and panel pins")
            p, last, _, prev, token = load(a.root, a.epoch - 1, a.parent_attempt, a.parent, norm)
            path = folder(a.root, a.epoch - 1, a.parent_attempt)
            moments = shared_fit.load_tree(path / ck.name(last["step"]) / "adam.npz", last["adam"], init(p))
            verify(prev["runtime"] == row["runtime"], "parent runtime")
            parent = dict(
                epoch=a.epoch - 1,
                attempt=a.parent_attempt,
                pin=token,
                adam=last["adam"],
                network=last["network"],
                total_updates=prev["total_updates"],
            )
            rows = json.loads(plan.meta.checked(a.panel, a.manifest))["sites"]
        b = dict(
            epoch=a.epoch,
            sites=rows,
            seed=SEED + a.epoch - 1,
            order=schedule(a.epoch, rows),
            parent=parent,
            normalization=jc.fingerprint(norm),
            source=row["source"],
            protocol=plan.PROTOCOL,
            rate=old.RATE,
            base=old.PACKAGE,
            clip=1,
            model=old.MODEL,
        )
    panel(a.root, b["sites"], row["runtime"])
    sig = ck.fingerprint(b)
    row.update(binding=b, signature=sig, checkpoints={}, updates=sum(r["updated"] for r in history))
    write(a.output / "binding.json", b)
    grad = jax.value_and_grad(large_check.objective("joint"), has_aux=True)
    exe = None
    startpos = len(history)

    def save():
        step = len(history)
        stamp = ck.save(a.output, sig, step, p, norm, moments, history)
        row["checkpoints"][str(step)] = stamp["digest"]
        row.update(
            completed=step, last=stamp, total_updates=row["updates"] + (b["parent"] or {}).get("total_updates", 0)
        )
        print("checkpoint", step, stamp["digest"], flush=True)

    with (a.output / "history.jsonl").open("x", encoding="utf8") as log:
        for r in history:
            ck.append(log, r)
        save()
        if not startpos and b["parent"]:
            verify(all(row["last"][k] == b["parent"][k] for k in ("network", "adam")), "restart changed state")
        for i, s in enumerate(b["order"][startpos:], startpos + 1):
            start = perf_counter(), process_time()
            row["active"] = dict(site=s, step=i)
            cap = old.capacity(a.root, 2**30 if exe is None else row["build"]["temp_bytes"])
            item = b["sites"][s]
            ex = data.read(a.root, s, item["index"], item["pin"], training=True)
            batch = jax.block_until_ready(jax.device_put(multisoil_net.item(ex, "joint")))
            del ex
            read = store.elapsed(start)
            if exe is None:
                exe, row["build"] = compact_run.compile_checked(grad, p, norm, *batch)
                print("compiled", row["build"], flush=True)
                old.capacity(a.root, row["build"]["temp_bytes"])
            r = dict(step=i, key=[a.epoch, s], updated=False, days=18250, read=read, capacity=cap)
            try:
                ((loss, (terms, stats)), g), cost = compact_run.execute(exe, p, norm, *batch)
            except checkify.JaxRuntimeError as e:
                # A failed autonomous rollout cannot update weights or Adam. Retain the attempt.
                r["failure"] = str(e)
                if not any(
                    word in str(e) for word in ("plant", "carbon", "stock", "biomass", "leaf", "root", "canopy")
                ):
                    raise
            else:
                verify(len(terms) == 15 and float(stats[7]) < 1e-8, "joint carbon budget")
                soil = float(jnp.linalg.norm(g["soil"]))
                verify(plan.SITES[s] != 2 or soil == 0.0, "USDA2 soil reference")
                new, m, gn, dn = jax.block_until_ready(update(p, moments, g))
                verify(
                    all(np.isfinite(x).all() for x in jax.tree.leaves((new, m, gn, dn, loss, terms, stats, soil))),
                    "nonfinite update",
                )
                p, moments = new, m
                r.update(
                    updated=True,
                    loss=float(loss),
                    terms=terms.tolist(),
                    summary=stats.tolist(),
                    grad_norm=float(gn),
                    update_norm=float(dn),
                    soil_grad=soil,
                    soil_norm=float(jnp.linalg.norm(p["soil"])),
                    compute=cost,
                )
                row["updates"] += 1
            del batch
            r.update(**store.elapsed(start))
            ck.append(log, r)
            history.append(r)
            del row["active"]
            print(a.epoch, i, s, r.get("loss", r.get("failure")), r["wall_s"], flush=True)
            if i == 1 or i % 20 == 0 or i == len(b["order"]):
                save()
    verify(
        row["updates"] > 0 and ck.history(a.output, len(history), row["last"]["history"]) == history, "finished history"
    )


def run(a):
    data.active(a.root)
    a.output = folder(a.root, a.epoch, a.attempt)
    a.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter(), process_time()
    row = dict(stage="fit", started=jc.now(), epoch=a.epoch, attempt=a.attempt, protocol=plan.PROTOCOL)
    try:
        proc, ident = common.runtime(a)
        row.update(common.identity(a), source=common.scripts(SOURCES), runtime=ident)
        verify(
            row["physics"] == plan.meta.TREE
            and ident["source_sha256"] == store.PACKAGE
            and Path(row["module"]).resolve().parents[1] == plan.HERE.parents[1],
            "physics implementation",
        )
        write(a.output / "inputs.json", row)
        learn(a, row)
        verify(row["source"] == common.scripts(SOURCES), "training source changed")
        row.update(**store.elapsed(start), peak_mib=proc.memory_info().peak_wset / 2**20, finished=jc.now())
        pin = store.seal(a.output, row)
        print("sealed", a.epoch, row["updates"], row["total_updates"], pin, flush=True)
    except BaseException as e:
        row.update(**store.elapsed(start), reason=str(e), error=traceback.format_exc(), finished=jc.now())
        write(a.output / "failure.json", row)
        raise


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--manifest")
    parser.add_argument("--parent")
    parser.add_argument("--parent-attempt", type=int, default=1)
    parser.add_argument("--restore")
    run(parser.parse_args())
