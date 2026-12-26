"""D8. Replay two control updates and train one paired arm from the original step zero."""

from time import perf_counter, process_time

import numpy as np

from . import compact_run, large_check, multisoil_net, net5_loss, shared_fit
from . import joint_common as jc
from . import joint_fit as old
from . import joint_plan as plan
from . import large_checkpoint as ck
from . import net5_common as study
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write


def design(rows):
    pools = old.pools("C", rows)
    verify(pools == (plan.OLD, study.TRAIN), "no missing D7 station")
    order = old.draw(pools[0], 0) + old.draw(pools[1], 1)
    verify(len(order) == old.TOTAL == 280 and old.FORK == 140, "fixed budget")
    return [list(x) for x in pools], [list(x) for x in order]


def control(root, record, norm, rows, pins):
    """D7 started at A:0, continued from A:140 as C:140 and ended at C:280."""
    run = study.run_pins()
    a, c = (old.released(root, name, pin=run[f"fit/{name}-01"]) for name in ("A", "C"))
    pools, order = design(rows)
    for _, r, _, _ in (a, c):
        b = r["binding"]
        verify(
            r["source"] == b["source"] == study.common.scripts(old.SOURCES)
            and b["normalization"] == jc.fingerprint(norm)
            and b["learn_soil"]
            and b["clip"] == 1
            and b["order"][:140] == order[:140]
            and all(r[k] == record[k] for k in ("runtime", "optax", "physics", "precision")),
            "changed D7 controls",
        )
    pa, pc = a[1], c[1]
    verify(
        pa["binding"]["panels"] == {s: pins[s] for s in plan.OLD}
        and pa["binding"]["parent"] is None
        and pa["binding"]["pools"][0] == pools[0]
        and pc["binding"]["order"] == order
        and pc["binding"]["pools"] == pools
        and pc["binding"]["panels"] == pins
        and a[3][:140] == c[3][:140]
        and pc["parent"] == pc["binding"]["parent"]
        and pc["parent"]["release"] == a[2]
        and pc["parent"]["checkpoint"] == pa["checkpoints"]["140"],
        "D7 order, samples, or fork",
    )
    return a, c


def read_step(release, step, norm, init):
    folder, r, _, history = release
    p, stamp = ck.load(folder, r["checkpoints"][str(step)], r["signature"], step, old.MODEL, norm)
    verify(stamp["history"] == ck.fingerprint(history[:step]), "checkpoint history")
    adam = shared_fit.load_tree(folder / ck.name(step) / "adam.npz", stamp["adam"], init(p))
    return (p, adam), {k: stamp[k] for k in ("network", "adam")}


def batch(root, key, rows):
    import jax

    site = key[-1]
    ex = jc.example(root, site, rows[site])
    return jax.block_until_ready(jax.device_put(multisoil_net.item(ex, "joint")))


def replay(root, record, rows, start, norm, init, update, a, c):
    """Control uses D7 code verbatim. Its returned value contains no model/optimizer state."""
    import jax
    import jax.numpy as jnp

    state, zero = read_step(a, 0, norm, init)
    jax.tree.map(np.testing.assert_array_equal, start, state)
    (fork, fa), (branch, fc) = (read_step(x, 140, norm, init) for x in (a, c))
    jax.tree.map(np.testing.assert_array_equal, fork, branch)
    verify(fa == fc and all(fa[k] == c[1]["parent"][k] for k in fa), "D7 Adam fork")
    _, last = read_step(c, 280, norm, init)
    verify(all(last[k] == c[1]["last"][k] for k in last), "D7 C endpoint")
    receipt = dict(A=a[2], C=c[2], zero=zero, fork=fc, final=last, checks=[])
    record["replay"] = receipt
    grad = jax.value_and_grad(large_check.objective("joint"), has_aux=True)
    exe = None
    for step, (p, adam) in ((1, start), (141, branch)):
        row = c[3][step - 1]
        old.capacity(root, 5 * 2**30)
        args = (p, norm, *batch(root, row["key"], rows))
        if exe is None:
            exe, receipt["build"] = compact_run.compile_checked(grad, *args)
        ((loss, (terms, stats)), g), timing = compact_run.execute(exe, *args)
        new, moments, gn, dn = jax.block_until_ready(update(p, adam, g))
        actual = dict(
            loss=loss,
            terms=terms,
            summary=stats,
            grad_norm=gn,
            update_norm=dn,
            soil_grad=jnp.linalg.norm(g["soil"]),
            soil_norm=jnp.linalg.norm(new["soil"]),
        )
        errors = {}
        for k, value in actual.items():
            np.testing.assert_allclose(value, row[k], rtol=1e-10, atol=1e-11)
            errors[k] = float(np.max(np.abs(np.asarray(value) - row[k])))
        if step == 1:
            saved, receipt["first"] = read_step(a, step, norm, init)
            jax.tree.map(np.testing.assert_array_equal, saved, (new, moments))
        receipt["checks"].append(dict(step=step, site=row["key"][-1], max_abs=errors, timing=timing))
        print("replay", receipt["checks"][-1], flush=True)
        del args
    return receipt


def fit(args, record):
    import jax
    import jax.numpy as jnp

    rows, pins = study.uses(args.root, study.TRAIN, record["runtime"])
    p, norm = old.frozen(args.root)
    init, update = shared_fit.optimizer(old.RATE)
    moments = init(p)
    a, c = control(args.root, record, norm, rows, pins)
    binding = dict(
        c[1]["binding"],
        arm="G",
        parent=None,
        protocol=study.PROTOCOL,
        control=c[2],
        source=record["source"],
        growth=dict(weight=net5_loss.WEIGHT, fraction=net5_loss.FRACTION, floor=net5_loss.FLOOR, windows=46),
    )
    signature = ck.fingerprint(binding)
    record.update(binding=binding, signature=signature, checkpoints={}, wait=0.0)
    write(args.output / "binding.json", binding)
    replay(args.root, record, rows, (p, moments), norm, init, update, a, c)
    write(args.output / "replay.json", record["replay"])
    order = [tuple(k) for k in binding["order"]]
    history = []
    if args.resume_pin:
        verify(args.attempt > 1, "restart in new attempt")
        prior = args.output.parent / f"fit-{args.attempt - 1:02}"
        p, moments, history = ck.resume(prior, args.resume_pin, signature, old.MODEL, norm, init, order)
        record["resumed"] = dict(source=prior.name, pin=args.resume_pin, step=len(history))
    fn = net5_loss.checked()
    grad = jax.value_and_grad(fn, has_aux=True)
    exe = None

    def save(step):
        last = ck.save(args.output, signature, step, p, norm, moments, history)
        record["checkpoints"][str(step)] = last["digest"]
        record.update(completed=step, last=last)
        if step == 0:
            verify(all(last[k] == record["replay"]["zero"][k] for k in ("network", "adam")), "D7 step zero")
        print("G", step, "checkpoint", last["digest"], flush=True)

    with (args.output / "history.jsonl").open("x", encoding="utf8") as stream:
        for row in history:
            ck.append(stream, row)
        save(len(history))
        for step, key in enumerate(order[len(history) :], len(history) + 1):
            site = key[-1]
            record["active"] = dict(step=step, key=key)
            start = perf_counter(), process_time()
            cap = old.capacity(args.root, 5 * 2**30 if exe is None else record["build"]["temp_bytes"])
            record["wait"] += cap["wait"]
            inputs = batch(args.root, key, rows)
            io = store.elapsed(start)
            if exe is None:
                exe, record["build"] = compact_run.compile_checked(grad, p, norm, *inputs)
                print("G build", record["build"], flush=True)
                record["wait"] += old.capacity(args.root, record["build"]["temp_bytes"])["wait"]
            ((loss, (terms, stats, extra, scales)), g), timing = compact_run.execute(exe, p, norm, *inputs)
            soil = float(jnp.linalg.norm(g["soil"]))
            verify(np.isfinite(soil) and len(terms) == 15 and float(stats[7]) < 1e-8, "joint checks")
            if rows[site]["njsc"] == 2:
                verify(soil == 0, "reference soil")
            if step == 1:
                for x, field in ((terms, "terms"), (stats, "summary")):
                    np.testing.assert_allclose(x, c[3][0][field], rtol=1e-10, atol=1e-11)
                record["duality"] = dict(site=site, **old.directional(fn, p, norm, inputs, g, loss))
            del inputs
            p, moments, gn, dn = jax.block_until_ready(update(p, moments, g))
            values = (p, moments, gn, dn, loss, terms, stats, scales, extra)
            verify(all(np.isfinite(x).all() for x in jax.tree.leaves(values)), "nonfinite update")
            base = float(terms[:5].mean() + terms[5:].mean())
            np.testing.assert_allclose(loss, base + net5_loss.WEIGHT * extra.mean(), rtol=1e-12, atol=1e-12)
            row = dict(
                step=step,
                key=list(key),
                loss=float(loss),
                original=base,
                terms=terms.tolist(),
                summary=stats.tolist(),
                net5=extra.tolist(),
                scale=scales.tolist(),
                grad_norm=float(gn),
                update_norm=float(dn),
                soil_grad=soil,
                soil_norm=float(jnp.linalg.norm(p["soil"])),
                days=jc.DAYS,
                compute=timing,
                capacity=cap,
                read=io,
                **store.elapsed(start),
            )
            if step == 1:
                row["duality"] = record["duality"]
            ck.append(stream, row)
            history.append(row)
            del record["active"]
            print("G", step, site, row["loss"], row["net5"], row["wall_s"], flush=True)
            if step == 1 or step % 20 == 0:
                save(step)
    verify(record["completed"] == old.TOTAL and [r["key"] for r in history] == binding["order"], "G endpoint")
    verify(ck.history(args.output, old.TOTAL, record["last"]["history"]) == history, "G history")
    record["duality"] = history[0]["duality"]
    record["updates_here"] = old.TOTAL - record.get("resumed", {}).get("step", 0)


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--resume-pin")
    args = parser.parse_args()
    study.job(args, "fit", study.SOURCES, fit)
