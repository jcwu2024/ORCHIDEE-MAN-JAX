"""D7. Matched cold 50-year joint updates, with one prespecified expansion fork."""

import shutil
from time import perf_counter, process_time, sleep

import numpy as np

from . import compact_run, expand_baseline, large_check, large_fit, multisoil_net, shared_fit
from . import joint_common as jc
from . import joint_plan as plan
from . import large_checkpoint as ck
from . import multisoil_common as common
from . import multisoil_restart as restart
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write

SOURCES = tuple(dict.fromkeys((*jc.SOURCES, *large_fit.SOURCES, "large_runtime", "expand_baseline", "joint_fit")))
MODEL = "m96_soil"
PACKAGE = "1e23928ab60962e59e6b761f33f82e22be319684d2ca0109c24855d1f144e5ed"
FORK = 140
TOTAL = 2 * FORK
RATE = 0.0001
ARMS = ("A", "B", "S", "C")


def frozen(root):
    import jax

    runners, manifest = expand_baseline.frozen(root)
    p, norm = runners["transfer"]._weights
    verify(manifest["package"] == PACKAGE and p["soil"].shape == (9, 312), "D4 transfer identity")
    verify(sum(x.size for x in jax.tree.leaves(p)) == 78312, "weight count")
    np.testing.assert_array_equal(p["soil"], 0)
    return p, norm


def draw(sites, segment):
    verify(sites and len(sites) == len(set(sites)) and segment in (0, 1), "nonempty update pool")
    verify(set(sites) <= set(plan.OLD + (plan.EXTRA if segment else ())), "forbidden learning site")
    rng = np.random.default_rng(20261226 + segment)
    keys = []
    cycle = 0
    while len(keys) < FORK:
        cycle += 1
        keys.extend((segment, cycle, s) for s in rng.permutation(sites).tolist())
    return keys[:FORK]


def pools(arm, rows):
    verify(arm in ARMS, "arm")
    expected = plan.OLD + (plan.EXTRA if arm == "C" else ())
    verify(tuple(rows) == expected, "missing or unauthorized learning row")
    for site, r in rows.items():
        verify(r["site"] == site and r["group"] == jc.group(site) and r["train"] == r["supervision"], "learning status")
        if site in plan.OLD:
            verify(r["strict"] == (site in plan.OLD[:6]), "changed original decision")
    base = tuple(s for s in plan.OLD if rows[s]["train"] and (arm != "S" or rows[s]["strict"]))
    extra = tuple(s for s in plan.EXTRA if s in rows and rows[s]["train"])
    verify(arm != "C" or extra, "no expansion")
    return base, base + extra


def released(root, arm, attempt=1, pin=None):
    verify(arm in ARMS, "model ID")
    path = root / jc.OUT / "fit" / f"{arm}-{attempt:02}"
    record, token = jc.receipt(path, "fit", pin)
    binding = record["binding"]
    verify(
        binding["arm"] == arm
        and binding["base"] == PACKAGE
        and binding["protocol"] == plan.PROTOCOL
        and binding["rate"] == RATE
        and record["completed"] == TOTAL
        and ck.fingerprint(binding) == record["signature"],
        "learning binding",
    )
    history = ck.history(path, TOTAL, record["last"]["history"])
    verify([r["key"] for r in history] == binding["order"], "recorded order")
    return path, record, token, history


def restore(root, arm, norm, step=TOTAL, *, attempt=1, pin=None):
    verify(step in (FORK, TOTAL), "unregistered weights")
    folder, report, token, rows = released(root, arm, attempt, pin)
    stamp = report["checkpoints"][str(step)]
    p, data = ck.load(folder, stamp, report["signature"], step, MODEL, norm)
    verify(data["history"] == ck.fingerprint(rows[:step]), "weight history mismatch")
    verify(data["step"] == step and (step < TOTAL or data["network"] == report["last"]["network"]), "terminal")
    if arm == "B":
        np.testing.assert_array_equal(p["soil"], 0)
    return p, data, dict(model=arm, step=step, release=token, checkpoint=stamp, network=data["network"])


def fork(root, norm, pins, order, init, record):
    path, parent, token, history = released(root, "A")
    verify(
        parent["binding"]["order"][:FORK] == [list(x) for x in order[:FORK]]
        and parent["binding"]["panels"] == {k: pins[k] for k in plan.OLD}
        and parent["runtime"] == record["runtime"]
        and parent["source"] == record["source"],
        "unmatched parent",
    )
    p, stamp, link = restore(root, "A", norm, FORK, pin=token)
    state = shared_fit.load_tree(path / ck.name(FORK) / "adam.npz", stamp["adam"], init(p))
    record["parent"] = dict(**link, adam=stamp["adam"])
    return p, state, history[:FORK]


def capacity(root, need=0):
    t = perf_counter()
    while True:
        ram, commit = restart.capacity()
        extra = need / 2**30
        verify(shutil.disk_usage(root).free > 88 * 2**30, "disk reserve")
        if ram > 9 + extra and commit > 7 + extra:
            return dict(ram=ram, commit=commit, wait=perf_counter() - t)
        verify(perf_counter() - t < 3600, "memory reserve")
        print("waiting for headroom", ram, commit, extra, flush=True)
        sleep(25)


def directional(fn, p, norm, batch, g, loss):
    """Check one actual non-USDA2 trajectory in the static projection subspace."""
    import jax
    import jax.numpy as jnp

    length = float(jnp.linalg.norm(g["soil"]))
    verify(np.isfinite(length) and length > 0, "no soil contribution")
    direction = jax.tree.map(jnp.zeros_like, p)
    direction["soil"] = g["soil"] / length

    def jvp(q, v, *inputs):
        return jax.jvp(lambda a: fn(a, *inputs)[0], (q,), (v,))

    args = (p, direction, norm, *batch)
    exe, build = compact_run.compile_checked(jvp, *args)
    (val, forward), timing = compact_run.execute(exe, *args)
    np.testing.assert_allclose(val, loss, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(forward, length, rtol=1e-7, atol=1e-9)
    return dict(reverse=length, forward=float(forward), build=build, timing=timing)


def train(args, record):
    import jax
    import jax.numpy as jnp

    verify(common.CAMPAIGN == plan.NAME, "D7 only")
    arm = args.arm
    rows, pins = {}, {}
    for site in plan.OLD + (plan.EXTRA if arm == "C" else ()):
        rows[site], pins[site] = jc.use(args.root, site)
        verify(rows[site]["runtime"] == record["runtime"], "training platform mismatch")
    first, second = pools(arm, rows)
    order = draw(first, 0) + draw(second, 1)
    p, norm = frozen(args.root)
    init, update = shared_fit.optimizer(RATE)
    moments, history = init(p), []
    if arm == "C":
        p, moments, history = fork(args.root, norm, pins, order, init, record)
    binding = dict(
        arm=arm,
        rate=RATE,
        clip=1,
        protocol=plan.PROTOCOL,
        base=PACKAGE,
        panels=pins,
        pools=[first, second],
        order=order,
        learn_soil=arm != "B",
        parent=record.get("parent"),
        source=record["source"],
        normalization=jc.fingerprint(norm),
    )
    signature = ck.fingerprint(binding)
    record.update(binding=binding, signature=signature, checkpoints={}, wait=0)
    write(args.output / "binding.json", binding)
    if args.resume_pin:
        verify(args.attempt > 1, "new attempt required")
        source = args.output.parent / f"{arm}-{args.attempt - 1:02}"
        p, moments, history = ck.resume(source, args.resume_pin, signature, MODEL, norm, init, order)
        verify(len(history) >= (FORK if arm == "C" else 0), "wrong restart")
        record["resumed"] = dict(source=source.name, pin=args.resume_pin, step=len(history))
    verify(args.attempt == 1 or args.resume_pin, "supply the released checkpoint to resume")
    fn = large_check.objective("joint")
    grad = jax.value_and_grad(fn, has_aux=True)
    exe = None

    def save(step):
        last = ck.save(args.output, signature, step, p, norm, moments, history)
        record["checkpoints"][str(step)] = last["digest"]
        record.update(completed=step, last=last)
        print(arm, step, "checkpoint", last["digest"], flush=True)

    with (args.output / "history.jsonl").open("x", encoding="utf8") as stream:
        for r in history:
            ck.append(stream, r)
        save(len(history))
        if arm == "C" and not args.resume_pin:
            verify(all(record["last"][k] == record["parent"][k] for k in ("network", "adam")), "fork not exact")
        for step, key in enumerate(order[len(history) :], len(history) + 1):
            site = key[-1]
            record["active"] = dict(step=step, key=key)
            start = perf_counter(), process_time()
            cap = capacity(args.root, 2**30 if exe is None else record["build"]["temp_bytes"])
            record["wait"] += cap["wait"]
            ex = jc.example(args.root, site, rows[site])
            batch = jax.block_until_ready(jax.device_put(multisoil_net.item(ex, "joint")))
            del ex
            io = store.elapsed(start)
            if exe is None:
                exe, record["build"] = compact_run.compile_checked(grad, p, norm, *batch)
                print(arm, "build", record["build"], flush=True)
                record["wait"] += capacity(args.root, record["build"]["temp_bytes"])["wait"]
            ((loss, (terms, stats)), g), compute = compact_run.execute(exe, p, norm, *batch)
            soil_grad = float(jnp.linalg.norm(g["soil"]))
            verify(np.isfinite(soil_grad) and len(terms) == 15 and float(stats[7]) < 1e-8, "joint checks")
            if rows[site]["njsc"] == 2:
                verify(soil_grad == 0, "USDA2 reference must have zero features")
            elif arm == "A" and "duality" not in record:
                record["duality"] = dict(site=site, step=step, **directional(fn, p, norm, batch, g, loss))
            del batch
            if arm == "B":
                g = dict(g, soil=jnp.zeros_like(g["soil"]))
            p, moments, gn, dn = jax.block_until_ready(update(p, moments, g))
            if arm == "B":
                np.testing.assert_array_equal(p["soil"], 0)
            verify(
                all(np.isfinite(x).all() for x in jax.tree.leaves((p, moments, gn, dn, loss, terms, stats))),
                "nonfinite loss or update",
            )
            row = dict(
                step=step,
                key=list(key),
                loss=float(loss),
                terms=terms.tolist(),
                summary=stats.tolist(),
                grad_norm=float(gn),
                update_norm=float(dn),
                soil_grad=soil_grad,
                soil_norm=float(jnp.linalg.norm(p["soil"])),
                days=jc.DAYS,
                compute=compute,
                capacity=cap,
                read=io,
                **store.elapsed(start),
            )
            ck.append(stream, row)
            history.append(row)
            del record["active"]
            print(arm, step, site, row["loss"], row["soil_norm"], row["wall_s"], flush=True)
            if step == 1 or step % 20 == 0:
                save(step)
    verify(
        record["completed"] == TOTAL and ck.history(args.output, TOTAL, record["last"]["history"]) == history,
        "training receipt",
    )
    verify((arm == "B") == (history[-1]["soil_norm"] == 0), "soil ablation")
    record["updates_here"] = TOTAL - record.get("resumed", {}).get("step", FORK if arm == "C" else 0)


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--resume-pin")
    args = parser.parse_args()
    folder = args.root / jc.OUT / "fit" / f"{args.arm}-{args.attempt:02}"
    jc.job(args, "fit", folder, SOURCES, train)
