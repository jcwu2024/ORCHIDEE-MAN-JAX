"""One fixed-pool epoch, or the registered non-selectable four-station 50-year execution probe."""

from time import perf_counter, process_time, time_ns

import numpy as np

from . import forge_checkpoint as ck
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write


def before(a, data, data_pin):
    from . import forge_start

    if a.stage == "P":
        (p, _, _), record = forge_start.exact(a, data, a.initial)
        return p, record["receipt"]
    return ck.endpoint(a.root, a.arm, "P" if a.stage == "J" else "J", data_pin)


def fit_batch(args, proc, device, data, config, p, opt, i, initial, previous):
    from jax.experimental import checkify

    from . import forge_steps as steps
    from . import joint_fit
    from .training_timing import memory

    stage, sites = args.stage, config["order"][i - 1]
    years, length, count, _, _ = spec.STAGES[stage]
    start = perf_counter(), process_time()
    cap = joint_fit.capacity(args.root, (5 if stage == "P" else 3) * 2**30)
    r = dict(
        batch=i,
        sites=sites,
        initial=initial,
        previous=previous,
        config=config,
        capacity=cap,
        started=runtime.utc(),
        records=[],
        updates=0,
    )
    t = perf_counter()
    rows = [steps.item(spec.read(args.root, s, data, full=stage != "J"), stage) for s in sites]
    r.update(read_s=perf_counter() - t, loaded=memory(proc, device))
    state, failed = None, False
    for offset in range(0, years * 365, length * count):
        x = dict(begin=offset + 1, end=offset + length * count, updated=False, segments=count)
        if failed:
            x.update(failure="missing valid entering state after rejection", attempted=False)
        else:
            x.update(attempted=True)
            try:
                new_p, new_opt, end, details = steps.accumulate(p, opt, args.norm, rows, stage, state, offset)
            except (checkify.JaxRuntimeError, FloatingPointError) as e:
                x.update(failure=str(e))
                failed = True
                print("rejected", i, sites, offset + 1, str(e)[:320], flush=True)
            else:
                verify(details["end"] == x["end"] and np.isfinite(details["loss"]).all(), "window commit")
                if stage != "P":
                    np.testing.assert_array_equal(end.clock, x["end"] * 48)
                    verify(np.max(np.asarray(details["diagnostics"])[:, :, 7]) < 1e-8, "live carbon closure")
                p, opt, state = new_p, new_opt, end
                r["updates"] += 1
                x.update(**details, updated=True)
        r["records"].append(x)
        if stage == "P" and (len(r["records"]) == 1 or len(r["records"]) % 10 == 0):
            print(
                args.arm,
                stage,
                i,
                "year",
                1960 + x["end"] // 365,
                "accepted",
                r["updates"],
                round(perf_counter() - start[0], 3),
                flush=True,
            )
    r.update(step=initial + r["updates"], finished=runtime.utc(), peak=memory(proc, device), **store.elapsed(start))
    ck.audit(r, sites, stage, i, initial)
    return p, opt, r


def summarize(rows):
    loss, coverage = [], {}
    for r in rows:
        for j, s in enumerate(r["sites"]):
            verify(s not in coverage, "duplicate station")
            good = [x for x in r["records"] if x["updated"]]
            coverage[s] = dict(
                batch=r["batch"],
                slots=len(r["records"]),
                tried=sum(x["attempted"] for x in r["records"]),
                updated=len(good),
                days=sum(x["end"] - x["begin"] + 1 for x in good),
            )
            loss.extend(x["loss"][j] for x in good)
    return dict(
        coverage=coverage,
        seen=len(coverage),
        any_update=sum(bool(x["updated"]) for x in coverage.values()),
        full_update=sum(x["slots"] == x["updated"] for x in coverage.values()),
        station_days=sum(x["days"] for x in coverage.values()),
        batches=len(rows),
        failed_batches=[r["batch"] for r in rows if any(not x["updated"] for x in r["records"])],
        step=sum(r["updates"] for r in rows),
        opportunities=sum(len(r["records"]) for r in rows),
        mean_loss=float(np.mean(loss)) if loss else None,
        wall_all_batches_s=sum(r["wall_s"] for r in rows),
        cpu_all_batches_s=sum(r["cpu_s"] for r in rows),
        read_s=sum(r["read_s"] for r in rows),
        peak_mib=max(r["peak"]["peak_mib"] for r in rows),
    )


def train(a):
    start = perf_counter(), process_time()
    proc, device, data, info = runtime.start(a, "forge_checkpoint", "forge_train", "forge_start", "training_timing")
    verify(info["dataset"] == a.dataset, "unexpected teacher receipt")
    import jax

    from . import forge_steps

    a.norm = jax.device_put(spec.norm(data))
    base = ck.home(a.root, a.arm, a.stage)
    base.mkdir(parents=True, exist_ok=True)
    verify(not (base / "complete.json").exists() and not (base / "probe" / "complete.json").exists(), "already sealed")
    p, parent = before(a, data, info["dataset"])
    cfg = ck.signature(info, a.arm, a.stage, parent)
    history, last = ck.chain(base, cfg)
    if history:
        p, opt = ck.restore(base, history[-1])
    else:
        opt = forge_steps.optimizer(a.stage).init(p)
    initial = ck.adam_count(opt)
    info.update(resumed_batches=len(history), resumed_steps=initial, nn=sum(x.size for x in jax.tree.leaves(p)))
    print(a.arm, a.stage, "resumed", len(history), "parameters", info["nn"], "parent", parent, flush=True)
    total = 1 if a.stage == "F" else len(cfg["order"])
    log = base / f"session-{len(history):03}-{time_ns()}.json"
    write(log, info)
    for i in range(len(history) + 1, total + 1):
        p, opt, r = fit_batch(a, proc, device, data, cfg, p, opt, i, initial, last)
        last = ck.save(base, r, p, opt)
        history.append(r)
        initial = r["step"]
        summary = summarize(history)
        write(base / "progress.json", dict(last=last, **summary))
        print(
            a.arm,
            a.stage,
            "batch",
            i,
            "seen",
            summary["seen"],
            "full",
            summary["full_update"],
            "steps",
            initial,
            "batch_s",
            round(r["wall_s"], 2),
            "mean",
            summary["mean_loss"],
            "peak_MiB",
            round(summary["peak_mib"]),
            flush=True,
        )
        verify(len(history) < 3 or initial > 0, "systematic failed updates")
    runtime.finish(info)
    verify(spec.catalog(a.root, info["dataset"])[0]["norm"] == data["norm"], "normalization drift")
    rows, link = ck.chain(base, cfg)
    result = summarize(rows)
    verify(link == last and len(rows) == total and initial == result["step"], "terminal chain")
    if a.stage != "F":
        verify(sorted(result["coverage"]) == sorted(spec.pool()), "incomplete epoch")
    else:
        base = base / "probe"
        base.mkdir(exist_ok=True)
    record = dict(
        runtime=info,
        config=cfg,
        last=link,
        pilot=a.stage == "F",
        **result,
        **store.elapsed(start),
    )
    print("sealed", store.seal(base, record), "updates", initial, "station_days", result["station_days"], flush=True)


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--stage", required=True, choices=spec.STAGES)
    parser.add_argument("--arm", required=True, choices=spec.ARMS)
    parser.add_argument("--dataset", required=True, help="pinned fixed-pool receipt")
    parser.add_argument("--initial", help="shared initial receipt required for P only")
    args = parser.parse_args()
    verify(bool(args.initial) == (args.stage == "P"), "P uses the registered initial, later stages use parent")
    train(args)
