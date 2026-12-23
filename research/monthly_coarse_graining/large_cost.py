"""One D3 real-data cost measurement. Does not publish trained weights."""

import json
from time import perf_counter, process_time

import numpy as np

from . import bridge_origin_data, bridge_origin_fit, large_check
from . import compact_package as pkg
from . import teacher50_data as pilot
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_data as data
from . import teacher_bulk_inputs as source
from .delivery_capture import verify
from .fit_horizon import write

PROTOCOL = "820e0bb2c346e3f07b194e8767d18e33e9f24e5e673e1498faae440f56295529"
GATE = "f98343fcdd5add4d0c394f789c7d35c3216309f8698c598c58d2640665896c54"
SITE = store.SITES[0]
SEED = 43
COUNTS = {"m48": 34512, "m96": 75504, "wide": 261424, "lstm": 343424}
KINDS = ("probe", "conditional", "joint", "speed")
SOURCES = tuple(
    dict.fromkeys(
        (
            *data.SOURCES,
            *bridge_origin_fit.SOURCES,
            "daily_inverse",
            "bridge_runtime_core",
            "large_boundary",
            "large_model",
            "large_loss",
            "large_speed",
            "large_check",
            "large_cost",
        )
    )
)


def check_run(root):
    store.origin.verified(bulk.HERE / "LARGE_COST_PROTOCOL.md", PROTOCOL)
    r = json.loads(store.origin.verified(root / bulk.OUT / "runtime02" / "runtime.json", GATE))
    verify(r["passed"] and r["actual_backend"] == "cpu", "runtime check")
    return r


def initialize(root, architecture, record):
    import jax

    from . import large_boundary

    before = perf_counter(), process_time()
    pins = bulk.pilot()["sites"][SITE]
    site = data.training_site(root, SITE, "base", pins["accept"])
    row = site.example("base")

    def stream():
        yield row
        for arm in bulk.BASE[1:]:
            yield site.example(arm)

    norm = pilot.normalize(stream())
    p = large_boundary.initialize(architecture, seed=SEED)
    size = sum(x.size for x in jax.tree.leaves(p))
    verify(size == COUNTS[architecture] and all(a.dtype == np.float64 for a in jax.tree.leaves((norm, p))), "weights")
    record.update(
        inputs=pins["inputs"],
        accept=pins["accept"],
        index=site.index_digest,
        norm={k: v.tolist() for k, v in pkg.flatten(norm).items()},
        source_arms=bulk.BASE,
        seed=SEED,
        parameters=size,
        weather_days=len(row.obs),
        normalization=store.elapsed(before),
    )
    return row, p, jax.device_put(norm)


def check_identity(root, kind, architecture, record):
    if kind == "probe":
        return
    stage = f"cost-{architecture}-probe"
    report, digest = bulk.receipt(source.successful(root, SITE, stage), stage, SITE, SOURCES)
    verify(
        report["architecture"] == architecture
        and report["protocol"] == PROTOCOL
        and report["kind"] == "probe"
        and report["runtime"] == record["runtime"]
        and set(report["checks"]) == set(large_check.RATE)
        and all(report[k] == record[k] for k in ("seed", "norm", "inputs", "accept", "index", "parameters")),
        "unmatched probe",
    )
    record["probe"] = digest


def run(args, record):
    import jax

    _, arch, kind = args.stage.split("-")
    verify(args.site == SITE and arch in COUNTS and kind in KINDS, "one training-site cost experiment")
    check_run(args.root)
    record.update(architecture=arch, kind=kind, protocol=PROTOCOL, gate=GATE, retained_updates=0)
    example, p, norm = initialize(args.root, arch, record)
    check_identity(args.root, kind, arch, record)
    print(arch, kind, record["parameters"], record["normalization"], flush=True)
    if kind == "probe":
        short = large_check.prefix(example, 2)
        record.update(checks={}, references={}, days=len(short.obs))

        def capture(grad, loss, gn, build, timing):
            key = record["active"]
            arrays = {str(i): np.asarray(x) for i, x in enumerate(jax.tree.leaves(grad))}
            digest = store.saved(args.output / f"{key}-grad.npz", arrays)
            result = dict(gradient=digest, loss=loss, norm=gn, build=build, timing=timing)
            record["references"][key] = result
            write(args.output / f"{key}-reverse.json", result)

        for key in large_check.RATE:
            record["active"] = key
            result = large_check.compare(p, norm, short.item(key), key, capture=capture)
            record["checks"][key] = result
            print(key, result["loss"], result["grad_norm"], result["jvp"], result["fd"], flush=True)
            del record["active"]
    elif kind in large_check.RATE:
        record.update(days=len(example.obs), optimizer={})
        large_check.train_probe(p, norm, example.item(kind), kind, record["optimizer"])
    else:
        from . import large_speed

        del example
        start, days, _, _ = source.load(source.inputs(args.root, SITE), SITE, digest=record["inputs"])
        case = bridge_origin_data.Case(**start, days=days)
        timing = large_speed.measure(case, p, norm)
        record.update(days=len(days.end_clock), speed=timing)
        print(arch, timing["status"], timing["strict"]["status"], flush=True)
        verify(timing["days"] == 18250 and timing["status"] == "ok", "50-year signed forecast or AD")
    check_run(args.root)


if __name__ == "__main__":
    stages = [f"cost-{model}-{kind}" for model in COUNTS for kind in KINDS]
    args = bulk.arguments(__doc__, stages).parse_args()
    verify(args.site == SITE, "only 021")
    bulk.job(args, SOURCES, run)
