"""No teacher, correction or state reset in D1 autonomous forecasts."""

import argparse
import json
import traceback
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_audit as history
from . import bridge_cold_run, compact_run, daily_labels, daily_run
from . import bridge_origin_data as data
from . import bridge_origin_fit as fit
from . import bridge_origin_teacher as t
from . import compact_package as pkg
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

MODES = ("strict", "signed")
SOURCES = (*fit.SOURCES, "bridge_origin_eval")


def forward(q, case, p, norm, *, signed=False, remat=False):
    """The public cold or C108 path, with physical parameter multipliers from dawn one."""
    from . import bridge_origin_loss, rooted_model, signed_rooted

    if q.shape != (4,):
        raise ValueError("four multipliers")
    site, column, base, seed, days = case
    if seed is not None:
        return bridge_origin_loss.unroll(
            p, norm, site, column, q * base, seed, days, signed=signed, trace=False, remat=remat
        )
    model = signed_rooted if signed else rooted_model
    return model.integrate(site, column, q * base, days, p, norm, remat=remat)


def runs(group):
    verify(group in ("control", *data.START), "forecast weights")
    for site in data.SITES:
        for mode in MODES:
            for origin in data.START:
                yield site, mode, origin, 2011 - data.START[origin], "base"
                if group == "control":
                    return
            for arm in ("base", *t.PROBES):
                yield site, mode, "cold", 6, arm


def name(site, mode, origin, years, arm):
    return f"{site[:3]}-{mode}-{origin}-{years}-{arm}"


def old_daily(root, key, origin):
    """B15 historical context, never used as an initializer."""
    lock = t.locked(key)
    if origin == "cold":
        folder = root / t.HOME / "cold1961" / key[:3] / "hybrid50_01"
        old, digest = history.sealed(folder)
        verify(digest == lock["hybrid50"] and old["model"] == bridge_cold_run.MODEL, "50-year historical fit")
        return pkg.read_npz(folder / "daily.npz", old["files"]["daily"])
    verify(origin == "warm", "context origin")
    path = root / history.OLD
    row = json.loads(t.verified(path / "run.json", history.OLD_REPORT))["sites"][key]["backends"]["strict"]
    verify(row["attempt_receipt"] == lock["old_strict"] and row["status"] == "ok", "48-year historical fit")
    return pkg.read_npz(path / key / "strict/base.npz", row["daily"])


def reference(root, key, origin):
    lock = t.locked(key)
    if origin == "cold":
        return t.physical(root, key)
    verify(origin == "warm", "matched physics")
    folder = root / history.LONG / "control" / key
    row = json.loads(t.verified(folder / "run.json", lock["old_control"]))
    verify(
        row["multipliers"] == [1.0] * 4 and row["origin"]["bundle"]["start"]["checkpoint_sha256"] == lock["c108"],
        "historical physical control",
    )
    return pkg.read_npz(folder / "daily.npz", row["daily"])


def probe_data(root, key, base):
    folder = root / t.OUT / key[:3] / "response01"
    r, digest = history.sealed(folder)
    verify(
        r["kind"] == "response"
        and r["inputs"] == t.locked(key)["inputs"]
        and r["source"] == scripts(t.SOURCES)
        and r["protocol"] == t.PROTOCOL
        and r["years"] == 6
        and tuple(r["arms"]) == t.PROBES,
        "response receipt",
    )
    d = dict(base=base["obs"][:2190])
    for k in t.PROBES:
        entry = r["arms"][k]
        np.testing.assert_array_equal(entry["parameters"], np.asarray(r["params"]) * daily_labels.ARMS[k])
        fields = pkg.read_npz(folder / (k + ".npz"), entry["sha"])
        np.testing.assert_array_equal(fields["clock"], base["clock"][:2190])
        d[k] = fields["obs"]
    return d, digest


def check_daily(case, fields, final, after_one=None):
    np.testing.assert_array_equal(fields["clock"], case.days.end_clock)
    if case.seed is not None:
        return bridge_cold_run.audit("hybrid", fields, after_one, final, float(case.seed[:12].sum()))
    return daily_run.audit(fields, case.column, final)


def collect(args, ident, weights, report):
    import jax

    from . import bridge_cold_model

    builds, attempts = report["builds"], report["attempts"]
    compiled = {}
    previous = None

    def kernel(key, fn, values):
        if key not in compiled:
            compiled[key], builds[key] = compact_run.compile_checked(fn, *values)
        return compiled[key]

    for info in runs(args.group):
        site, mode, origin, years, arm = info
        label = name(*info)
        if site != previous:
            weather = {g: data.weather(args.root, ident, site, g)[0] for g in data.START}
            previous = site
        case = weather[origin]
        if years == 6:
            case = case._replace(days=t.prefix(case.days, 0, 6))
        q = np.asarray(daily_labels.ARMS[arm])
        key = f"{origin}-{mode}-{years}"
        values = jax.block_until_ready(jax.device_put((q, case, *weights)))
        exe = kernel(key, partial(forward, signed=mode == "signed"), values)
        row = attempts[label] = dict(
            site=site, origin=origin, mode=mode, arm=arm, years=years, parameters=(case.params * q).tolist()
        )
        (error, output), timing = compact_run.measured(lambda: jax.block_until_ready(exe(*values)))
        row.update(timing)
        if error.get() is not None:
            row.update(status="failed", error=error.get())
            verify(args.group != "control", row["error"])
        else:
            end, daily = jax.device_get(output)
            z = pkg.flatten(daily)
            after = None
            if origin == "cold":
                day = jax.tree.map(lambda v: v[0], case.days)
                first = jax.device_put((case.site, case.column, q * case.params, case.seed, day, *weights))
                (after, one, _), _time = compact_run.execute(
                    kernel("first", bridge_cold_model.hybrid_first, first), *first
                )
                row["first"] = t.compare({k: v[0] for k, v in z.items()}, pkg.flatten(one))
            row.update(audit=check_daily(case, z, end, after), negative_days=int(np.sum(z["obs"][:, 0] < 0)))
            if args.group == "control":
                row["zero_change"] = t.compare(z, old_daily(args.root, site, origin))
            row.update(
                status="ok",
                daily=pkg.save_npz(args.output / (label + ".npz"), z),
                final=pkg.save_npz(args.output / (label + "-end.npz"), pkg.flatten(dict(state=end))),
            )
        write(args.output / "run.json", report)
        print(label, row["status"], row["wall_s"], row.get("error", row.get("zero_change")), flush=True)


def sealed(folder, group):
    r, digest = history.sealed(folder)
    verify(
        r["group"] == group
        and r["protocol"] == t.PROTOCOL
        and r["source"] == scripts(SOURCES)
        and tuple(r["attempts"]) == tuple(name(*z) for z in runs(group)),
        "forecast receipt",
    )
    return r, digest


def run(args):
    start, cpu = perf_counter(), process_time()
    args.output.mkdir(parents=True, exist_ok=False)
    r = dict(group=args.group, protocol=t.PROTOCOL, source=scripts(SOURCES), builds={}, attempts={})
    try:
        proc, ident = runtime(args)
        r.update(identity(args), runtime=ident)
        verify(r["physics"] == t.native.PHYSICS, "physical source")
        if args.group == "control":
            weights = bridge_cold_run.frozen(args.root)
            r.update(model=bridge_cold_run.MODEL)
        else:
            control, previous = sealed(args.control, "control")
            verify(
                control["runtime"] == ident and all(row["status"] == "ok" for row in control["attempts"].values()),
                "zero change",
            )
            p, norm, stamp = fit.weights(args.fit, args.group)
            weights = p, norm
            r.update(model=stamp, control=previous)
        collect(args, ident, weights, r)
        verify(scripts(SOURCES) == r["source"], "forecast source changed")
        r.update(
            wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_mib=proc.memory_info().peak_wset / 2**20
        )
        write(args.output / "run.json", r)
        write(args.output / "complete.json", dict(report=sha((args.output / "run.json").read_bytes())))
    except Exception:
        r.update(error=traceback.format_exc(), wall_s=perf_counter() - start, cpu_s=process_time() - cpu)
        write(args.output / "failure.json", r)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "control", "fit"):
        parser.add_argument("--" + key, type=Path, required=key in ("root", "cache", "output"))
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--group", required=True, choices=("control", *data.START))
    run(parser.parse_args())
