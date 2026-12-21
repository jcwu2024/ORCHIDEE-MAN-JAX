"""B13a. Observe the accepted physical soil nodes at every half-hour without changing a transition."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--cpu", required=True, type=int)
    cli.add_argument("--shard", required=True, choices=("pilot", "0", "1", "2"))
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])


# ruff: noqa: E402
import jax
import jax.numpy as jnp
import numpy as np

from . import bridge_soil_archive as arc
from . import compact_model, compact_package, compact_run, daily_labels
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = arc.BASE.parent / "nodes"
PLAN = Path(__file__).with_name("BRIDGE_NODES_CAPTURE_PROTOCOL.md")
PROTOCOL = "1362c42a2bbf795e64eda075dd34a4b6d92b0c152b8c006cfff8c732190ce9e6"
ARCHIVE = "0d25b9441e028655530a618f1997a2b27d65f2ca94f50f73021202c79ba12c22"
SOURCES = tuple(dict.fromkeys(arc.SOURCES + compact_package.SOURCES + ("compact_run", "bridge_nodes_capture")))
SHARDS = ("0", "1", "2")
PILOT = "021.0-111.0"
SHAPE = (arc.DAYS, 48, 11)
ATOL = 1.0e-8


def capture(site, initial, params, days):
    """Keep daily_labels.simulate readouts and append the actual HYDROL state, after update."""

    def step(old, day):
        state, (daily, detail) = compact_model.advance(site, old, params, day, trace=True)
        _, x, e, w, t, _, column, _ = detail

        def inlet(first, ends):
            return jnp.concatenate((first[None], ends[:-1]))

        labels = dict(
            humrel=inlet(old.fast.humrel, w.humrel),
            qsurf=inlet(old.fast.qsurf, e.qsurf),
            growth=w.growth,
            stempdiag=t.next_state.stempdiag[:, 0],
            shumdiag=w.shumdiag,
            gpp=x.gpp,
            gsmean=x.gsmean,
            active=x.assimilate,
            transpir=e.transpir,
            wet=e.wet,
            bare=e.bare,
            temp_sol=e.temp_sol,
            next_humrel=state.fast.humrel,
            next_qsurf=state.fast.qsurf,
            store=state.fast.soil.store,
            us=state.fast.soil.soil.us,
            lai=old.plant.lai,
            vcmax=old.plant.vcmax,
            veget=old.plant.veget,
            temp_growth=old.plant.temp_growth,
            carbon=state.plant.carbon,
        )
        return state, (daily, labels, column.soil.mc)

    return jax.lax.scan(step, initial, days)


def cases(shard, sites):
    verify(len(set(sites)) == len(sites) == 58 and sites == sorted(sites) and PILOT in sites, "B13a roster")
    if shard == "pilot":
        return [(PILOT, "base")]
    verify(shard in SHARDS, "unexpected B13a shard")
    return [(s, arm) for s in sites[int(shard) :: len(SHARDS)] for arm in arc.ARMS]


def compare(fields, old):
    """Each source field, with separate discrete support and light response tests."""
    verify(set(fields) == set(old), "changed original readout keys")
    differences = {}
    for k, y in fields.items():
        x = old[k]
        verify(x.shape == y.shape and x.dtype == y.dtype, (k, "readout layout"))
        if y.dtype.kind == "f":
            diff = float(np.max(abs(x - y)))
            verify(diff <= ATOL, (k, "physical difference", diff))
            differences[k] = diff
        else:
            np.testing.assert_array_equal(x, y, err_msg=k)
    for name, thresholds in (
        ("roots", (0.0,)),
        ("shumdiag", (0.0, 1.0)),
        ("humrel", (0.0, 1.0e-8)),
        ("next_humrel", (0.0, 1.0e-8)),
        ("growth", (0.0,)),
        ("us", (0.0,)),
    ):
        for cut in thresholds:
            if cut == 1.0:
                np.testing.assert_array_equal(old[name] == cut, fields[name] == cut, err_msg=name)
            else:
                np.testing.assert_array_equal(old[name] > cut, fields[name] > cut, err_msg=name)
    np.testing.assert_array_equal(old["obs"][:, 0] == 0, fields["obs"][:, 0] == 0)
    return dict(
        fields=len(old), maximum=max(differences.values()), different={k: d for k, d in differences.items() if d}
    )


def node_checks(mc, moisture, shape=SHAPE):
    verify(mc.dtype == np.float64 and mc.shape == shape and np.isfinite(mc).all(), "B13a node array")
    np.testing.assert_array_equal(mc[:, -1], moisture)
    low = mc.min(-1)
    high = mc.max(-1)
    verify(low.min() > 0 and high.max() <= 0.41 + 1.0e-12, "B13a node limits")
    under = high < 0.057
    compatible = (low >= 0.057 - 1.0e-12) | (under & ((high - low) <= 1.0e-12))
    return dict(
        minimum=float(low.min()),
        maximum=float(high.max()),
        under=int(under.sum()),
        mixed=int(((low < 0.057) & ~under).sum()),
        incompatible=int((~compatible).sum()),
        saturated_above=int((high > 0.41).sum()),
        end_exact=True,
    )


def store(path, mc):
    with path.open("xb") as f:
        np.save(f, mc, allow_pickle=False)
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), mc)
    return dict(file=path.name, sha=sha(path), bytes=path.stat().st_size)


def load(path, proof, mmap=False):
    verify(
        path.name == proof["file"] and path.stat().st_size == proof["bytes"] and sha(path) == proof["sha"],
        "B13a node file",
    )
    a = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
    verify(a.shape == SHAPE and a.dtype == np.float64, "B13a node file format")
    return a


def inputs(data, site, arm, archive):
    case = data.case(site, 6)
    _, _, directory, row = data.paths[(site, 6)]
    ticket = archive["receipts"][site]
    verify(
        row["site"] == site
        and row["case"] == ticket["case"] == case.origin["case"]
        and row["arms"] == ticket["reference"]
        and row["report"] == ticket["report"]
        and int(case.state.clock) == arc.CLOCK
        and int(np.asarray(case.site.heat.njsc).item()) == 2,
        "B13a site and restart",
    )
    np.testing.assert_array_equal(case.days.end_clock, arc.CLOCK + 48 * np.arange(1, arc.DAYS + 1))
    np.testing.assert_array_equal(case.days.new_year, np.arange(arc.DAYS) % 365 == 0)
    params, old = arc.shared_data.reference(directory, row, case, arm)
    np.testing.assert_array_equal(ticket["arms"][arm]["params"], params)
    np.testing.assert_array_equal(case.params * np.asarray(daily_labels.ARMS[arm]), params)
    return case, params, old, ticket


def attempt(data, site, arm, archive, exe, folder, report, pilot):
    c, t = process_time(), perf_counter()
    case, actual, old, source = inputs(data, site, arm, archive)
    values = jax.block_until_ready(jax.device_put((case.site, case.state, actual, case.days)))
    if exe is None:
        exe, report["build"] = compact_run.compile_checked(capture, *values)
        print("compiled", report["build"], flush=True)
    out, timing = compact_run.execute(exe, *values)
    end, (daily, labels, mc) = jax.device_get(out)
    fields = compact_package.flatten(daily)
    checks = compact_run.audit(fields, case.state, end, 0, 1963)
    verify(not (fields.keys() & labels.keys()), "colliding fields")
    fields.update(labels)
    measured = daily_labels.validate(fields, case.days.end_clock, case.state)
    proof = compare(fields, old)
    stats = node_checks(mc, fields["moisture"])
    if pilot:
        reference = pilot["receipts"][PILOT + "/base"]["nodes"]
        np.testing.assert_array_equal(mc, load(folder.parent.parent / "pilot" / reference["file"], reference))
    packet = store(folder / f"{site}-{arm}.npy", mc)
    receipt = dict(
        site=site,
        arm=arm,
        case=source["case"],
        report=source["report"],
        label=source["reference"][arm],
        params=actual.tolist(),
        checks=proof,
        **stats,
        closure=checks["closure"],
        last_clock=checks["last_clock"],
        min_soil_K=checks["min_soil_K"],
        zero_days=measured["zero_days"],
        active=measured["active"],
        nodes=packet,
        execution=timing,
        pilot_repeated=bool(pilot),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
    )
    return exe, receipt


def sealed(path, shard, archive):
    marker = read_json(path / "complete.json")
    r = read_json(path / "run.json", marker["run"])
    expected = cases(shard, archive["sites"])
    verify(
        marker == dict(run=marker["run"], arms=len(expected))
        and r["shard"] == shard
        and r["protocol"] == sha(PLAN) == PROTOCOL
        and r["archive"] == ARCHIVE
        and r["source"] == scripts(SOURCES)
        and r["physics"] == arc.trace.replay.PHYSICS
        and r["environment"] == ENV
        and r["runtime"] == archive["runtime"]
        and r["runtime"]["x64"]
        and r["backend"] == "cpu"
        and r["sites"] == archive["sites"]
        and tuple(r["arms"]) == arc.ARMS
        and list(r["receipts"]) == [s + "/" + a for s, a in expected]
        and not (path / "failure.json").exists(),
        "B13a capture receipt",
    )
    for s, a in expected:
        x = r["receipts"][s + "/" + a]
        y = archive["receipts"][s]
        verify(
            (x["site"], x["arm"]) == (s, a)
            and x["case"] == y["case"]
            and x["label"] == y["reference"][a]
            and x["report"] == y["report"]
            and x["params"] == y["arms"][a]["params"]
            and x["end_exact"]
            and x["last_clock"] == arc.CLOCK + arc.DAYS * 48
            and x["checks"]["maximum"] <= ATOL
            and x["pilot_repeated"] == (shard != "pilot" and s == PILOT and a == "base")
            and x["nodes"]["file"] == f"{s}-{a}.npy"
            and (path / x["nodes"]["file"]).stat().st_size == x["nodes"]["bytes"],
            "B13a entry receipt",
        )
    return r, marker["run"]


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    arc.trace.batch_parents.check_runtime(args, ids)
    base = args.root / BASE
    shard = args.shard
    path = base / ("pilot" if shard == "pilot" else "capture/" + shard)
    ar, digest = arc.sealed(args.root / arc.BASE / "archive")
    verify(
        path.resolve() == args.output.resolve()
        and sha(PLAN) == PROTOCOL
        and digest == ARCHIVE
        and ar["runtime"] == ident
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B13a sources or training scope",
    )
    pilot, proof = (None, None) if shard == "pilot" else sealed(base / "pilot", "pilot", ar)
    data = arc.trace.inputs(args.root, ident)
    verify(ar["sites"] == sorted(data.rows) and ar["selection"] == data.evidence, "B13a roster evidence")
    names = cases(shard, ar["sites"])
    report = dict(
        **ids,
        runtime=ident,
        source=scripts(SOURCES),
        protocol=PROTOCOL,
        archive=digest,
        shard=shard,
        environment=ENV,
        sites=ar["sites"],
        arms=list(arc.ARMS),
        pilot=proof,
        receipts={},
    )
    path.mkdir(exist_ok=False, parents=True)
    exe = None
    current = None
    try:
        for s, a in names:
            current = s + "/" + a
            repeat = pilot if s == PILOT and a == "base" else None
            exe, r = attempt(data, s, a, ar, exe, path, report, repeat)
            report["receipts"][current] = r
            mem = proc.memory_info()
            report.update(
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
                peak_mib=mem.peak_wset / 2**20,
                peak_commit_mib=mem.peak_pagefile / 2**20,
            )
            write(path / "run.json", report)
            verify(proc.cpu_affinity() == [args.cpu], "B13a CPU")
            print(
                shard,
                len(report["receipts"]),
                current,
                r["execution"]["cpu_s"],
                r["checks"]["maximum"],
                r["incompatible"],
                round(report["cpu_s"], 2),
                round(report["peak_commit_mib"]),
                flush=True,
            )
        verify(
            report["source"] == scripts(SOURCES)
            and sha(PLAN) == PROTOCOL
            and arc.sealed(args.root / arc.BASE / "archive")[1] == digest,
            "B13a change during capture",
        )
        write(path / "complete.json", dict(run=sha(path / "run.json"), arms=len(names)))
        print("complete", sealed(path, shard, ar)[1], report["cpu_s"], report["peak_mib"], flush=True)
    except Exception as err:
        write(
            path / "failure.json",
            dict(
                reason=repr(err),
                current=current,
                history=report,
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
                peak_mib=proc.memory_info().peak_wset / 2**20,
            ),
        )
        raise


if __name__ == "__main__":
    run(cli)
