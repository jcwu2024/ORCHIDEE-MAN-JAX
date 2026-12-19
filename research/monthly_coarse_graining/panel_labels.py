"""Generate original compact physical labels for the frozen spatial panel."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time, sleep
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import daily_labels as native
from .archive_panel import selection
from .compact_run import PARAMS, audit, compile_checked, execute, interval, read_case
from .compact_sites import file_sha
from .daily_fit import FIT_ARMS, labels
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

DAYS = 2190
ARM_PLAN = {"train": FIT_ARMS, "validation": ("base", "mixed_lo", "mixed_hi"), "test": ("base", "mixed_lo", "mixed_hi")}
PEAK_MIB = 1.8 * 1024


def plan(group):
    return ARM_PLAN[group]


def admission(panel, site, group, selection_sha):
    """Accept only the exact case and terminal receipt assigned to this site."""
    path = panel / "receipts" / f"{site}.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    r = json.loads(raw)
    verify(
        r["site"] == site and r["group"] == group and r["selection_sha256"] == selection_sha, "case admission identity"
    )
    if r["status"] == "prepared":
        return None
    verify(r["status"] in ("admitted", "excluded", "failed"), "case terminal state")
    if r["status"] == "admitted":
        case = panel / "cases" / site
        verify(
            Path(r["case"]).resolve() == case.resolve() and file_sha(case / "case.json") == r["case_sha256"],
            "admitted case changed",
        )
        verify(Path(r["weather"]).resolve() == (panel / "weather" / site).resolve(), "admitted weather path")
    return r, sha(raw)


def checked_input(values, record, case):
    site, state, params, days, _, _ = values
    origin = record["origin"]
    verify(origin["mode"] == "control" and origin["case"] == case["case_sha256"], "physical case origin")
    verify(
        origin["bundle"]["site_code"] == case["site"]
        and origin["bundle"]["panel_selection"] == case["selection_sha256"],
        "panel bundle",
    )
    verify(
        origin["initial"] == case["initial_sha256"]
        and origin["weather"] == case["weather_sha256"]
        and origin["forcing"] == case["atmosphere_sha256"],
        "admitted input digests",
    )
    verify(len(days.end_clock) == DAYS and int(state.clock) == 35040, "panel interval")
    np.testing.assert_array_equal(params, case["checks"]["parameters"])
    return site, state, params, interval(days, int(state.clock), 0, DAYS)


def shape_signature(values):
    import jax

    leaves, tree = jax.tree.flatten(values)
    return tree, tuple((leaf.shape, leaf.dtype, leaf.weak_type) for leaf in leaves)


class Compiler:
    def __init__(self):
        self.key = None
        self.exe = None
        self.build = None

    def get(self, values):
        key = shape_signature(values)
        if key != self.key:
            self.exe = None
            self.exe, self.build = compile_checked(native.simulate, *values)
            self.key = key
            return self.exe, dict(**self.build, reused=False)
        return self.exe, dict(**self.build, reused=True)


def peak(proc):
    value = proc.memory_info().peak_wset / 2**20
    verify(value < PEAK_MIB, "1.8 GiB physical label cap")
    return value


def metadata(record, panel_sha, group, admission_sha, arms):
    record.update(
        format=1,
        days=DAYS,
        arms={},
        parameter_axes=PARAMS,
        script=scripts(("daily_labels",)),
        panel=dict(selection=panel_sha, group=group, admission=admission_sha, arms=list(arms)),
        caller=scripts(("panel_labels",)),
    )
    return record


def resume(folder, expected, names, days):
    """Resume only the original, checked arms of the exact same contract."""
    path = folder / "run.json"
    if not path.is_file():
        write(path, expected)
        return expected
    current = json.loads(path.read_bytes())
    for k in ("format", "days", "origin", "source", "script", "panel", "caller"):
        verify(current[k] == expected[k], "resume contract " + k)
    verify(tuple(current["arms"]) == names[: len(current["arms"])], "partial arm order")
    for name in current["arms"]:
        _, receipt = labels(folder, expected["origin"], name, days)
        verify(receipt["daily"] == current["arms"][name]["sha"], "resume arm")
    return current


def commit_arm(folder, record, name, fields, metrics):
    """Complete one NPZ, journal its digest, and then publish run.json."""
    dest = folder / (name + ".npz")
    pending = folder / (name + ".pending.npz")
    journal = folder / (name + ".pending.json")
    verify(not dest.exists() and not pending.exists() and not journal.exists(), "unresolved arm transaction")
    digest = package.save_npz(pending, fields)
    arm = dict(sha=digest, **metrics)
    write(journal, arm)
    pending.rename(dest)
    record["arms"][name] = arm
    write(folder / "run.json", record)
    journal.unlink()


def restore_pending(folder, record, name):
    """Recover an interrupted rename or journal publication from verified bytes."""
    dest = folder / (name + ".npz")
    pending = folder / (name + ".pending.npz")
    journal = folder / (name + ".pending.json")
    if not journal.exists():
        verify(not pending.exists() and (not dest.exists() or name in record["arms"]), "unresolved arm bytes")
        return False
    arm = json.loads(journal.read_bytes())
    verify(dest.exists() != pending.exists(), "ambiguous arm transaction")
    data = dest if dest.exists() else pending
    verify(file_sha(data) == arm["sha"], "pending label digest")
    if pending.exists():
        pending.rename(dest)
    if name in record["arms"]:
        verify(record["arms"][name] == arm, "pending arm metadata")
    else:
        record["arms"][name] = arm
        write(folder / "run.json", record)
    journal.unlink()
    return True


def label_site(args, ident, proc, compiler, case, admission_sha, group, selection_sha, first_site):
    import jax

    t, c = perf_counter(), process_time()
    site = case["site"]
    folder = args.panel / "labels" / site
    folder.mkdir(parents=True, exist_ok=True)
    names = plan(group)
    run_args = SimpleNamespace(root=args.root, cache=args.cache, cpu=args.cpu, case=Path(case["case"]), learned=False)
    record = identity(run_args)
    raw, met = read_case(run_args, ident, record)
    static, state, params, days = checked_input(raw, record, case)
    verify([r["year"] for r in met["years"]] == list(range(1963, 1969)), "panel forcing years")
    expected = metadata(record, selection_sha, group, admission_sha, names)
    record = resume(folder, expected, names, days)
    values = jax.block_until_ready(jax.device_put((static, state, params, days)))
    for name in names:
        restored = restore_pending(folder, record, name)
        if name in record["arms"]:
            if restored:
                labels(folder, record["origin"], name, days)
            continue
        exe, build = compiler.get(values)
        record["build"] = build
        actual = jax.device_put(np.asarray(params) * np.asarray(native.ARMS[name]))
        (end, (d, z)), timing = execute(exe, values[0], values[1], actual, values[3])
        end, d, z = jax.device_get((end, d, z))
        fields = package.flatten(d)
        metrics = audit(fields, state, end, 0, met["years"][0]["year"])
        verify(not (fields.keys() & z.keys()), "label key collision")
        fields.update(z)
        checks = native.validate(fields, days.end_clock, state)
        if site == first_site and name == "base":
            control = folder / "control"
            verify((control / "run.json").exists(), "first station requires checked ordinary control")
            checks["readout_control"] = native.compare_base(control, record, fields)
        arm = dict(
            multipliers=native.ARMS[name], parameters=np.asarray(actual).tolist(), timing=timing, **metrics, **checks
        )
        record.update(peak_mib=peak(proc), cpu_s=process_time() - c, wall_s=perf_counter() - t)
        commit_arm(folder, record, name, fields, arm)
        # Exercise the public training reader with the exact newly written archive.
        readback, loaded = labels(folder, record["origin"], name, days)
        verify(loaded["daily"] == record["arms"][name]["sha"], "public label readback")
        del end, d, z, fields, readback
        print(site, group, name, "verified", record["peak_mib"], flush=True)
    verify(tuple(record["arms"]) == names, "complete arm plan")
    return dict(
        status="admitted",
        run_sha256=file_sha(folder / "run.json"),
        case_sha256=case["case_sha256"],
        days=DAYS,
        arms={name: record["arms"][name]["sha"] for name in names},
        label_bytes=sum((folder / (name + ".npz")).stat().st_size for name in names),
        peak_mib=peak(proc),
        source=record["source"],
        script=record["script"],
    )


def terminal(panel, site, group, selection_sha):
    p = panel / "label-receipts" / f"{site}.json"
    if not p.is_file():
        return False
    r = json.loads(p.read_bytes())
    verify(r["site"] == site and r["group"] == group and r["selection"] == selection_sha, "label receipt identity")
    verify(r["status"] in ("admitted", "excluded", "failed"), "label terminal state")
    present = admission(panel, site, group, selection_sha)
    verify(present is not None and present[1] == r["case_receipt_sha256"], "terminal case receipt changed")
    if r["status"] == "admitted":
        folder = panel / "labels" / site
        verify(file_sha(folder / "run.json") == r["run_sha256"], "terminal label metadata changed")
        verify(tuple(r["arms"]) == plan(group), "terminal arm plan")
        for name, digest in r["arms"].items():
            verify(file_sha(folder / (name + ".npz")) == digest, "terminal label changed")
    return True


def run(args):
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [4] and os.getenv("PJRT_NPROC") == "1", "CPU4 single process")
    verify(args.wait_seconds >= 1, "poll interval")
    ordered, selection_sha = selection(args.panel / "selection.json")
    first_site = ordered[0][0]
    if args.only_site:
        ordered = [(s, g) for s, g in ordered if s == args.only_site]
        verify(len(ordered) == 1, "site in frozen panel")
    dest = args.panel / "label-receipts"
    dest.mkdir(parents=True, exist_ok=True)
    remaining = [(s, g) for s, g in ordered if not terminal(args.panel, s, g, selection_sha)]
    compiler = Compiler()
    while remaining:
        worked = False
        for site, group in tuple(remaining):
            admitted = admission(args.panel, site, group, selection_sha)
            if admitted is None:
                continue
            case, receipt_sha = admitted
            r = dict(site=site, group=group, selection=selection_sha, case_receipt_sha256=receipt_sha)
            if case["status"] != "admitted":
                r.update(status=case["status"], reason=case.get("reason", "case admission did not complete"))
            else:
                try:
                    r.update(
                        label_site(args, ident, proc, compiler, case, receipt_sha, group, selection_sha, first_site)
                    )
                except Exception as exc:
                    r.update(status="failed", reason=f"{type(exc).__name__}: {exc}", peak_mib=peak(proc))
            write(dest / f"{site}.json", r)
            print(site, group, r["status"], flush=True)
            remaining.remove((site, group))
            worked = True
        if not worked and remaining:
            sleep(args.wait_seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "panel"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cpu", type=int, default=4)
    p.add_argument("--only-site")
    p.add_argument("--wait-seconds", type=int, default=30)
    run(p.parse_args())
