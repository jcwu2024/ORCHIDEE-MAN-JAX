"""Time the predeclared 3-year physical deployment check, independent of six-year scoring.

The two benchmark sites and four targets are fixed. Each site is initialized
once. A second candidate never inherits the previous candidate's last state.
"""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import compact_package as package
from . import compact_run as physical
from . import shared_data, shared_inverse
from . import shared_transfer as stats
from . import transfer_check as check
from .compact_audit import check_file, read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITES = ("131.0-091.0", "213.0-061.0")
TAGS = ("mixed_lo-noise0", "mixed_lo-noise1", "mixed_hi-noise0", "mixed_hi-noise1")
SOURCES = tuple(
    dict.fromkeys(
        check.SOURCES
        + shared_inverse.SOURCES
        + package.SOURCES
        + ("compact_run", "compact_model", "transfer_check_cost")
    )
)
PLAN = Path(__file__).with_name("TRANSFER_CHECK_PLAN.md")


def check_prefix(observed, archive):
    """The six-year reference is used only after the measured run."""
    a = np.asarray(observed)
    verify(a.shape == (check.CAL, 6) and archive.shape == (len(check.CLOCK), 6), "physical interval")
    b = archive[: check.CAL]
    verify(np.isfinite(a).all() and np.isfinite(b).all(), "finite carbon")
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(a[:, 0] == 0, b[:, 0] == 0)
    return dict(max_abs=np.max(abs(a - b), axis=0).tolist(), zero_days=int((a[:, 0] == 0).sum()))


def records(args):
    receipt = read_json(args.check / "complete.json")
    record = read_json(args.check / "report.json", receipt["report"])
    verify(
        receipt["round"] == record["round"] == "first" and record["audit"] == check.FIRST_AUDIT,
        "first-round verification",
    )
    verify(
        record["source"]["scripts"] == scripts(check.SOURCES)
        and Path(record["panel"]).resolve() == args.panel.resolve(),
        "verification identity",
    )
    audit = read_json(args.audit, check.FIRST_AUDIT)
    methods = {
        k: check.completed(folder, block, "test")
        for k, folder, block in zip(
            check.METHODS, (args.main, args.weighted), (audit["primary"], audit["methods"]["metric"]), strict=True
        )
    }
    rows, _, _ = check.cohort(SimpleNamespace(round="first", panel=args.panel), audit, methods)
    selected = [row for row in rows if row["status"] == "admitted"][:2]
    verify(tuple(r["site"] for r in selected) == SITES, "benchmark roster")
    for k, m in methods.items():
        part = record["methods"][k]
        verify(m["digest"] == part["run"] and tuple(m["record"]["contract"]["tags"]) == TAGS, "benchmark targets")
        targets = {(r["site"], r["tag"]): r for r in part["experiments"]}
        verify(len(targets) == len(part["experiments"]) and targets.keys() == m["rows"].keys(), "complete decisions")
        m["checks"] = targets
    return receipt["report"], selected, methods


def measure(cache, case, q):
    import jax

    from .compact_model import integrate

    began, cpu = perf_counter(), process_time()
    opts = SimpleNamespace(scale=q, resume=None, days=check.CAL)
    source = dict(origin=case.origin, source=scripts(package.SOURCES + ("compact_run",)))
    values = physical.start(opts, (case.site, case.state, case.params, case.days, None, None), source)
    verify(
        source["contract"]["mode"] == "control" and source["offset"] == 0 and source["days"] == check.CAL,
        "unlearned 3y",
    )
    np.testing.assert_array_equal(values[3].end_clock, check.CLOCK[: check.CAL])
    exe, build = cache.get("physical-3y", integrate, *values)
    (end, daily), sample = physical.execute(exe, *values)
    fields = package.flatten(jax.device_get(daily))
    audit = physical.audit(fields, jax.device_get(values[1]), jax.device_get(end), 0, 1963)
    projected = stats.project(fields["obs"])
    result = dict(
        q=np.asarray(q).tolist(),
        parameters=np.asarray(values[2]).tolist(),
        start_clock=source["initial_clock"],
        last_clock=audit["last_clock"],
        closure=audit["closure"],
        build=build,
        sample=sample,
        projection=projected.tolist(),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - began,
    )
    return fields["obs"], result


def site(args, ident, physics_tree, row, methods, cache):
    code = row["site"]
    case = shared_data.load_case(args.panel, ident, physics_tree, row)
    observed, base = measure(cache, case, np.ones(4))
    labels, proof = shared_inverse.panel_reference(args.panel, row, case, "base")
    base.update(reference=proof, prefix=check_prefix(observed, labels["obs"]))
    del labels
    result = dict(origin=case.origin, base=base, candidates={})
    for k, method in methods.items():
        record = method["record"]
        entry = record["sites"][code]
        verify(
            record["runtime"]["source_sha256"] == ident["source_sha256"]
            and all(entry[key] == case.origin[key] for key in ("case", "initial", "weather"))
            and entry["base_reference"] == proof,
            "baseline provenance",
        )
        np.testing.assert_array_equal(entry["baseline"], case.params)
        candidates = result["candidates"][k] = {}
        for tag in TAGS:
            item = entry["results"][tag]
            review = method["checks"][code, tag]
            verify(
                item["status"] == review["status"] == "ok" and review["archive"] == item["archive"], "benchmark replay"
            )
            q = np.asarray(item["diagnostics"]["q"])
            np.testing.assert_array_equal(q * case.params, item["physical_parameters"])
            obs, candidate = measure(cache, case, q)
            np.testing.assert_array_equal(candidate["parameters"], item["physical_parameters"])
            start, cpu = perf_counter(), process_time()
            decision = check.decide(base["projection"], candidate["projection"], item["observations"], item["sigma"])
            candidate.update(
                decision=decision, decision_cost=dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - start)
            )
            archived = stats.read_daily(
                method["folder"] / code / (tag + ".npz"), item["archive"], check.CLOCK, replay=True
            )
            candidate.update(prefix=check_prefix(obs, archived), archive=item["archive"])
            stats.close(decision, review["decision"], "deployment decision")
            proposal = check.cost(item, method["rows"][code, tag])
            stats.close(proposal, review["cost"], "original budget")
            candidate.update(original=proposal, optimizer_cpu=record["cpu"])
            candidates[tag] = candidate
            print(code, k, tag, decision["accepted"], candidate["sample"], flush=True)
    return result


def costs(sites):
    """Separate execution from building and full-process accounting, without dividing six-year times."""
    verify(tuple(sites) == SITES, "timing sites")
    bases = [s["base"] for s in sites.values()]
    result = {}
    for k in check.METHODS:
        candidates = []
        for s in sites.values():
            entries = s["candidates"][k]
            verify(tuple(entries) == TAGS, "timing targets")
            candidates.extend(entries.values())
        solves = [r["original"]["optimizer"] for r in candidates]
        six = [r["original"]["six_year_candidate_replay"] for r in candidates]
        b = [stats.duration(row["sample"]) for row in bases]
        a = [stats.duration(row["sample"]) for row in candidates]
        decisions = [stats.duration(row["decision_cost"]) for row in candidates]
        result[k] = dict(
            targets=len(candidates),
            unique_bases=len(b),
            proposal=stats.sum_times(solves),
            baseline=stats.sum_times(b),
            candidate=stats.sum_times(a),
            decision=stats.sum_times(decisions),
            separate_six_year_candidate_replay=stats.sum_times(six),
            proposal_plus_check_baseline_in_hand=stats.sum_times(solves + a + decisions),
            proposal_plus_check_share_by_site=stats.sum_times(solves + a + decisions + b),
            proposal_plus_check_charge_per_target=stats.sum_times(solves + a + decisions + b * len(TAGS)),
        )
    return result


def run(args):
    t, c = perf_counter(), process_time()
    verify(shared_inverse.available_virtual() > 6 * 2**30, "system commit")
    proc, ident = runtime(args)
    meta = identity(args)
    verify(
        meta["physics"] == check.confirm_protocol.PHYSICS
        and all(
            os.getenv(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PJRT_NPROC", "OMP_NUM_THREADS")
        ),
        "single CPU and physical tree",
    )
    proof, rows, methods = records(args)
    meta.update(
        runtime=ident,
        environment={k: os.getenv(k) for k in physical.ENV},
        plan=sha(PLAN),
        check=proof,
        source=scripts(SOURCES),
        inverse={k: m["digest"] for k, m in methods.items()},
        names=physical.PARAMS,
        days=check.CAL,
        sites={},
    )
    args.output.mkdir(exist_ok=False, parents=True)
    shared_inverse.memory_watch(proc, args.output)
    cache = shared_inverse.Executables()
    for row in rows:
        meta["sites"][row["site"]] = site(args, ident, meta["physics"], row, methods, cache)
        write(args.output / "progress.json", meta)
    verify(meta["source"] == scripts(SOURCES) and meta["plan"] == sha(PLAN), "sources changed")
    check_file(args.check / "report.json", proof)
    for m in methods.values():
        check_file(m["folder"] / "run.json", m["digest"])
    meta.update(
        totals=costs(meta["sites"]),
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        executable_count=len(cache.items),
    )
    write(args.output / "report.json", meta)
    write(args.output / "complete.json", dict(report=sha(args.output / "report.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "audit", "check", "main", "weighted", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    run(parser.parse_args())
