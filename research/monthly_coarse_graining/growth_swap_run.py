"""Run and archive D4 process substitutions for three frozen training sites."""

import argparse
import csv
import os
import subprocess
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import jax
import numpy as np

from . import (
    compact_run,
    growth_plan,
    large_data,
    large_eval,
    large_eval_core,
    large_fit,
    large_reference,
    large_run,
    large_speed,
)
from . import growth_swap as swap
from . import teacher50_store as store
from .daily_boundary import Fields
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SITES = ("293.0-085.0", "301.0-081.0", "305.0-087.0")
MODES = ("strict", "signed")
LIMIT = 6 * 2**30
PERIODS = (("full", slice(None)), ("early", slice(0, 35)), ("late", slice(35, None)))
BASE_SHA = "a9103e80ffaab7035f6280ddcf2b526ad0829810"


def teacher_fields(case, z):
    """Verify the archived boundary phase and rebuild interval-end h/q."""
    n = len(case.days.end_clock)
    np.testing.assert_array_equal(z["clock"][:n], case.days.end_clock)
    end = {}
    for k in ("humrel", "qsurf"):
        current, next_day = z[k][:n], z["next_" + k][:n]
        np.testing.assert_array_equal(current[0, 0], getattr(case.column.fast, k))
        np.testing.assert_array_equal(current[1:, 0], next_day[:-1])
        end[k] = np.column_stack((current[:, 1:], next_day))
    fields = Fields(**end, **{k: z[k][:n] for k in ("growth", "stempdiag", "shumdiag")})
    large_eval_core._boundary_shapes(fields, n)
    verify(all(np.isfinite(v).all() and v.dtype == np.float64 for v in fields), "invalid Teacher fields")
    return fields


def physical_process(case, z):
    n = len(case.days.end_clock)
    w = np.asarray(case.site.geometry.root_weights)
    dry = (z["humrel"][:n] <= 1e-8) & (np.asarray(case.days.air.swdown) > 1e-8)
    stats = [
        z["humrel"][:n].mean(axis=1), dry.sum(axis=1), z["qsurf"][:n].mean(axis=1),
        z["growth"][:n].mean(axis=1), (z["shumdiag"][:n] @ w).mean(axis=1),
        (z["stempdiag"][:n] @ w).mean(axis=1), (z["roots"][:n] > 0).sum(axis=1),
        z["active"][:n].sum(axis=1), z["gsmean"][:n].sum(axis=1),
    ]
    keys = ("limit_w", "limit_n", "resource", "live_carbon", "death", "turnover", "balance")
    return np.column_stack((*stats, *(z["carbon." + k][:n] for k in keys)))


def score(obs, process, physical, physical_proc):
    pred = large_eval_core.annual(obs)
    ref = large_eval_core.annual(physical)
    err = pred - ref
    summary = dict(
        first_day_abs=float(np.max(np.abs(obs[0] - physical[0]))),
        max_day_abs=float(np.max(np.abs(obs - physical))),
        first_material_clock=None,
        periods={},
    )
    changed = np.flatnonzero(np.any(np.abs(obs - physical) > 1e-8, axis=1))
    if changed.size:
        summary["first_material_clock"] = 48 * (int(changed[0]) + 1)
    if len(pred) == 50:
        summary.update(stock_1995=err[34, :2].tolist(), growth_1996_2010=(err[-1, :2] - err[34, :2]).tolist())
    for name, period in PERIODS:
        v = err[period]
        if not len(v):
            continue
        ordered = process.reshape((-1, 365, len(swap.PROCESS)))[period]
        ordered_ref = physical_proc.reshape((-1, 365, len(swap.PROCESS)))[period]
        summary["periods"][name] = dict(
            stock_mae=np.mean(np.abs(v[:, :2]), axis=0).tolist(),
            stock_rmse=np.sqrt(np.mean(v[:, :2] ** 2, axis=0)).tolist(),
            stock_terminal=v[-1, :2].tolist(), flux_annual_bias=v[:, 2:].mean(axis=0).tolist(),
            process=dict(zip(swap.PROCESS, (ordered - ordered_ref).mean(axis=(0, 1)).tolist(), strict=True)),
        )
    return summary


def execute(case, executable, args, signed):
    start, cpu = perf_counter(), process_time()
    error, (terminal, out) = jax.block_until_ready(executable(*args))
    message = error.get()
    terminal, out = jax.device_get((terminal, out))
    row = large_speed.diagnostics(case, (terminal, out.record), message)
    row.update(wall_s=perf_counter() - start, cpu_s=process_time() - cpu, memory=large_speed._memory())
    if message:
        row.update(status="failed", reason=message, first_failure_clock=large_eval_core._failure_clock(message, row))
        return row, None
    ok = (
        row["last_clock"] == int(case.days.end_clock[-1])
        and row["carbon_valid_prefix_days"] == len(case.days.end_clock)
        and np.isfinite(out.process).all()
        and max(row["closure"].values()) < large_speed.TOL
        and (signed or row["negative_days"] == 0)
    )
    verify(ok, "independent forecast audit")
    return dict(row, status="ok"), out


def site_run(root, site, folder, roster, d3_eval, eval_pins, p, norm, compiled, years):
    t = perf_counter()
    case, z = large_reference.physical(root, site, roster[site])
    case = case._replace(days=compact_run.interval(case.days, 0, 0, years * 365))
    n = large_eval_core._admit(case)
    labels = teacher_fields(case, z)
    physical = z["obs"][:n].copy()
    physical_proc = physical_process(case, z)
    del z
    original, pin = store.sealed(d3_eval / site, eval_pins[site])
    pinned = large_reference.pkg.read_npz(d3_eval / site / "physical.npz", original["physical"])["obs"][:n]
    np.testing.assert_array_equal(physical, pinned)
    arrays = dict(clock=np.asarray(case.days.end_clock), physical_obs=physical, physical_process=physical_proc)
    inputs = jax.block_until_ready(jax.device_put((case, p, norm, labels)))
    del labels
    print(site, "admitted, Teacher and frozen observations validated", round(perf_counter() - t, 2), flush=True)
    report = dict(site=site, years=years, spec=roster[site], source_site=pin, parameters=case.params.tolist(), modes={})
    folder.mkdir()
    for mode in MODES:
        signed = mode == "signed"
        stamp = original["modes"][mode]["checksum"]
        frozen = large_reference.pkg.read_npz(d3_eval / site / f"{mode}.npz", stamp)["obs"][:n]
        checked = report["modes"][mode] = {}
        args = (*inputs, np.int32(0))
        signature = large_eval_core._signature(args)
        if mode not in compiled:
            exe, timing = compact_run.compile_checked(partial(swap.integrate, signed=signed), *args)
            compiled[mode] = exe, signature, timing
        executable, prior, timing = compiled[mode]
        verify(signature == prior, "changed input shape or dtype")
        for arm, name in enumerate(swap.ARMS):
            row, out = execute(case, executable, (*inputs, np.int32(arm)), signed)
            if name == "zero":
                verify(out is not None, f"rejected zero control: {row.get('reason')}")
                np.testing.assert_allclose(out.record.obs, frozen, rtol=0, atol=1e-8)
                row["frozen_zero_max_abs"] = float(np.max(np.abs(out.record.obs - frozen)))
            if out is not None:
                obs = out.record.obs
                row["score"] = score(obs, out.process, physical, physical_proc)
                arrays[f"{mode}_{name}_obs"] = obs
                arrays[f"{mode}_{name}_process"] = out.process
            checked[name] = row
            print(site, mode, name, row["status"], row.get("terminal") or row.get("reason"), flush=True)
            verify(row["memory"]["peak_rss_bytes"] is not None and row["memory"]["peak_rss_bytes"] < LIMIT, "6 GiB")
            del out
    report["daily"] = large_reference.pkg.save_npz(folder / "daily.npz", arrays)
    stored = large_reference.pkg.read_npz(folder / "daily.npz", report["daily"])
    jax.tree.map(np.testing.assert_array_equal, arrays, stored)
    report["wall_s"] = perf_counter() - t
    write(folder / "run.json", report)
    return report


def write_table(path, reports):
    keys = (
        "site", "mode", "arm", "status", "failure_clock", "negative_days", "closure",
        "agb_1995", "bgb_1995", "agb_growth", "bgb_growth", "agb_endpoint", "bgb_endpoint",
        "agb_mae_full", "bgb_mae_full", "agb_mae_late", "bgb_mae_late", "agb_rmse_late", "bgb_rmse_late",
        "gpp_late", "npp_late", "maint_late", "growth_resp_late",
    )
    with path.open("x", newline="", encoding="utf8") as fd:
        writer = csv.writer(fd, delimiter="\t", lineterminator="\n")
        writer.writerow(keys)
        for site, report in reports.items():
            for mode, results in report["modes"].items():
                for arm, row in results.items():
                    data = row.get("score", {})
                    periods = data.get("periods", {})
                    full, late = periods.get("full", {}), periods.get("late", {})
                    writer.writerow([
                        site, mode, arm, row["status"], row.get("first_failure_clock"), row["negative_days"],
                        max(row["closure"].values()) if row["closure"] else None,
                        *data.get("stock_1995", (None, None)), *data.get("growth_1996_2010", (None, None)),
                        *late.get("stock_terminal", (None, None)), *full.get("stock_mae", (None, None)),
                        *late.get("stock_mae", (None, None)), *late.get("stock_rmse", (None, None)),
                        *late.get("flux_annual_bias", (None,) * 4),
                    ])


def main(args):
    start, cpu = perf_counter(), process_time()
    proc, env = runtime(args)
    ident = identity(args)
    here = Path(__file__).parent
    top = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()).resolve()
    verify(
        top == here.parents[1] == Path.cwd().resolve()
        and Path(ident["module"]).resolve() == top / "jax_orchidee" / "__init__.py"
        and ident["physics"] == store.native.PHYSICS
        and env["source_sha256"] == store.PACKAGE,
        "wrong physical tree, package or checkout",
    )
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE_SHA, ident["git"]], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
    manifest = growth_plan.manifest()
    fit_plan = manifest["models"]["P3-m96"]
    p, norm, fit = large_fit.weights(args.root, "P3", "m96", pin=fit_plan["training"]["joint"]["report"])
    verify(fit == fit_plan["training"]["joint"]["final"], "frozen M96 checkpoint")
    roster = large_data.Dataset(args.root, "P3", fit["release"]).roster
    eval_folder, original, pin = large_run.read(args.root, "P3", "m96", "eval", large_eval.SOURCES, pin=fit_plan["evaluation"]["report"])
    verify(original["fit"] == fit and all(k in original["trained"] for k in args.sites), "frozen training-side evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    runs = {}
    record = dict(
        **ident, environment=env, threads={k: os.environ.get(k) for k in compact_run.ENV},
        base_git=BASE_SHA, manifest=growth_plan.D3, protocol=sha((here / "GROWTH_SWAP_PROTOCOL.md").read_bytes()),
        code=scripts(("growth_swap", "growth_swap_run")), fit=fit, evaluation=pin, years=args.years,
        reference_clock_origin=0, sites=args.sites, arms=swap.ARMS, obs=compact_run.OBS, process=swap.PROCESS, runs=runs,
    )
    write(args.output / "run.json", record)
    compiled = {}
    for site in args.sites:
        verify(original["roster"][site] == roster[site], "changed site input or Teacher pin")
        runs[site] = site_run(args.root, site, args.output / site, roster, eval_folder, original["sites"], p, norm, compiled, args.years)
        write(args.output / "run.json", record)
    verify(
        record["code"] == scripts(("growth_swap", "growth_swap_run"))
        and record["protocol"] == sha((here / "GROWTH_SWAP_PROTOCOL.md").read_bytes()),
        "process code or protocol changed while running",
    )
    write_table(args.output / "summary.tsv", runs)
    record.update(
        build={mode: item[2] for mode, item in compiled.items()}, memory=large_speed._memory(),
        summary=sha((args.output / "summary.tsv").read_bytes()),
        wall_s=perf_counter() - start, cpu_s=process_time() - cpu, affinity=proc.cpu_affinity(),
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(12,), default=12)
    parser.add_argument("--sites", choices=SITES, nargs="+", default=SITES)
    parser.add_argument("--years", type=int, choices=(1, 50), default=50)
    main(parser.parse_args())
