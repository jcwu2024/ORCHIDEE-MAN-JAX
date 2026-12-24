"""D4 strict process substitutions on the predeclared long-training-site panel."""

import argparse
import json
import subprocess
import traceback
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import jax
import numpy as np

from . import (
    compact_run,
    growth_plan,
    growth_swap,
    large_data,
    large_eval,
    large_eval_core,
    large_fit,
    large_reference,
    large_run,
)
from . import growth_swap_run as three
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "GROWTH_SWAP_PANEL_PROTOCOL.md"
PANEL = "085898c302c27803be67b43072d9d134bdbc153c0bc1b3763809f354a5a63536"
THREE = "21e1f4c8cdf9510533d9c2fe5e496e386e7a625a8d7cc4c1f8972a5c3f6c4d75"
OUT = large_run.OUT.parent / "growth_a9103e80" / "swap"
BASE = "3c6c534d834f73541ae137d97d6afca258eab201"
MODELS = ("m48", "m96", "wide", "lstm")
ORDER = ("zero", "all", "moisture_roots", "supply", "temperature", "qsurf", "moisture")
TOL = 1e-8


def panel(root, manifest):
    """Verify all four receipt streams, and keep published order from M96."""
    evals = {}
    for network in MODELS:
        item = manifest["models"]["P3-" + network]
        folder, r, pin = large_run.read(root, "P3", network, "eval", large_eval.SOURCES, pin=item["evaluation"]["report"])
        verify(r["fit"] == item["training"]["joint"]["final"], "changed paired fit")
        evals[network] = folder, r, pin
    _, m96, _ = evals["m96"]
    roster = large_data.Dataset(root, "P3", m96["fit"]["release"]).roster
    verify(len(roster) == 78 and roster == m96["roster"], "training roster")
    long = tuple(s for s in m96["roster"] if roster[s]["last"] == 1995)
    verify(len(long) == 74, "frozen long-station population")
    admitted = {s: {} for s in long}
    for network, (folder, r, _) in evals.items():
        verify(r["roster"] == roster and tuple(r["sites"]) == tuple(roster), "mismatched evaluation roster")
        verify(tuple(r["trained"]) == tuple(roster), "scope includes other station types")
        for site in long:
            row, _ = store.sealed(folder / site, r["sites"][site])
            verify(row["site"] == site and row["spec"] == roster[site], "station identity")
            call = row["modes"]["strict"]["calls"]["full"]
            ok = call["status"] == "ok" and call["last_clock"] == large_reference.DAYS * 48
            verify(ok or call["status"] == "failed", "unexpected forecast status")
            admitted[site][network] = ok
    common = tuple(s for s, a in admitted.items() if all(a.values()))
    verify(
        len(common) == 66 and sha(("\n".join(common) + "\n").encode()) == PANEL and set(three.SITES) <= set(common),
        "changed order or membership of common panel",
    )
    additional = tuple(s for s in common if s not in three.SITES)
    verify(len(additional) == 63, "new station denominator")
    return additional, admitted, roster, evals


def site_run(root, site, folder, spec, evaluation, weights, compiled):
    t = perf_counter()
    case, z = large_reference.physical(root, site, spec)
    n = large_eval_core._admit(case)
    teacher = three.teacher_fields(case, z)
    physical_obs = z["obs"].copy()
    physical_process = three.physical_process(case, z)
    del z
    d3_folder, eval_run, _ = evaluation
    d3_site, pin = store.sealed(d3_folder / site, eval_run["sites"][site])
    saved = large_reference.pkg.read_npz(d3_folder / site / "physical.npz", d3_site["physical"])
    np.testing.assert_array_equal(physical_obs, saved["obs"])
    d3_obs = large_reference.pkg.read_npz(d3_folder / site / "strict.npz", d3_site["modes"]["strict"]["checksum"])["obs"]

    arrays = dict(clock=np.asarray(case.days.end_clock), physical_obs=physical_obs, physical_process=physical_process)
    args = jax.block_until_ready(jax.device_put((case, *weights, teacher, np.int32(0))))
    del teacher
    signature = large_eval_core._signature(args)
    if not compiled:
        executable, build = compact_run.compile_checked(partial(growth_swap.integrate, signed=False), *args)
        compiled.update(executable=executable, signature=signature, build=build)
    verify(compiled["signature"] == signature, "compiled input shape")

    report = dict(site=site, days=n, spec=spec, parameters=case.params.tolist(), source_site=pin, arms={})
    folder.mkdir()
    for arm in ORDER:
        key = np.int32(growth_swap.ARMS.index(arm))
        row, out = three.execute(case, compiled["executable"], (*args[:-1], key), False)
        report["arms"][arm] = row
        if out is not None:
            obs = out.record.obs
            arrays.update({f"{arm}_obs": obs, f"{arm}_process": out.process})
            row["score"] = three.score(obs, out.process, physical_obs, physical_process)
            if arm in ("zero", "all"):
                expected = d3_obs if arm == "zero" else physical_obs
                row["control_max_abs"] = float(np.max(np.abs(obs - expected)))
        if arm in ("zero", "all") and (out is None or row["control_max_abs"] > TOL):
            row["control_failure"] = True
            write(folder / "failure.json", report)
            raise ValueError(f"{site}: {arm} control failed: {row.get('reason') or row['control_max_abs']}")
        if out is None:
            print("FORECAST FAILURE", site, arm, row.get("first_failure_clock"), row["reason"], flush=True)
        verify(row["memory"]["peak_rss_bytes"] is not None and row["memory"]["peak_rss_bytes"] < three.LIMIT, "6 GiB")
    report["daily"] = store.saved(folder / "daily.npz", arrays)
    report["wall_s"] = perf_counter() - t
    write(folder / "run.json", report)
    return report


def measures(row):
    s = row["score"]
    p = s["periods"]
    b95 = np.asarray(s["stock_1995"])
    b10 = np.asarray(p["late"]["stock_terminal"])
    growth = np.asarray(s["growth_1996_2010"])
    return {
        "mae_full": p["full"]["stock_mae"], "mae_early": p["early"]["stock_mae"], "mae_late": p["late"]["stock_mae"],
        "abs_stock_1995": np.abs(b95), "abs_stock_2010": np.abs(b10), "abs_growth_late": np.abs(growth),
        "signed_stock_1995": b95, "signed_stock_2010": b10, "signed_growth_late": growth,
    }


def paired_metric(codes, before, after, *, signed, total):
    base, arm = np.asarray(before), np.asarray(after)
    if not len(codes):
        return dict(pairs=0, total=total)
    result = {"before": base.mean(axis=0).tolist(), "after": arm.mean(axis=0).tolist(), "pairs": len(codes), "total": total}
    if signed:
        result["delta"] = (arm - base).mean(axis=0).tolist()
        return result
    gain = base - arm
    result.update(
        improvement=gain.mean(axis=0).tolist(), improved=(gain > TOL).sum(axis=0).tolist(),
        worsened=(gain < -TOL).sum(axis=0).tolist(), tied=(np.abs(gain) <= TOL).sum(axis=0).tolist(),
        both_improved=int(np.all(gain > TOL, axis=1).sum()),
    )
    if len(codes) > 1:
        loo = (gain.sum(axis=0) - gain) / (len(codes) - 1)
        result.update(
            loo_min=loo.min(axis=0).tolist(), loo_min_excluded=[codes[i] for i in loo.argmin(axis=0)],
            loo_max=loo.max(axis=0).tolist(), loo_max_excluded=[codes[i] for i in loo.argmax(axis=0)],
        )
    return result


def score(sites, total):
    comparisons = [("zero", arm) for arm in ORDER if arm != "zero"] + [("moisture", "moisture_roots")]
    measures_by_site = {
        site: {k: measures(v) for k, v in report.items() if v["status"] == "ok"} for site, report in sites.items()
    }
    result = {}
    for left, right in comparisons:
        paired = {k: v for k, v in measures_by_site.items() if left in v and right in v}
        scores = {}
        for key in measures(next(iter(sites.values()))["zero"]):
            before = [v[left][key] for v in paired.values()]
            after = [v[right][key] for v in paired.values()]
            scores[key] = paired_metric(tuple(paired), before, after, signed=key.startswith("signed"), total=total)
        result[f"{left}_to_{right}"] = scores
    return result


def run(args):
    t, cpu = perf_counter(), process_time()
    manifest = growth_plan.manifest()
    sites, eligibility, roster, evaluations = panel(args.root, manifest)
    print("Frozen panel", len(sites), "additional long stations. First:", sites[0], flush=True)
    if args.check_roster:
        return
    proc, env = runtime(args)
    ident = identity(args)
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()).resolve()
    verify(
        root == HERE.parents[1] == Path.cwd().resolve() and Path(ident["module"]).resolve() == root / "jax_orchidee" / "__init__.py"
        and ident["physics"] == store.native.PHYSICS and env["source_sha256"] == store.PACKAGE,
        "unexpected checkout or physics",
    )
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, ident["git"]], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
    p, norm, fit = large_fit.weights(args.root, "P3", "m96", pin=evaluations["m96"][1]["fit"]["report"])
    verify(fit == evaluations["m96"][1]["fit"], "frozen D3 M96")
    prior_folder = args.root / OUT / "three-sites-01"
    marker = json.loads((prior_folder / "complete.json").read_bytes())
    raw = (prior_folder / "run.json").read_bytes()
    verify(marker == {"run": THREE} and sha(raw) == THREE, "three-site completion pin")
    prior = json.loads(raw)
    verify(prior["fit"] == fit and tuple(prior["runs"]) == three.SITES and prior["years"] == 50, "three-site receipt")
    selected = {site: item["modes"]["strict"] for site, item in prior["runs"].items()}
    compiled, completed, results = {}, {}, {}
    source_names = ("growth_swap", "growth_swap_run", "growth_swap_panel")
    report = dict(
        **ident, environment=env, frozen_manifest=growth_plan.D3, protocol=sha(PROTOCOL.read_bytes()),
        source=scripts(source_names), base_git=BASE, selected_three=THREE, common_panel=PANEL, mode="strict",
        evaluations={k: v[2] for k, v in evaluations.items()}, eligibility=eligibility,
        fit=fit, site_order=sites, completed=completed, arms=ORDER, obs=compact_run.OBS, process=growth_swap.PROCESS,
    )
    folder = args.root / OUT / args.attempt
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "run.json", report)
    try:
        for site in sites:
            case_folder = folder / site
            report["active"] = site
            r = site_run(args.root, site, case_folder, roster[site], evaluations["m96"], (p, norm), compiled)
            completed[site] = sha((case_folder / "run.json").read_bytes())
            results[site] = r["arms"]
            write(folder / "run.json", report)
            print(len(completed), len(sites), site, {k: v["status"] for k, v in r["arms"].items()}, round(r["wall_s"], 1), flush=True)
        verify(report["source"] == scripts(source_names) and report["protocol"] == sha(PROTOCOL.read_bytes()), "process code changed")
        del report["active"]
        report.update(
            wall_s=perf_counter() - t, cpu_s=process_time() - cpu, affinity=proc.cpu_affinity(),
            memory=three.large_speed._memory(), build=compiled["build"],
        )
        write(folder / "summary.json", dict(additional=score(results, 63), selected=score(selected, 3)))
        report["summary"] = sha((folder / "summary.json").read_bytes())
        write(folder / "run.json", report)
        write(folder / "complete.json", dict(run=sha((folder / "run.json").read_bytes())))
    except Exception as exc:
        report.update(error=str(exc), trace=traceback.format_exc())
        write(folder / "failure.json", report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(12,), default=12)
    parser.add_argument("--attempt", choices=("panel-01", "panel-02"), default="panel-01")
    parser.add_argument("--check-roster", action="store_true")
    run(parser.parse_args())
