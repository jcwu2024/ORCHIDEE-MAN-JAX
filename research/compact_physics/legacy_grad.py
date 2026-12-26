"""Check whether first-year derivative failures already occur in the legacy warm scan.

Use both trajectories only before the first measured transition in 249.
This diagnostic does not admit any gradient or continue a failed 1962 run.
"""

import json

import numpy as np

from research.monthly_coarse_graining import multisoil_grad as grad
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, legacy_heat, native_check, native_cycle, phase_window, unified


def first_year(scores, prefix):
    verify(list(prefix[:3]) == [7, 28, 365], "expected D5 checkpoints")
    a = np.asarray(scores)
    verify(a.shape == (4, len(prefix), 6) and np.isfinite(a).all(), "four parameters and six outputs")
    return a[:, :3]


def breakdown(jvp, fd):
    values = grad.compare(jvp, fd, atol=1e-6, rtol=1e-4)
    mask = abs(jvp - fd) > 1e-6 + 1e-4 * np.maximum(abs(jvp), abs(fd))
    verify(int(mask.sum()) == values["misses"], "derivative counts")
    return dict(gap=values, misses=mask.sum(axis=2).tolist())


def run(args, record):
    """Read a two-year unified derivative receipt, and replay the D5 first year independently."""
    case, start, days = phase_window.prepare(args.root, args.case, record)
    events, record["weather"] = case.forcing()
    verify(not events, "forcing")
    _, newer = native_check.linked(args, args.candidate)
    site, station = native_check.linked(args, newer["station"])
    verify(
        newer["identity"] == case.identity == station["identity"]
        and newer["site"] == case.site
        and newer["parameters"] == list(grad.PARAMS)
        and newer["values"] == start["params"].tolist()
        and newer["scores"] == list(grad.SCORES)
        and unified.selected(site, newer["station"][1]).engine == "compact",
        "two-year link",
    )
    if case.site == phase_window.COLD:
        _, _, history = legacy_heat.archived(case, record)
        minimum = history["min_K"]
    else:
        old = case.read("physical")
        minimum = old["years"]["1961"]["min_K"]
        record["archive"] = [case.paths["physical"].name, case.pins["physical"]]
    verify(minimum > 274.15, "no old warm run past its domain")
    record.update(
        station=newer["station"],
        derivative=args.candidate,
        diagnostic=True,
        registered=False,
        min_K=minimum,
        through=1961,
        last_clock=17520,
    )
    # Keep D5's exact smaller-step retry and unmodified score routine.
    legacy = record["legacy"] = json.loads(json.dumps(grad.run_case(start, days, count=365)))
    verify(legacy["parameters"] == newer["parameters"] and legacy["metrics"] == newer["scores"], "D5 metrics")
    old_ad = first_year(legacy["jvp"], legacy["prefix_days"])
    new_ad = first_year(newer["jvp"], newer["prefix_days"])
    record["derivative_comparison"] = breakdown(old_ad, new_ad)
    record["primal_abs"] = float(abs(np.asarray(legacy["base"]) - np.asarray(newer["base"])[:3]).max())
    record["summary"] = {}
    for mode, report, jvp in (("legacy", legacy, old_ad), ("unified", newer, new_ad)):
        record["summary"][mode] = {
            str(q["step"]): breakdown(jvp, first_year(q["difference"], report["prefix_days"])) for q in report["probes"]
        }
    print(case.site, record["summary"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=native_cycle.PILOTS, candidate=True)
