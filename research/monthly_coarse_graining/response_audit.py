"""Aggregate archived 359/1963 ordinary and tangent trajectories without running the model."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .audit_v6 import CPU, EDGES, SITES, digest, paper_values, require, write_csv

NAMES = ("GPP", "NPP", "AGB", "BGB", "MAINT_RESP", "GROWTH_RESP", "LEAF_M", "ROOT_M")
PARAMS = ("vcmax25", "maint_resp_slope_c", "alloc_min", "residence_time")
PAIRS = {"vcmax25": ("v+3", "v-3", 0.0001), "alloc_min": ("a+2", "a-2", 0.0005)}
DAYS = np.diff(EDGES)


def monthly(x):
    require(len(x) == 365 and np.isfinite(x).all(), "incomplete trajectory")
    return np.stack([x[lo:hi].mean(axis=0) for lo, hi in zip(EDGES[:-1], EDGES[1:])])


def cosine(a, b):
    """Compare response shapes, retaining their signs and weighting months by days."""
    weight = np.sqrt(DAYS)[:, None]
    a, b = [(weight * np.asarray(v).reshape(12, -1)).ravel() for v in (a, b)]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    require(norm > 0, "zero response")
    return float(a @ b / norm)


def read_ordinary(load, design):
    trajectories = {}
    inputs = None
    plan = {"base": (None, 0)}
    for param, (plus, minus, size) in PAIRS.items():
        plan[plus], plan[minus] = (param, size), (param, -size)
    for arm, (change, step) in plan.items():
        folder = "ordinary/runs/" + arm
        log = load(folder + "/annual.json")
        record = log["run"]
        require(
            log["arm"] == arm
            and log["site"] == SITES[2]
            and log["year"] == 1963
            and (log["start_clock"], log["end_clock"]) == (35040, 52560)
            and log["production_source_commit"] == CPU
            and log["runtime"]["source_sha256"] == design["python_source_sha256"]
            and log["runtime"]["backend"] == "cpu"
            and log["runtime"]["x64"]
            and record["ready_for_requested_days"]
            and record["closed_modelout_days"] == 365
            and record["pft_selection"]["fortran_pft_id"] == 14,
            arm,
        )
        if inputs is None:
            inputs = log["input_sha256"]
            for key in ("predecessor_sha256", "forcing_sha256"):
                require(design[key] in inputs.values(), key)
        require(log["input_sha256"] == inputs, arm + " inputs")
        for p in PARAMS:
            value = design["parameters"][p]["value"] * (1 + step if p == change else 1)
            np.testing.assert_allclose(
                log["effective_driver_operands"][p.upper() + "__00014"], value, rtol=1e-14, atol=0
            )
        data = {key: np.array(v) for key, v in load(folder + "/daily.json").items()}
        data.update(paper_values(data))
        y = np.column_stack([data[k] for k in NAMES])
        require(y.shape == (365, len(NAMES)) and np.isfinite(y).all(), arm + " daily")
        means = [record["annual_history_modelout"][k + "_model"] for k in NAMES[:4]]
        np.testing.assert_allclose(y.mean(0)[:4], means, rtol=0, atol=2e-12)
        trajectories[arm] = y
    return trajectories


def run(handoff, output):
    sources = []

    def load(name):
        raw = (handoff / "annual" / name).read_bytes()
        sources.append(dict(file=name, sha256=digest(raw)))
        return json.loads(raw)

    design = load("ad/design.json")
    require(
        design["production_commit"] == CPU
        and design["year"] == 1963
        and design["site"] == SITES[2]
        and design["source_steps"] == [35041, 52560]
        and design["pft"] == 14
        and design["calendar"] == "noleap",
        "design",
    )
    ordinary = read_ordinary(load, design)
    reference = ordinary["base"]
    annual = load("ad/run/annual-jvp.json")["directions"]
    results, angles, tangent = [], [], {}
    for p in PARAMS:
        ad = load("ad/run/" + p + "-progress.json")
        slopes = np.array(ad["daily_jvp"])
        np.testing.assert_allclose(ad["daily_primal"], reference, rtol=0, atol=2e-9)
        require(slopes.shape == reference.shape, p)
        avg = np.array([annual[p]["annual_mean_direction"][k] for k in NAMES])
        tangent[p] = monthly(slopes)
        np.testing.assert_allclose(np.average(tangent[p], axis=0, weights=DAYS), avg, rtol=0, atol=2e-12)
        series = {"base": reference, "jvp": slopes}
        if p in PAIRS:
            plus, minus, fraction = PAIRS[p]
            h = design["parameters"][p]["value"] * fraction
            delta = ordinary[plus] - reference
            left = reference - ordinary[minus]
            series.update(
                plus_change=delta,
                minus_change=-left,
                forward=delta / h,
                backward=left / h,
                central=(delta + left) / (2 * h),
            )
        stat = {key: np.vstack([monthly(y), y.mean(0)]) for key, y in series.items()}
        for i, name in enumerate(NAMES):
            for j in range(13):
                row = dict(
                    parameter=p, variable=name, period=str(j + 1) if j < 12 else "year", days=DAYS[j] if j < 12 else 365
                )
                row.update({k: v[j, i] for k, v in stat.items()})
                if p in PAIRS:
                    row.update(central_minus_jvp=row["central"] - row["jvp"])
                results.append(row)

    for group in (("AGB",), ("AGB", "BGB"), ("AGB", "GPP"), ("AGB", "BGB", "GPP"), ("AGB", "BGB", "GPP", "NPP")):
        cols = [NAMES.index(k) for k in group]
        scale = reference.mean(0)[cols]
        for a, b in combinations(PARAMS, 2):
            angles.append(
                dict(
                    variables="+".join(group),
                    param1=a,
                    param2=b,
                    cosine=cosine(tangent[a][:, cols] / scale, tangent[b][:, cols] / scale),
                )
            )
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "responses.csv", results)
    write_csv(output / "directions.csv", angles)
    write_csv(output / "inputs.csv", sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.handoff, args.output)
