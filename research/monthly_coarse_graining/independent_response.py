"""Finite intervention response evidence for the frozen development and training prefix."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_run as forward
from . import panel_directions as extra
from . import shared_data as shared
from .compact_run import PARAMS, interval
from .compact_sites import file_sha
from .daily_inverse import CHANNELS, normalize, observe
from .daily_labels import ARMS as ORDINARY
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

WINDOWS = {"first_three": slice(0, 1095), "last_three": slice(1095, 2190)}
PAIRS = {
    "vc_fixed": ("vc90", "vc110", 0.10),
    "resp": ("resp_minus", "resp_plus", 0.15),
    "alloc": ("alloc_minus", "alloc_plus", 0.10),
    "residence": ("residence_minus", "residence_plus", 0.10),
    "vc_linked": ("linked_minus", "linked_plus", 0.10),
    "slow_joint": ("slow_minus", "slow_plus", float(np.linalg.norm([0.15, 0.10, 0.10]))),
}
FIXED = ("vc_fixed", "resp", "alloc", "residence")
LINKED = ("vc_linked", "resp", "alloc", "residence")
TWO = ("vc_fixed", "slow_joint")
ARM_NAMES = tuple(fit.FIT_ARMS) + tuple(k for k in extra.ARMS if k != "base")


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def cosine(a, b):
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / norms, -1, 1)) if norms else None


def relative(error, ref):
    n = np.linalg.norm(ref)
    return float(np.linalg.norm(error) / n) if n else None


def secants(base, minus, plus, sigma, h):
    """Signed one-sided finite slopes and their central secant, in multiplier coordinates."""
    lo = (base - minus) / (sigma * h)
    hi = (plus - base) / (sigma * h)
    center = 0.5 * (lo + hi)
    a, b = np.linalg.norm(lo), np.linalg.norm(hi)
    stats = dict(
        lower_norm=float(a),
        upper_norm=float(b),
        center_norm=float(np.linalg.norm(center)),
        opposite_side_cosine=cosine(lo, hi),
        asymmetry=float(np.linalg.norm(hi - lo) / (a + b)) if a + b else None,
    )
    return np.stack((lo, hi, center), axis=-1), stats


def matrix_stats(columns, names):
    matrix = np.stack([columns[k][:, 2] for k in names], axis=1)
    _, s, v = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.linalg.matrix_rank(matrix))
    norms = np.linalg.norm(matrix, axis=0)
    normed = np.linalg.svd(matrix / norms, compute_uv=False) if np.all(norms > 0) else np.array([])
    weakest = v[-1]
    if weakest[np.argmax(abs(weakest))] < 0:
        weakest = -weakest
    stat = dict(
        axes=list(names),
        singular=s.tolist(),
        rank=rank,
        condition=float(s[0] / s[-1]) if rank == len(names) else None,
        normalized_column_condition=float(normed[0] / normed[-1]) if len(normed) and rank == len(names) else None,
        weakest_direction=weakest.tolist(),
        cosines=[[cosine(matrix[:, i], matrix[:, j]) for j in range(len(names))] for i in range(len(names))],
    )
    return matrix, stat


def contrast(a, b):
    """Difference and angular agreement of two finite response columns."""
    n = np.linalg.norm(a)
    return dict(
        cosine=cosine(a, b), norm_ratio=float(np.linalg.norm(b) / n) if n else None, relative_l2=relative(b - a, a)
    )


def project(daily, complete=True):
    verify(set(daily) <= set(ARM_NAMES) and (not complete or set(daily) == set(ARM_NAMES)), "independent arm roster")
    return {
        window: {name: np.asarray(observe(y[part])) for name, y in daily.items()} for window, part in WINDOWS.items()
    }


def analyze(observations, sigma):
    """Compute finite response geometry with the same physical-base weights for all arms."""
    verify(sigma.shape == (78,) and np.all(np.isfinite(sigma)) and np.all(sigma > 0), "inverse weights")
    base = observations["base"]
    columns = {}
    stats = {}
    for key, (minus, plus, h) in PAIRS.items():
        if minus not in observations or plus not in observations:
            continue
        columns[key], stats[key] = secants(base, observations[minus], observations[plus], sigma, h)
    matrices = {}
    geometry = {}
    for name, axes in (("fixed", FIXED), ("linked", LINKED), ("two", TWO)):
        if set(axes) <= columns.keys():
            matrices[name], geometry[name] = matrix_stats(columns, axes)
    joint_direction = np.asarray([0.15, 0.1, 0.1]) / PAIRS["slow_joint"][2]
    linked = (
        contrast(columns["vc_fixed"][:, 2], columns["vc_linked"][:, 2])
        if {"vc_fixed", "vc_linked"} <= columns.keys()
        else None
    )
    joint = None
    if "fixed" in matrices and "slow_joint" in columns:
        independent_joint = matrices["fixed"][:, 1:] @ joint_direction
        joint = contrast(columns["slow_joint"][:, 2], independent_joint)
    return (
        dict(
            pairs=stats,
            geometry=geometry,
            linked_change=linked,
            joint_reconstruction=joint,
        ),
        columns,
        matrices,
    )


def compare(physical, predicted, sigma, physical_columns, forecast_columns):
    """Evaluate the paired finite responses and weighted trajectory errors independently of model bias."""
    arms = {}
    for name in predicted:
        ref, pred = physical[name], predicted[name]
        err = (pred - ref) / sigma
        arms[name] = dict(rms_in_sigma=rms(err))
        if "base" in predicted:
            d = (ref - physical["base"]) / sigma
            q = (pred - predicted["base"]) / sigma
            arms[name].update(response_rms_in_sigma=rms(q - d), **contrast(d, q))
    direction = {}
    for name in forecast_columns:
        direction[name] = {
            k: contrast(physical_columns[name][:, i], forecast_columns[name][:, i])
            for i, k in enumerate(("lower", "upper", "center"))
        }
    return dict(arms=arms, directions=direction)


def frozen_inputs(compact, directions):
    train = shared.roster(compact / "panel", "train", 8)
    raw = (directions / "design.json").read_bytes()
    plan = json.loads(raw)
    sites = list(extra.DEVELOPMENT) + [row["site"] for row in train["rows"]]
    verify(
        plan["sites"] == sites and plan["panel_selection"] == shared.SELECTION and plan["days"] == 2190,
        "direction roster",
    )
    verify(
        plan["arms"] == {k: list(v) for k, v in extra.ARMS.items()}
        and plan["source"] == scripts(package.SOURCES + ("compact_run",))
        and plan["script"] == scripts(("daily_labels",))
        and plan["caller"] == scripts(("panel_directions",)),
        "direction design identity",
    )
    inv = json.loads((directions / "inventory.json").read_bytes())
    verify(inv["design"] == sha(raw) and [row["site"] for row in inv["sites"]] == sites, "direction inventory")
    return train, inv, dict(design=sha(raw), inventory=file_sha(directions / "inventory.json"))


def native_case(compact, ident, physics, site, row):
    if row is not None:
        return shared.load_case(compact / "panel", ident, physics, row)
    data, origin, met = package.load(compact / "cases" / site, ident, physics)
    static, state, params, days, _, _ = data
    verify(origin["bundle"]["site_code"] == site and len(met["years"]) >= 6, "development case")
    return shared.Case(static, state, params, interval(days, int(state.clock), 0, 2190), origin)


def read_labels(compact, directions, entry, case, row):
    """Verify raw identities with the public reader, retaining only daily carbon observations."""
    site = entry["site"]
    ordinary = compact / "daily/long" / site if row is None else compact / "panel/labels" / site
    actual = {}
    proof = {}
    configs = {}
    for name in fit.FIT_ARMS:
        if row is None:
            z, r = fit.labels(ordinary, case.origin, name, case.days)
            params = case.params * np.asarray(ORDINARY[name])
            np.testing.assert_array_equal(params, r["parameters"])
        else:
            params, z = shared.reference(compact / "panel", row, case, name)
            r = dict(report=row["report"], daily=row["arms"][name], parameters=params.tolist())
        actual[name] = np.asarray(z["obs"])
        proof[name] = r
        configs[name] = dict(parameters=np.asarray(params).tolist(), arjv=float(case.site.arjv))
    folder = directions / site
    receipt = json.loads((folder / "receipt.json").read_bytes())
    verify(receipt == entry and file_sha(folder / "run.json") == entry["run_sha256"], "directory receipt")
    report = json.loads((folder / "run.json").read_bytes())
    verify(
        report["directions"]["base"]["report"] == proof["base"]["report"]
        and report["directions"]["base"]["daily"] == proof["base"]["daily"],
        "ordinary zero-control provenance",
    )
    verify(report["arms"]["base"]["readout_control"]["exact"] and not report["failures"], "zero control")
    for name in extra.ARMS:
        changed, params, config = extra.intervene(case.site, case.params, name)
        z, r = fit.labels(folder, case.origin, name, case.days)
        verify(r["report"] == entry["run_sha256"] and r["daily"] == entry["arms"][name], "direction target receipt")
        np.testing.assert_array_equal(params, r["parameters"])
        np.testing.assert_array_equal(changed.arjv, report["arms"][name]["arjv"])
        if name == "base":
            np.testing.assert_array_equal(z["obs"], actual["base"])
        else:
            actual[name] = np.asarray(z["obs"])
            proof[name] = r
            configs[name] = config
    verify(
        set(actual) == set(ARM_NAMES) and all(x.shape == (2190, 6) and np.isfinite(x).all() for x in actual.values()),
        "six-year labels",
    )
    return actual, configs, proof


def model_fit(folder, step, roster):
    """Verify the training checkpoint and constrain the forward demo to this prefix."""
    from .shared_assess import provenance

    r = json.loads((folder / "run.json").read_bytes())
    verify(
        r["kind"] in ("conditional", "joint", "paired")
        and r["roster"]["group"] == "train"
        and r["roster"]["selection"] == shared.SELECTION,
        "compatible training checkpoint",
    )
    train = {row["site"]: row for row in r["roster"]["rows"]}
    verify(all(train.get(row["site"]) == row for row in roster["rows"]), "training prefix identity")
    expected = provenance(folder, step, r["roster"])
    needed = scripts(package.SOURCES + ("compact_run", "daily_boundary", "daily_fit", "daily_reduced", "daily_canopy"))
    verify(all(r["source"].get(k) == v for k, v in needed.items()), "predictor source identity")
    p, norm, loaded = fit.load_fit(folder, step)
    verify(loaded == expected, "fit checkpoint")
    return (
        p,
        norm,
        dict(
            **loaded,
            directory=str(folder),
            kind=r["kind"],
            training_arms=r.get("arms"),
            direction_training=r.get("experiment", {}).get("extra", {}),
        ),
    )


def forecasts(case, configs, p, norm, cache):
    """Use the ordinary independent forward path for all arms; return complete successes only."""
    import jax

    from . import daily_reduced as model

    output = {}
    reports = {}
    initial = model.begin(p, case.state)
    for name in ARM_NAMES:
        c = configs[name]
        site = case.site._replace(arjv=np.asarray(c["arjv"], dtype=np.asarray(case.site.arjv).dtype))
        inputs = jax.block_until_ready(jax.device_put((site, initial, np.asarray(c["parameters"]), case.days, p, norm)))
        try:
            (end, daily), timing = forward.simulated(inputs, 1095, 1, cache)
            fields = package.flatten(daily)
            checks = forward.audit(fields, jax.device_get(initial), end)
            output[name] = fields["obs"]
            reports[name] = dict(status="admitted", **timing, **checks)
        except Exception as exc:
            reports[name] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return output, reports


def windows(actual, forecast=None):
    raw = project(actual)
    neural = project(forecast, complete=False) if forecast is not None else None
    result = {}
    arrays = {}
    for key, obs in raw.items():
        sigma = normalize(obs["base"])
        report, cols, matrices = analyze(obs, sigma)
        result[key] = dict(physical=report)
        arrays[key + ".sigma"] = sigma
        for name, v in obs.items():
            arrays[key + ".physical." + name] = v
        for axis, v in cols.items():
            arrays[key + ".physical.secants." + axis] = v
        for name, v in matrices.items():
            arrays[key + ".physical.matrix." + name] = v
        if neural is not None:
            ncols, nmatrices = {}, {}
            if "base" in neural[key]:
                result[key]["forecast"], ncols, nmatrices = analyze(neural[key], sigma)
            result[key]["comparison"] = compare(obs, neural[key], sigma, cols, ncols)
            for name, v in neural[key].items():
                arrays[key + ".forecast." + name] = v
            for axis, v in ncols.items():
                arrays[key + ".forecast.secants." + axis] = v
            for name, v in nmatrices.items():
                arrays[key + ".forecast.matrix." + name] = v
    return result, arrays


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [6] and os.getenv("PJRT_NPROC") == "1", "CPU6 single process")
    verify(
        all(os.getenv(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    train, inv, inputs = frozen_inputs(args.compact, args.directions)
    rows = {row["site"]: row for row in train["rows"]}
    sources = (
        package.SOURCES
        + forward.SOURCES
        + (
            "compact_run",
            "daily_labels",
            "daily_inverse",
            "daily_joint",
            "panel_directions",
            "panel_labels",
            "shared_data",
            "independent_response",
        )
    )
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(sources),
        inputs=inputs,
        parameters=PARAMS,
        channels=CHANNELS,
        weights="daily_inverse.normalize on this site's physical base, separately per 3-year window",
        roster=train,
        sites={},
    )
    if args.fit:
        p, norm, model = model_fit(args.fit, args.step, train)
        record["fit"] = model
    cache = {}
    args.output.mkdir(parents=True, exist_ok=True)
    verify(not (args.output / "run.json").exists(), "fresh response evidence")
    for entry in inv["sites"]:
        site = entry["site"]
        row = rows.get(site)
        if entry["status"] != "admitted":
            verify(
                row is not None
                and row["status"] != "admitted"
                and row["receipt"] == entry["upstream"]["label_receipt"],
                "source failure identity",
            )
            record["sites"][site] = dict(status=entry["status"], reason=entry["reason"], prior=row)
            continue
        case = native_case(args.compact, ident, record["physics"], site, row)
        # Forward computations consume only the original case and parameter values.
        # The physical reference arrays are opened after the forecasts below.
        predicted = None
        fit_entry = None
        if args.fit and row is not None:
            configs = {
                name: dict(parameters=(case.params * np.asarray(ORDINARY[name])).tolist(), arjv=float(case.site.arjv))
                for name in fit.FIT_ARMS
            }
            for name in ARM_NAMES:
                if name not in configs:
                    _, _, config = extra.intervene(case.site, case.params, name)
                    configs[name] = config
            predicted, fit_entry = forecasts(case, configs, p, norm, cache)
        physical, configs, proof = read_labels(args.compact, args.directions, entry, case, row)
        result, arrays = windows(physical, predicted)
        if predicted is not None:
            arrays.update({"forecast.daily." + name: v for name, v in predicted.items()})
        saved = package.save_npz(args.output / (site + ".npz"), arrays)
        r = dict(
            status="admitted",
            role=entry["role"],
            case=case.origin["case"],
            initial=case.origin["initial"],
            forcing=case.origin["forcing"],
            reference=proof,
            configuration=configs,
            windows=result,
            archive=saved,
        )
        if fit_entry is not None:
            r["fit_attempts"] = fit_entry
        record["sites"][site] = r
        record.update(
            peak_mib=proc.memory_info().peak_wset / 2**20, wall_s=perf_counter() - t, cpu_s=process_time() - c
        )
        verify(record["peak_mib"] < 1.8 * 1024, "1.8 GiB")
        write(args.output / "run.json", record)
        print(
            site,
            "physical",
            [v["physical"]["geometry"]["fixed"]["condition"] for v in result.values()],
            "fit",
            None if fit_entry is None else sum(v["status"] == "admitted" for v in fit_entry.values()),
            flush=True,
        )
    verify(record["source"] == scripts(sources), "analysis source changed")
    write(args.output / "run.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "compact", "directions", "output", "cache"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--fit", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--cpu", type=int, default=6)
    run(p.parse_args())
