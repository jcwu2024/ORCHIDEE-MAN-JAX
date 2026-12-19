"""Independent long-horizon forward evaluation of fully coupled decoder training."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import compact_score
from .compact_audit import read_json
from .compact_audit import sha as file_sha
from .compact_fit import TERMS
from .compact_run import ENV, PARAMS, audit, compile_checked, execute, interval
from .coupled_horizon import restore_weights
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

ATOL = 1e-8
DAYS_PER_YEAR = 365
MAX_PEAK_MIB = 2048


def source_map():
    return scripts(package.SOURCES + ("compact_fit", "compact_run"))


def training_receipt(folder, expected_source, ident, physics):
    r = read_json(folder / "run.json")
    verify(r["source"] == expected_source, "training source hashes differ from evaluation")
    verify(r["physics"] == physics and r["runtime"]["source_sha256"] == ident["source_sha256"], "training physics")
    verify(r["precision"] == "float64" and r["runtime"]["x64"] and r["mode"] == "feedback", "training mode or x64")
    verify(r["years"] > 0 and r["updates"] > 0 and tuple(r["terms"]) == TERMS, "training contract")
    verify(len(r["inputs"]) == len(set(s["site"] for s in r["inputs"])) > 0, "duplicate training sites")
    verify(len(r["history"]) == r["updates"] + 1, "incomplete training history")
    for i, row in enumerate(r["history"]):
        verify(row["index"] == i and row["step_applied"] == (i < r["updates"]), "training iteration sequence")
        verify(row["file"] == f"weights-{i:04d}.npz", "checkpoint path")
        verify(row["weights"] == file_sha(folder / row["file"]), "training checkpoint hash")
        x = np.asarray([site["loss"] for site in row["sites"]])
        verify(len(x) == len(r["inputs"]) and np.isfinite(x).all() and np.isfinite(row["loss"]), "training loss")
        np.testing.assert_allclose(row["loss"], x.mean(), atol=1e-14, rtol=0)
        for site in row["sites"]:
            p = np.asarray(site["parts"])
            verify(p.shape == (len(TERMS),) and np.isfinite(p).all(), "training loss terms")
            np.testing.assert_allclose(site["loss"], p.mean(), atol=1e-14, rtol=0)
    verify(r["history"][0]["weights"] == r["initial"], "training initial weights")
    verify(r["best"] == int(np.argmin([row["loss"] for row in r["history"]])), "best training checkpoint")
    return r


def validate_arrays(a, b, label):
    verify(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(), label)


def compare_weights(original, candidate, original_norm, candidate_norm, *, require_equal=False):
    import jax

    verify(jax.tree.structure(original) == jax.tree.structure(candidate), "parameter tree")
    verify(jax.tree.structure(original_norm) == jax.tree.structure(candidate_norm), "normalization tree")
    norm_leaves = jax.tree.leaves(original_norm)
    for x, y in zip(norm_leaves, jax.tree.leaves(candidate_norm), strict=True):
        validate_arrays(x, y, "normalization shape/dtype")
        np.testing.assert_array_equal(x, y, err_msg="normalization changed")
    sum_sq, max_abs, count, changed = 0.0, 0.0, 0, 0
    for x, y in zip(jax.tree.leaves(original), jax.tree.leaves(candidate), strict=True):
        validate_arrays(x, y, "parameter shape/dtype")
        d = np.asarray(y) - np.asarray(x)
        sum_sq += float(np.vdot(d, d))
        max_abs = max(max_abs, float(np.abs(d).max(initial=0)))
        count += d.size
        changed += int(np.sum(d != 0))
    verify(not require_equal or changed == 0, "initial decoder parameter mismatch")
    return dict(
        parameter_count=count,
        changed_parameters=changed,
        l2_delta=float(np.sqrt(sum_sq)),
        max_abs_delta=max_abs,
        normalization_leaves=len(norm_leaves),
        normalization_exact=True,
    )


def training_scales(ref):
    radii = ref["obs"][:, [0, 1, 4, 5]]
    return dict(
        flux=np.maximum(np.sqrt(np.mean(radii**2, axis=0)), [0.25, 0.2, 0.1, 0.05]),
        stock=np.maximum(ref["obs"][:, 2:4].mean(axis=0) * 0.10, 0.25),
    )


def loss_terms(pred, ref, scales):
    """Independent NumPy reproduction of compact_fit's scaled Huber penalties."""
    n = len(ref["obs"])
    verify(
        n > 0 and n % DAYS_PER_YEAR == 0 and pred["obs"].shape == ref["obs"].shape == (n, 6), "complete years required"
    )

    def robust(x):
        x = np.abs(x)
        return float(np.where(x <= 1, 0.5 * x**2, x - 0.5).mean())

    d = pred["obs"][:, [0, 1, 4, 5]] - ref["obs"][:, [0, 1, 4, 5]]
    annual = d.reshape(-1, DAYS_PER_YEAR, 4).mean(axis=1)
    return np.array(
        [
            robust(d / scales["flux"]),
            robust(annual / (0.25 * scales["flux"])),
            robust((pred["obs"][:, 2:4] - ref["obs"][:, 2:4]) / scales["stock"]),
            robust((pred["moisture"] - ref["moisture"]) / 0.05),
            robust((pred["carbon.growth_water"] - ref["carbon.growth_water"]) / 0.25),
            robust((pred["roots"] - ref["roots"]) / 0.25),
        ]
    )


def scalar_summary(x, y, aggregate):
    d = y - x
    first = float(x.sum() if aggregate == "sum" else x.mean())
    second = float(y.sum() if aggregate == "sum" else y.mean())
    return dict(
        physical=first,
        predicted=second,
        statistic=aggregate,
        difference=second - first,
        percent=None if first == 0 else 100 * (second - first) / first,
        daily_rmse=float(np.sqrt(np.mean(d**2))),
        daily_bias=float(d.mean()),
        max_daily=float(np.abs(d).max()),
        physical_endpoint=float(x[-1]),
        predicted_endpoint=float(y[-1]),
    )


def period_metrics(ref, pred, dz, scales):
    result = compact_score.metrics(ref["obs"], pred["obs"])
    w = (dz + np.r_[dz[1:], 0]) / 2
    sm, candidate = ref["moisture"], pred["moisture"]
    d = candidate - sm
    result["water"] = dict(
        soil_moisture=dict(
            daily_node_rmse=float(np.sqrt(np.mean(d**2))),
            node_rmse=np.sqrt(np.mean(d**2, axis=0)).tolist(),
            node_bias=d.mean(axis=0).tolist(),
            storage_mm=scalar_summary(sm @ w, candidate @ w, "mean"),
        ),
        growth_water=scalar_summary(ref["carbon.growth_water"], pred["carbon.growth_water"], "mean"),
        growth_limitation=scalar_summary(ref["carbon.limit_w"], pred["carbon.limit_w"], "mean"),
        water_available_half_hours=scalar_summary(ref["ledger.water_available"], pred["ledger.water_available"], "sum"),
        runoff_mm=scalar_summary(ref["ledger.runoff"], pred["ledger.runoff"], "sum"),
        drainage_mm=scalar_summary(ref["ledger.drainage"], pred["ledger.drainage"], "sum"),
        active_roots=scalar_summary(ref["ledger.active_roots"], pred["ledger.active_roots"], "mean"),
        root_fraction_rmse=float(np.sqrt(np.mean((pred["roots"] - ref["roots"]) ** 2))),
        root_mask_disagreement_days=int(np.any((pred["roots"] > 0) != (ref["roots"] > 0), axis=1).sum()),
    )
    terms = loss_terms(pred, ref, scales)
    result["loss_terms"] = dict(zip(TERMS, terms.tolist(), strict=True))
    result["loss"] = float(terms.mean())
    return result


def score(ref, pred, train_days, initial_year, dz):
    verify(set(ref) == set(pred) and len(ref["obs"]) > train_days > 0, "held-out interval")
    np.testing.assert_array_equal(ref["clock"], pred["clock"])

    def segment(x, i, j):
        return {k: v[i:j] for k, v in x.items()}

    scales = training_scales(segment(ref, 0, train_days))

    def part(i, j):
        return period_metrics(segment(ref, i, j), segment(pred, i, j), dz, scales)

    return dict(
        training_scales={k: v.tolist() for k, v in scales.items()},
        training=part(0, train_days),
        holdout=part(train_days, None),
        all=part(0, None),
        annual={
            initial_year + i // DAYS_PER_YEAR: part(i, i + DAYS_PER_YEAR)
            for i in range(0, len(ref["obs"]), DAYS_PER_YEAR)
        },
    )


def reference(folder, expected_origin, mode, expected_source, ident, params, state, days):
    rec, digest, fields, final = compact_score.read(folder)
    origin = dict(expected_origin, mode=mode)
    verify(rec["origin"] == origin, "archived reference initial, forcing, bundle or mode")
    verify(
        rec["source"] == expected_source and rec["contract"]["source"] == expected_source, "archived reference model"
    )
    verify(
        rec["physics"] == origin["bundle"]["physics"] and rec["runtime"]["source_sha256"] == ident["source_sha256"],
        "archived reference physical identity",
    )
    verify(rec["runtime"]["x64"] and rec["precision"] == "float64", "archived reference precision")
    verify(
        rec["offset"] == 0 and rec["days"] == len(days.end_clock) and rec["multipliers"] == [1.0] * 4,
        "archived reference interval or scale",
    )
    verify(rec["contract"]["case"] == origin["case"] and rec["contract"]["mode"] == mode, "archived contract origin")
    verify(rec["contract"]["parameters"] == dict(zip(PARAMS, params.tolist(), strict=True)), "archived parameters")
    np.testing.assert_array_equal(fields["clock"], days.end_clock)
    metrics = audit(fields, state, package.rebuild(final)["column"], 0, origin["bundle"]["start"]["year"])
    return rec, digest, fields, final, metrics


def baseline_match(candidate, reference, final, ref_final):
    verify(set(candidate) == set(reference) and set(final) == set(ref_final), "baseline archive field names")
    result = {}
    for label, first, second in (("daily", candidate, reference), ("final", final, ref_final)):
        unequal = {}
        max_abs = {}
        for key in first:
            a, b = first[key], second[key]
            validate_arrays(a, b, f"archived baseline field {key}")
            if a.dtype.kind in "biu":
                np.testing.assert_array_equal(a, b, err_msg=key)
            else:
                np.testing.assert_allclose(a, b, atol=ATOL, rtol=0, err_msg=key)
                difference = float(np.abs(a - b).max(initial=0))
                max_abs[key] = difference
            unequal[key] = int(np.sum(a != b))
        result[label] = dict(exact=not any(unequal.values()), unequal_values=unequal, max_abs=max_abs)
    np.testing.assert_array_equal(candidate["obs"][:, 0] == 0, reference["obs"][:, 0] == 0)
    return result


def history_check(scores, fields, train_days, row):
    independently = np.asarray([scores["training"]["loss_terms"][k] for k in TERMS])
    recorded = np.asarray(row["parts"])
    x = fields["obs"][:train_days]
    summary = np.array(
        [
            x[:, 0].sum(),
            x[:, 1].sum(),
            x[-1, 2],
            x[-1, 3],
            (x[:, 0] == 0).sum(),
            np.abs(fields["carbon.balance"][:train_days]).max(),
            fields["ledger.soil"][:train_days].max(),
        ]
    )
    expected = np.asarray(row["summary"])
    np.testing.assert_allclose(independently, recorded, atol=ATOL, rtol=0, err_msg="training terms reproduction")
    np.testing.assert_allclose(summary, expected, atol=ATOL, rtol=0, err_msg="training summary reproduction")
    verify(summary[4] == expected[4], "training zero branch reproduction")
    return dict(
        loss=float(independently.mean()),
        recorded_loss=row["loss"],
        term_max_abs=float(np.abs(independently - recorded).max()),
        summary_max_abs=float(np.abs(summary - expected).max()),
        summary=summary.tolist(),
    )


def check_peak(proc):
    peak = proc.memory_info().peak_wset / 2**20
    verify(peak < MAX_PEAK_MIB, f"evaluation peak memory {peak:.1f} MiB")
    return peak


def run_site(args, site_folder, control, learned, fit, site_index, selected, record, proc):
    import jax

    from .compact_model import integrate

    t, c = perf_counter(), process_time()
    data, origin, weather = package.load(site_folder, record["runtime"], record["physics"], learned=True)
    site, state, params, days, baseline, baseline_norm = data
    manifest = origin["bundle"]
    case_source = read_json(site_folder / "case.json")["source"]
    verify(case_source == scripts(package.SOURCES), "case export source differs from training")
    verify(
        manifest["mode"] == fit["mode"] and manifest["seed"] == fit["seed"] and manifest["weights"] == fit["initial"],
        "training/case decoder identity",
    )
    train = fit["inputs"][site_index]
    verify(train["site"] == manifest["site_code"] and train["case"] == origin["case"], "training case identity")
    np.testing.assert_array_equal(train["parameter_values"], params)
    train_days = fit["years"] * DAYS_PER_YEAR
    verify(train["days"] == train_days < len(days.end_clock), "training boundary")
    verify(
        train["first"] == int(days.end_clock[0]) and train["last"] == int(days.end_clock[train_days - 1]),
        "training dates",
    )
    days = interval(days, int(state.clock), 0, None)
    expected_source = scripts(package.SOURCES + ("compact_run",))
    a, ar, ref, _, ref_metrics = reference(
        control, origin, "control", expected_source, record["runtime"], params, state, days
    )
    b, br, old, old_final, old_metrics = reference(
        learned, origin, manifest["name"], expected_source, record["runtime"], params, state, days
    )
    verify(ar == train["report"] and a["daily"] == train["daily"], "training targets differ from archived control")
    verify(len(weather["years"]) * DAYS_PER_YEAR == len(days.end_clock), "complete annual forcing")
    dz = np.asarray(site.water.dz)
    site_receipt = dict(
        origin=origin,
        control=dict(report=ar, daily=a["daily"], closure=ref_metrics["closure"]),
        learned=dict(report=br, daily=b["daily"], closure=old_metrics["closure"]),
        parameter_values=params.tolist(),
        days=len(days.end_clock),
        train_days=train_days,
        initial_clock=int(state.clock),
        first_year=manifest["start"]["year"],
        last_year=weather["years"][-1]["year"],
        runs={},
    )
    record["sites"][manifest["site_code"]] = site_receipt
    args.output.joinpath(manifest["site_code"]).mkdir()
    cpu_load = process_time() - c
    site_receipt.update(load_cpu_s=cpu_load, load_wall_s=perf_counter() - t)
    base_args = jax.block_until_ready(jax.device_put((site, state, params, days)))
    exe, timing = compile_checked(integrate, *base_args, baseline, baseline_norm)
    site_receipt["build"] = timing
    site_receipt["peak_mib"] = check_peak(proc)
    write(args.output / "run.json", record)
    for i in selected:
        step = fit["history"][i]
        p, norm = restore_weights(
            args.fit / step["file"], step["weights"], manifest["mode"] == "feedback", seed=manifest["seed"]
        )
        weight_diff = compare_weights(baseline, p, baseline_norm, norm, require_equal=i == 0)
        print(manifest["site_code"], i, "evaluating", len(days.end_clock), flush=True)
        (final, daily), sample = execute(exe, *base_args, p, norm)
        final, daily = jax.device_get((final, daily))
        fields = package.flatten(daily)
        final_fields = package.flatten(dict(column=final))
        closure = audit(fields, state, final, 0, manifest["start"]["year"])
        scores = score(ref, fields, train_days, manifest["start"]["year"], dz)
        reproduction = history_check(scores, fields, train_days, step["sites"][site_index])
        result = dict(
            index=i,
            weights=step["weights"],
            weight_delta=weight_diff,
            execution=sample,
            validation=closure,
            scores=scores,
            training_reproduction=reproduction,
            peak_mib=check_peak(proc),
            source=record["source"],
            origin=origin,
            days=len(days.end_clock),
        )
        if i == 0:
            result["archived_baseline"] = baseline_match(fields, old, final_fields, old_final)
        dest = args.output / manifest["site_code"] / f"{i:04d}"
        dest.mkdir()
        result["daily"] = package.save_npz(dest / "daily.npz", fields)
        result["final"] = package.save_npz(dest / "final.npz", final_fields)
        write(dest / "run.json", result)
        site_receipt["runs"][str(i)] = dict(
            weights=step["weights"],
            report=file_sha(dest / "run.json"),
            execution=sample,
            peak_mib=result["peak_mib"],
            training_reproduction=reproduction,
            periods={key: scores[key] for key in ("training", "holdout", "all")},
        )
        site_receipt["peak_mib"] = check_peak(proc)
        write(args.output / "run.json", record)
        print(
            manifest["site_code"],
            i,
            "complete",
            sample,
            "loss",
            [(key, scores[key]["loss"]) for key in ("training", "holdout", "all")],
            flush=True,
        )
        del daily, final, fields, final_fields
    site_receipt.update(cpu_s=process_time() - c, wall_s=perf_counter() - t)
    write(args.output / "run.json", record)


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(
            package.SOURCES + ("compact_fit", "compact_run", "compact_score", "compact_fit_eval", "compact_audit")
        ),
        environment={k: os.getenv(k) for k in ENV},
        sites={},
    )
    fit = training_receipt(args.fit, source_map(), ident, record["physics"])
    selected = list(dict.fromkeys([0, fit["best"], fit["updates"]]))
    verify(len(args.cases) == len(args.controls) == len(args.learned) == len(fit["inputs"]), "evaluation site count")
    record.update(
        fit_report=file_sha(args.fit / "run.json"),
        indices=selected,
        training_years=fit["years"],
        training_updates=fit["updates"],
        training_loss=[row["loss"] for row in fit["history"]],
        training_cpu_s=fit["cpu_s"],
        training_wall_s=fit["wall_s"],
        training_peak_mib=fit["peak_mib"],
        training_steps=[
            dict(
                index=row["index"],
                loss=row["loss"],
                grad_norm=row["grad_norm"],
                cpu_s=row["cpu_s"],
                step_applied=row["step_applied"],
            )
            for row in fit["history"]
        ],
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    for i, (site, control, learned) in enumerate(zip(args.cases, args.controls, args.learned, strict=True)):
        run_site(args, site, control, learned, fit, i, selected, record, proc)
    record.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=check_peak(proc))
    write(args.output / "run.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "fit", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("cases", "controls", "learned"):
        parser.add_argument("--" + key, type=Path, nargs="+", required=True)
    parser.add_argument("--cpu", type=int, default=14)
    run(parser.parse_args())
