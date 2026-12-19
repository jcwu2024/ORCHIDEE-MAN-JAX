"""Read back the frozen roots_joint training trajectories; run no model."""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

import jax_orchidee

from . import daily_assess, shared_assess, shared_data, shared_score, spatial_evidence
from .compact_run import OBS
from .daily_fit import FIT_ARMS
from .daily_labels import ARMS
from .daily_run import summarize as daily_total
from .delivery_capture import verify
from .fit_water import scripts
from .spatial_evidence import close, digest

DAYS = 2190
FLUXES = ("GPP", "NPP", "resp_maint", "resp_growth")
FLUX_COLUMNS = [OBS.index(v) for v in FLUXES]
DIRECTIONS = ("lower", "equal", "higher")
MIN_GATE = 1.0e-8
ROOT = Path("E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining")
COMMON = ("obs", "clock", "carbon.valid", "carbon.live_carbon") + tuple(
    "carbon." + name for name in ("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")
)
DIAGNOSTICS = {
    "growth_water": "carbon.growth_water",
    "limit_w": "carbon.limit_w",
    "limit_n": "carbon.limit_n",
    "resource": "carbon.resource",
    "maintenance_uncut": "carbon.maintenance_uncut",
}
PHYSICAL = (
    *COMMON,
    *DIAGNOSTICS.values(),
    "active",
    "ledger.water_available",
    "humrel",
    "next_humrel",
    "gpp",
    "carbon",
)
PREDICTED = (*COMMON, *DIAGNOSTICS.values(), "active", "supplied", "h_mean", "gs_sum")


def divide(a, b):
    return float(a / b) if b else None


def read_fields(path, expected, fields):
    verify(digest(path) == expected, f"SHA-256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        verify(len(data.files) == len(set(data.files)) and set(fields) <= set(data.files), str(path))
        result = {name: data[name] for name in fields}
    verify(all(np.isfinite(a).all() for a in result.values()), f"nonfinite fields: {path}")
    return result


def check_observations(z, clock):
    obs = z["obs"]
    verify(obs.shape == (len(clock), len(OBS)), "observation shape")
    verify(obs.dtype == np.float64 and (obs[:, 0] >= 0).all(), "daily GPP branch")
    np.testing.assert_array_equal(clock, z["clock"])
    verify(z["carbon.valid"].shape == clock.shape and z["carbon.valid"].all(), "valid daily transitions")
    for i, key in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        np.testing.assert_array_equal(z["carbon." + key], obs[:, i])
    np.testing.assert_allclose(obs[:, 0] - obs[:, 4] - obs[:, 5], obs[:, 1], rtol=0, atol=1e-8)
    for field in DIAGNOSTICS.values():
        verify(z[field].shape == clock.shape, field)


def check_physical(z, entry, clock):
    check_observations(z, clock)
    n = len(clock)
    for key in ("active", "humrel", "gpp"):
        verify(z[key].shape == (n, 48), key)
    verify(z["active"].dtype == bool and z["ledger.water_available"].dtype.kind in "iu", "source masks")
    np.testing.assert_array_equal(z["gpp"][~z["active"]], 0.0)
    np.testing.assert_allclose(z["gpp"].sum(1), z["obs"][:, 0], rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(z["humrel"][1:, 0], z["next_humrel"][:-1])
    verify(z["carbon"].shape == (n, 21), "physical carbon shape")
    np.testing.assert_allclose(z["carbon"][:, :12].sum(1), z["carbon.live_carbon"], rtol=1e-14)
    supplied = z["ledger.water_available"]
    active = z["active"].sum(1)
    verify(
        supplied.shape == (n,) and np.all((active <= supplied) & (supplied <= (z["humrel"] > MIN_GATE).sum(1))),
        "activity and supply in source clock",
    )
    verify(
        entry["active"] == int(active.sum()) and entry["zero_days"] == int((z["obs"][:, 0] == 0).sum()),
        "physical mask receipt",
    )
    verify(entry["last_clock"] == int(clock[-1]), "physical end clock")
    verify(len(entry["annual"]) == n // 365, "physical annual receipts")
    for i, receipt in enumerate(entry["annual"]):
        obs = z["obs"][i * 365 : (i + 1) * 365]
        totals = daily_total(obs)
        annual = dict(
            year=1963 + i,
            days=365,
            zero_gpp=int((obs[:, 0] == 0).sum()),
            **totals,
            means=dict(zip(OBS, obs.mean(0).tolist(), strict=True)),
        )
        verify(close(receipt, annual), "physical annual receipt")
    return diagnostics(z, supplied, active, z["humrel"].mean(1))


def check_forecast(z, entry, clock, final):
    check_observations(z, clock)
    supplied, active = z["supplied"], z["active"]
    for field in ("supplied", "active", "h_mean", "gs_sum"):
        verify(z[field].shape == clock.shape, field)
    verify(supplied.dtype.kind in "iu" and active.dtype.kind in "iu", "predicted mask count")
    verify(np.all((active >= 0) & (active <= supplied) & (supplied <= 48)), "predicted activity and supply")
    verify(entry["last_clock"] == int(clock[-1]) == int(final["column.clock"]), "prediction end clock")
    np.testing.assert_allclose(final["column.plant.carbon"][:12].sum(), z["carbon.live_carbon"][-1], rtol=1e-14)
    verify(entry["zero_days"] == int((z["obs"][:, 0] == 0).sum()), "prediction zero receipt")
    verify(close(entry["total"], daily_total(z["obs"])), "prediction total receipt")
    return diagnostics(z, supplied, active, z["h_mean"])


def diagnostics(z, supplied, active, h_mean):
    return dict(supplied=supplied, active=active, h_mean=h_mean, **{k: z[v] for k, v in DIAGNOSTICS.items()})


def ordered_masks(a, b):
    """Comparisons of model-owned observables at the same day, forecast relative to physical."""
    return dict(lower=b < a, equal=b == a, higher=b > a)


def partitions(reference, forecast, physical, predicted):
    """All-day comparisons and mutually exclusive partitions of physical nonzero days."""
    rz = reference[:, 0] == 0
    pz = forecast[:, 0] == 0
    supplied = ordered_masks(physical["supplied"], predicted["supplied"])
    active = ordered_masks(physical["active"], predicted["active"])
    equal_counts = supplied["equal"] & active["equal"]
    h_amount = ordered_masks(physical["h_mean"], predicted["h_mean"])
    water_limit = ordered_masks(physical["limit_w"], predicted["limit_w"])
    return {
        "all": {"all_days": np.ones(len(rz), dtype=bool)},
        "zero_confusion": {
            "both_zero": rz & pz,
            "missed_zero": rz & ~pz,
            "false_zero": ~rz & pz,
            "both_nonzero": ~rz & ~pz,
        },
        "nonzero_supply_activity": {
            f"supply_{s}_activity_{a}": ~rz & supplied[s] & active[a] for s in DIRECTIONS for a in DIRECTIONS
        },
        "nonzero_h_mean": {f"h_mean_{k}": ~rz & v for k, v in h_amount.items()},
        "nonzero_limit_w": {f"limit_w_{k}": ~rz & v for k, v in water_limit.items()},
        "nonzero_counts_h_mean": {
            "counts_differ": ~rz & ~equal_counts,
            **{f"equal_counts_h_mean_{k}": ~rz & equal_counts & v for k, v in h_amount.items()},
        },
        "nonzero_counts_limit_w": {
            "counts_differ": ~rz & ~equal_counts,
            **{f"equal_counts_limit_w_{k}": ~rz & equal_counts & v for k, v in water_limit.items()},
        },
    }


def masked_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def error_rows(site, arm, ref, pred, physical, predicted, scales, many_zero):
    """Each mask contributes signed daily differences and absolute daily differences additively."""
    masks = partitions(ref, pred, physical, predicted)
    error = pred - ref
    ref_total = ref.sum(0)
    l1_total = abs(error).sum(0)
    rows = []
    for partition, bins in masks.items():
        eligible = np.ones(len(ref), dtype=bool) if partition in ("all", "zero_confusion") else ref[:, 0] != 0
        np.testing.assert_array_equal(np.stack(tuple(bins.values())).sum(0), eligible.astype(int))
        # Exact mask partition plus numerical add-back, for all four flux columns.
        for values in (ref, pred, error, abs(error)):
            expected = values[eligible][:, FLUX_COLUMNS].sum(0)
            recovered = sum(values[mask][:, FLUX_COLUMNS].sum(0) for mask in bins.values())
            np.testing.assert_allclose(recovered, expected, rtol=1e-12, atol=1e-9)
        for name, mask in bins.items():
            row = dict(
                site=site,
                arm=arm,
                many_zero_days=many_zero,
                partition=partition,
                bin=name,
                days=int(mask.sum()),
                day_fraction=float(mask.mean()),
            )
            for prefix, diag in (("physical", physical), ("predicted", predicted)):
                for key in ("supplied", "active", "maintenance_uncut"):
                    row[f"{prefix}_{key}_sum"] = int(diag[key][mask].sum())
                for key in ("h_mean", "growth_water", "limit_w", "limit_n", "resource"):
                    row[f"{prefix}_{key}_mean"] = masked_mean(diag[key], mask)
            for i in FLUX_COLUMNS:
                var = OBS[i]
                a, b = float(ref[mask, i].sum()), float(pred[mask, i].sum())
                signed, absolute = float(error[mask, i].sum()), float(abs(error[mask, i]).sum())
                row.update(
                    {
                        f"{var}_physical": a,
                        f"{var}_predicted": b,
                        f"{var}_signed": signed,
                        f"{var}_daily_abs": absolute,
                        f"{var}_abs_fraction": divide(absolute, l1_total[i]),
                        f"{var}_signed_fraction_physical": divide(signed, ref_total[i]),
                        f"{var}_daily_signed_scaled": signed / len(ref) / scales[var],
                        f"{var}_daily_abs_scaled": absolute / len(ref) / scales[var],
                    }
                )
            rows.append(row)
    return rows


def site_arm_row(site, arm, ref, pred, physical, predicted, full_physical, score):
    rz, pz = ref[:, 0] == 0, pred[:, 0] == 0
    missed, false = rz & ~pz, ~rz & pz
    row = dict(
        site=site,
        arm=arm,
        many_zero_days=score["many_zero_days"],
        status="ok",
        days=len(ref),
        physical_zeros=int(rz.sum()),
        predicted_zeros=int(pz.sum()),
        missed_zeros=int(missed.sum()),
        false_zeros=int(false.sum()),
        true_zeros=int((rz & pz).sum()),
        physical_zero_no_supplied=int((rz & (physical["supplied"] == 0)).sum()),
        physical_zero_no_active=int((rz & (physical["active"] == 0)).sum()),
        physical_zero_all_entry_h_closed=int((rz & (full_physical["humrel"] <= MIN_GATE).all(1)).sum()),
        missed_predicted_supplied=int((missed & (predicted["supplied"] > 0)).sum()),
        missed_predicted_active=int((missed & (predicted["active"] > 0)).sum()),
        missed_rate=divide(missed.sum(), rz.sum()),
        false_rate=divide(false.sum(), (~rz).sum()),
        A=score["A"],
        D=score["D"],
        selection=score["selection"],
    )
    for i, var in enumerate(OBS):
        a, b = (ref[-1, i], pred[-1, i]) if i in (2, 3) else (ref[:, i].sum(), pred[:, i].sum())
        row.update(
            {
                f"{var}_physical": float(a),
                f"{var}_predicted": float(b),
                f"{var}_difference": float(b - a),
                f"{var}_difference_fraction": divide(b - a, a),
                f"{var}_scale": score["scale"][var],
                f"{var}_trajectory": score["trajectory"][arm][var],
                f"{var}_daily_abs": float(abs(pred[:, i] - ref[:, i]).sum()),
            }
        )
        if i in FLUX_COLUMNS:
            row[f"{var}_missed_zeros_difference"] = float((pred[missed, i] - ref[missed, i]).sum())
            row[f"{var}_missed_zeros_daily_abs"] = float(abs(pred[missed, i] - ref[missed, i]).sum())
        if arm != "base":
            row[f"{var}_response_normalized_rmse"] = score["response"][arm][var]
            for key, value in score["signals"][arm][var].items():
                row[f"{var}_response_{key}"] = value
    return row


def site_statistics(rows, field):
    """First average arms per site, then average sites; retain denominator and extremes."""
    per_site = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            per_site[row["site"]].append(row[field])
    if not per_site:
        return dict(n_sites=0, mean=None, median=None, min=None, max=None, min_site=None, max_site=None)
    site_values = {s: float(np.mean(values)) for s, values in per_site.items()}
    min_site, max_site = min(site_values, key=site_values.get), max(site_values, key=site_values.get)
    return dict(
        n_sites=len(site_values),
        mean=float(np.mean(list(site_values.values()))),
        median=float(np.median(list(site_values.values()))),
        min=site_values[min_site],
        max=site_values[max_site],
        min_site=min_site,
        max_site=max_site,
    )


def arm_groups(rows):
    for arm in (*FIT_ARMS, "interventions", "all_arms"):
        subset = (
            rows
            if arm == "all_arms"
            else [r for r in rows if (r["arm"] != "base" if arm == "interventions" else r["arm"] == arm)]
        )
        yield arm, subset


def strata(rows):
    yield "all", rows
    yield "at_least_30", [r for r in rows if r["many_zero_days"]]
    yield "below_30", [r for r in rows if not r["many_zero_days"]]


def aggregate_budget(rows):
    """Raw sums are unweighted site sums; equal-site ratios carry the scientific comparison."""
    result = {}
    for arm, subset in arm_groups(rows):
        by_arm = {}
        for stratum, selected in strata(subset):
            groups = defaultdict(list)
            for r in selected:
                groups[(r["partition"], r["bin"])].append(r)
            by_stratum = {}
            for (partition, name), values in groups.items():
                rec = dict(
                    n_site_arms=len(values),
                    n_sites=len({r["site"] for r in values}),
                    days=sum(r["days"] for r in values),
                    n_nonempty=sum(r["days"] > 0 for r in values),
                    equal_site_day_fraction=site_statistics(values, "day_fraction"),
                    flux={},
                )
                for v in FLUXES:
                    sums = {
                        k: sum(r[f"{v}_{k}"] for r in values) for k in ("physical", "predicted", "signed", "daily_abs")
                    }
                    stats = {
                        k: site_statistics(values, f"{v}_{k}")
                        for k in ("abs_fraction", "signed_fraction_physical", "daily_signed_scaled", "daily_abs_scaled")
                    }
                    rec["flux"][v] = dict(raw_sums=sums, equal_site=stats)
                for prefix in ("physical", "predicted"):
                    rec[prefix] = {
                        k: sum(r[f"{prefix}_{k}_sum"] for r in values)
                        for k in ("supplied", "active", "maintenance_uncut")
                    }
                    rec[prefix].update(
                        {
                            k: site_statistics(values, f"{prefix}_{k}_mean")
                            for k in ("h_mean", "growth_water", "limit_w", "limit_n", "resource")
                        }
                    )
                by_stratum.setdefault(partition, {})[name] = rec
            by_arm[stratum] = by_stratum
        result[arm] = by_arm
    return result


def aggregate_arms(rows):
    count_keys = (
        "days",
        "physical_zeros",
        "predicted_zeros",
        "missed_zeros",
        "false_zeros",
        "true_zeros",
        "physical_zero_no_supplied",
        "physical_zero_no_active",
        "physical_zero_all_entry_h_closed",
        "missed_predicted_supplied",
        "missed_predicted_active",
    )
    result = {}
    for arm, subset in arm_groups(rows):
        result[arm] = {}
        for stratum, selected in strata(subset):
            if not selected:
                continue
            counts = {key: sum(r[key] for r in selected) for key in count_keys}
            stats = {key: site_statistics(selected, key) for key in ("missed_rate", "false_rate")}
            flux = {}
            for var in OBS:
                flux[var] = {k: site_statistics(selected, f"{var}_{k}") for k in ("difference_fraction", "trajectory")}
                flux[var]["raw_sums"] = {
                    k: sum(r[f"{var}_{k}"] for r in selected)
                    for k in ("physical", "predicted", "difference", "daily_abs")
                }
            result[arm][stratum] = dict(
                n_site_arms=len(selected),
                n_sites=len({r["site"] for r in selected}),
                counts=counts,
                equal_site=stats,
                observations=flux,
            )
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def run(root, output, cpu):
    started_wall, started_cpu = perf_counter(), process_time()
    proc = psutil.Process()
    proc.cpu_affinity([cpu])
    verify(proc.cpu_affinity() == [cpu], "single logical CPU")
    start_source = digest(Path(__file__))
    git_start = git("rev-parse", "HEAD")
    branch = git("branch", "--show-current")
    panel = root / "compact_20261219" / "panel"
    folder = root / "shared_20261219" / "train" / "roots_joint"
    # The existing readers check published result, protocol/source SHA, roster
    # order, admission/label receipts and every physical arm's SHA. They do not
    # load initial/forcing arrays or run the model.
    report, report_sha = spatial_evidence.report(folder, "train", "roots_joint", {})
    verify(report["candidate"]["backend"] == "rooted" and report["freeze"] is None, "roots_joint train only")
    verify(report["roster"]["prefix"] is None, "full training roster")
    verify(report["physics"] == git("rev-parse", "HEAD:jax_orchidee"), "physical tree SHA")
    roster = shared_data.roster(panel, "train")
    verify(roster == report["roster"] and len(roster["rows"]) == 32, "original roster")
    fit = report["candidate"]["fit"]
    verify(shared_assess.provenance(Path(report["fit_path"]), fit["step"], roster) == fit, "fit receipt")
    verify(fit["step"] == 730, "roots_joint original checkpoint")
    site_rows, budget_rows, statuses = [], [], []
    reevaluated = {}
    for row in roster["rows"]:
        site = row["site"]
        entry = report["sites"][site]
        status = dict(
            site=site,
            admission=row["status"],
            forecast=entry["status"],
            reason=entry.get("reason", ""),
            expected_arms=len(FIT_ARMS),
            completed_arms=0,
        )
        statuses.append(status)
        if row["status"] != "admitted":
            verify(entry == dict(status="physical_" + row["status"], reason=row["reason"]), "physical failure receipt")
            reevaluated[site] = entry
            continue
        label, params, clock = spatial_evidence.physical_metadata(panel, row, report["physics"])
        verify(tuple(row["arms"]) == tuple(entry["arms"]) == FIT_ARMS, "frozen arm order")
        verify(
            entry["status"] == "ok" and all(r["status"] == "ok" for r in entry["arms"].values()),
            "unexpected incomplete roots_joint site; this report records 29 complete sites",
        )
        verify(label["caller"] == scripts(("panel_labels",)), "label caller SHA")
        verify(
            label["panel"]
            == dict(selection=roster["selection"], group="train", admission=row["case_receipt"], arms=list(FIT_ARMS)),
            "label panel metadata",
        )
        checks = {}
        physical_obs, predicted_obs = {}, {}
        for arm, expected in row["arms"].items():
            phys_entry, pred_entry = label["arms"][arm], entry["arms"][arm]
            verify(phys_entry["sha"] == expected, "physical arm receipt")
            np.testing.assert_array_equal(phys_entry["multipliers"], ARMS[arm])
            actual = params * np.asarray(ARMS[arm])
            np.testing.assert_array_equal(phys_entry["parameters"], actual)
            np.testing.assert_array_equal(pred_entry["parameters"], actual)
            ref = read_fields(panel / "labels" / site / f"{arm}.npz", expected, PHYSICAL)
            pred = read_fields(folder / site / f"{arm}.npz", pred_entry["daily"], PREDICTED)
            final = read_fields(
                folder / site / f"{arm}-end.npz", pred_entry["final"], ("column.clock", "column.plant.carbon")
            )
            p_diag = check_physical(ref, phys_entry, clock)
            h_diag = check_forecast(pred, pred_entry, clock, final)
            physical_obs[arm], predicted_obs[arm] = ref["obs"], pred["obs"]
            verify(
                close(daily_assess.scores(ref["obs"], pred["obs"], (1095,)), pred_entry["diagnostics"]),
                "all, split and annual daily score receipts",
            )
            checks[arm] = p_diag, h_diag, {"humrel": ref["humrel"]}
        score = shared_score.score(physical_obs, predicted_obs)
        verify(close(score, entry["score"]), "original spatial score")
        reevaluated[site] = dict(status="ok", score=score)
        status["completed_arms"] = len(checks)
        for arm in FIT_ARMS:
            ref, pred = physical_obs[arm], predicted_obs[arm]
            physical, predicted, physical_extra = checks[arm]
            site_rows.append(site_arm_row(site, arm, ref, pred, physical, predicted, physical_extra, score))
            budget_rows.extend(
                error_rows(site, arm, ref, pred, physical, predicted, score["scale"], score["many_zero_days"])
            )
        print(site, entry["status"], flush=True)
    verify(sum(r["completed_arms"] for r in statuses) == 145 and len(site_rows) == 145, "29 x 5 complete arms")
    recomputed_summary = shared_score.summary(reevaluated)
    verify(close(recomputed_summary, report["summary"]), "original cohort summary")
    verify(start_source == digest(Path(__file__)), "reader source changed")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "site_status.csv", statuses)
    write_csv(output / "site_arm.csv", site_rows)
    write_csv(output / "error_budget.csv", budget_rows)
    result = dict(
        format=1,
        group="train",
        source="roots_joint",
        report_sha256=report_sha,
        selection_sha256=roster["selection"],
        candidate=report["candidate"],
        roster=roster,
        source_report_git=report["git"],
        physical_tree=report["physics"],
        protocol_summary=recomputed_summary,
        arm_summary=aggregate_arms(site_rows),
        budget=aggregate_budget(budget_rows),
        provenance=dict(
            command=sys.argv,
            checkout=git("rev-parse", "--show-toplevel"),
            branch=branch,
            git_start=git_start,
            git_end=git("rev-parse", "HEAD"),
            script_sha256=start_source,
            python=sys.executable,
            module=jax_orchidee.__file__,
            numpy=np.__version__,
            platform=platform.platform(),
            cpu=proc.cpu_affinity(),
            environment={
                k: os.environ.get(k)
                for k in (
                    "PJRT_NPROC",
                    "JAX_PLATFORMS",
                    "JAX_ENABLE_X64",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                )
            },
            panel=str(panel.resolve()),
            forecasts=str(folder.resolve()),
            checks=dict(
                site_order=True,
                admission_and_receipt_sha256=True,
                physical_tree_sha=True,
                physical_array_sha256=True,
                forecast_and_final_sha256=True,
                fit_receipt=True,
                parameters=True,
                exact_clock=True,
                daily_and_annual_score_receipts=True,
                cohort_summary=True,
                partition_add_back=True,
            ),
            cpu_s=process_time() - started_cpu,
            wall_s=perf_counter() - started_wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        ),
    )
    write_json(output / "summary.json", result)
    write_json(
        output / "complete.json",
        {
            name: digest(output / name)
            for name in ("summary.json", "site_status.csv", "site_arm.csv", "error_budget.csv")
        },
    )
    return result


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    args = options()
    run(args.root, args.output, args.cpu)
