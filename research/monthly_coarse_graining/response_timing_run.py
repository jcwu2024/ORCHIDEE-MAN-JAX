"""Read archived checked_control and replay missing day-entry state on old TRAIN only."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import (
    daily_assess,
    daily_labels,
    daily_run,
    shared_assess,
    shared_data,
    shared_score,
    signed_audit,
    spatial_evidence,
)
from . import response_timing as timing
from .compact_run import ENV, OBS
from .daily_fit import FIT_ARMS
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .spatial_evidence import close, digest

# The signed report digest, distinct from the strict training report.
SIGNED_RECEIPT = "760b54653adbf424642e2bc55b938eec0dfac0a1b5c3c75d5649002c3129d8ef"
STRICT_RECEIPT = "07fa9c0df8a81f5c246eb021c707a91131543102a4c5366ea611dcc9129d9b5b"
FIT_RECEIPT = "1be0a67487f735a5a8f71783e97f65cecf55a034072d1814a1184ffac6a40681"
WEIGHT_RECEIPT = "fba38f4065707d998cf0de65f28e0b064a16b4b730ff2045b4348e4e219c5721"
ATOL = 1e-8
SWAPS = {
    "original": (),
    "water_humidity": ("humrel", "qsurf"),
    "area": ("area",),
    "physiology_tide": ("vcmax", "growth_temp", "tide"),
    "physical": ("humrel", "qsurf", "area", "vcmax", "growth_temp", "tide"),
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def replay(site, column, params, days, p, norm):
    """Keep signed_rooted.advance untouched; scan once and observe missing inlets."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import rooted_model as model
    from . import signed_rooted
    from .long_transition import CanopyInputs

    initial = model.begin(p, column)
    encoded = model.encode(p, norm, days)
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    # The same original entry assertion in signed_rooted.scan.
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )

    def step(old, day):
        new, (daily, pred, photo) = signed_rooted.advance(site, old, params, day, p, norm, trace=True)
        # Annual opening leaves old h/q and canopy variables untouched.
        f = model.net.inlet(pred.end, old.humrel, old.qsurf)
        inlet = CanopyInputs(
            f.humrel,
            f.qsurf,
            old.plant.lai,
            old.plant.veget,
            old.plant.vcmax,
            old.plant.temp_growth,
            daily.inundation,
        )
        return new, (daily, inlet, old.plant.carbon[0], photo)

    return jax.lax.scan(jax.checkpoint(step), initial, encoded)


def observed_arrays(daily, inlet, leaf, photo, case, z):
    """Daily scalar comparisons plus raw 48-step inlet values for paired fast RMS."""
    sw = np.asarray(case.days.air.swdown)
    phys_supply = ((z["humrel"] > 1e-8) & (sw > 1e-8)).sum(axis=1)
    pred_supply = ((inlet.humrel > 1e-8) & (sw > 1e-8)).sum(axis=1)
    np.testing.assert_array_equal(phys_supply, z["ledger.water_available"])
    np.testing.assert_array_equal(pred_supply, daily["supplied"])
    phys_leaf = np.r_[np.asarray(case.state.plant.carbon)[0], z["carbon"][:-1, 0]]
    np.testing.assert_allclose(z["lai"], 0.0153 * phys_leaf, rtol=0, atol=1e-10)
    np.testing.assert_allclose(inlet.lai, 0.0153 * leaf, rtol=0, atol=1e-10)
    for name, h in (("humrel", inlet.humrel), ("qsurf", inlet.qsurf)):
        np.testing.assert_array_equal(h[0, 0], getattr(case.state.fast, name))
        verify(h.shape == (timing.DAYS, 48) and np.isfinite(h).all(), name)
    np.testing.assert_allclose(inlet.humrel.mean(1), daily["h_mean"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(inlet.qsurf.min(1), daily["min_q"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(photo.gpp.sum(1), daily["obs"][:, 0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(photo.assimilate.sum(1), daily["active"])
    physical = np.column_stack(
        (
            z["obs"],
            z["humrel"].mean(1),
            z["qsurf"].mean(1),
            phys_supply / 48,
            phys_leaf,
            z["lai"],
            z["veget"],
            z["carbon.available_carbon"],
            z["carbon.resource"],
        )
    )
    forecast = np.column_stack(
        (
            daily["obs"],
            inlet.humrel.mean(1),
            inlet.qsurf.mean(1),
            pred_supply / 48,
            leaf,
            inlet.lai,
            inlet.veget,
            daily["carbon.available_carbon"],
            daily["carbon.resource"],
        )
    )
    fast_phys = np.stack((z["humrel"], z["qsurf"]), axis=-1)
    fast_pred = np.stack((inlet.humrel, inlet.qsurf), axis=-1)
    verify(np.isfinite(physical).all() and np.isfinite(forecast).all(), "finite daily scalar diagnostic")
    return physical, forecast, fast_phys, fast_pred


def physical_check(case, ref, label, clock):
    """Reproduce the original teacher labels' checks and carbon/water closure receipts."""
    admission = daily_labels.validate(ref, clock, case.state)
    verify(ref["carbon.valid"].shape == clock.shape and ref["carbon.valid"].all(), "Teacher valid transitions")
    for key, value in admission.items():
        verify(close(value, label[key]), f"teacher label {key}")
    obs, live = ref["obs"], ref["carbon.live_carbon"]
    for i, k in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        np.testing.assert_array_equal(obs[:, i], ref["carbon." + k])
    change = np.diff(np.r_[np.asarray(case.state.plant.carbon)[:12].sum(), live])
    residual = change - obs[:, 1] + ref["carbon.death"] + ref["carbon.turnover"]
    closure = dict(
        live_gC=float(np.abs(residual).max()),
        npp_gC=float(np.abs(obs[:, 0] - obs[:, 4] - obs[:, 5] - obs[:, 1]).max()),
        **{k: float(np.abs(ref["ledger." + k]).max()) for k in ("soil", "canopy", "evaporation", "energy")},
    )
    for name, x in closure.items():
        verify(x < (1e-7 if name == "energy" else 1e-8), f"Teacher closure: {name}")
        verify(abs(x - label["closure"][name]) <= 1e-8, f"Teacher closure receipt: {name}")
    return closure


def local_swap(compiler, case, inlet, photo, z):
    import jax

    from . import long_transition as tr

    check, series, times = {}, [], {}
    truth = tr.physical_inputs(z)
    for name, columns in SWAPS.items():
        y, times[name] = compiler.run(
            "C3", tr.condition, case.site, case.state.plant, case.days.air, inlet, truth, tr.mask_of(columns)
        )
        y = jax.device_get(y)
        series.append(y.gpp.sum(1))
        if name in ("original", "physical"):
            check[name] = dict(gpp=y.gpp, gsmean=y.gsmean, active=y.assimilate)
    ctl = tr.local_controls(dict(gpp=photo.gpp, gsmean=photo.gsmean, active=photo.assimilate), z, check)
    verify(all(v["gpp_passed"] for v in ctl.values()), "same-day C3 substitution control")
    out = np.stack(series)
    np.testing.assert_allclose(out[[0, -1]], np.stack((photo.gpp.sum(1), z["obs"][:, 0])), atol=ATOL, rtol=0)
    return out, dict(control=ctl, timings=times)


def provenance(base, panel):
    signed_folder = base / "v2_20261220/signed_audit/checked_control"
    strict_folder = base / "v2_20261220/train/checked_control"
    fit = base / "v2_20261220/cohort/checked_control"
    raw = (signed_folder / "run.json").read_bytes()
    signed = json.loads(raw)
    verify(
        sha(raw) == json.loads((signed_folder / "complete.json").read_bytes())["run"] == SIGNED_RECEIPT,
        "signed report receipt",
    )
    strict, strict_sha = spatial_evidence.report(strict_folder, "train", "checked_control", {})
    verify(strict_sha == STRICT_RECEIPT, "strict report receipt")
    train = signed["groups"]["train"]
    roster = shared_data.roster(panel, "train")
    verify(
        roster == train["roster"] == strict["roster"] and train["strict_report"] == strict_sha,
        "frozen TRAIN roster",
    )
    verify(
        len(roster["rows"]) == 32 and sum(row["status"] == "admitted" for row in roster["rows"]) == 29,
        "32 scheduled/29 admitted",
    )
    ck = shared_assess.provenance(fit, 730, roster)
    verify(ck["report"] == FIT_RECEIPT and ck["weights"] == WEIGHT_RECEIPT, "fit/weights receipt")
    verify(
        ck == strict["candidate"]["fit"] == signed["signed_candidate"]["fit"] == signed["strict_candidate"]["fit"]
        and strict["candidate"] == signed["strict_candidate"],
        "fit identity shared by strict and signed report",
    )
    verify(signed["signed_candidate"]["backend"] == "signed_rooted" and signed["tolerance"] == ATOL, "signed model")
    for item in (signed, signed["signed_candidate"]):
        verify(item["source"] == scripts(tuple(item["source"])), "signed evaluator source changed")
    verify(signed["signed_candidate"]["protocol"] == shared_assess.protocol(), "protocol identity")
    verify(close(train["summary"], shared_score.summary(train["sites"])), "signed summary receipt")
    return signed, train, strict, fit, ck, signed_folder, strict_folder


def example_rows(sites, physical, forecast, swaps):
    gpp_col = OBS.index("GPP")
    arm = FIT_ARMS.index("vc110")
    rows = []
    for site in timing.EXAMPLES:
        i = sites.index(site)
        for period, end in (("first7", 7), ("first30", 30), ("first90", 90), ("first365", 365), ("full", timing.DAYS)):
            ref = physical[i, [0, arm], :end, gpp_col].sum(1)
            pred = forecast[i, [0, arm], :end, gpp_col].sum(1)
            p, h = float(ref[1] - ref[0]), float(pred[1] - pred[0])
            row = dict(
                site=site,
                period=period,
                days=end,
                physical_base=float(ref[0]),
                hybrid_base=float(pred[0]),
                teacher_response=p,
                hybrid_response=h,
                signed_response_error=h - p,
                signed_base_error=float(pred[0] - ref[0]),
            )
            gpp = swaps[timing.EXAMPLES.index(site), :, :, :end].sum(axis=-1)
            for k, name in enumerate(SWAPS):
                d = float(gpp[1, k] - gpp[0, k])
                row.update({f"{name}_response": d, f"{name}_error": d - p})
            rows.append(row)
    return rows


def run(args):
    verify(args.cpu == 8, "Round 1 timing CPU 8 only")
    start_cpu, start_wall = process_time(), perf_counter()
    proc, ident = runtime(args)
    import jax

    from . import rooted_boundary, rooted_model

    verify(proc.cpu_affinity() == [8], "single logical CPU 8")
    verify(
        all(os.getenv(k) == "1" for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single-thread environment",
    )
    base = args.root / "outputs/research/monthly_coarse_graining"
    panel = base / "compact_20261219/panel"
    signed, train, strict, fit, ck, signed_folder, strict_folder = provenance(base, panel)
    record = dict(
        **identity(args),
        format=1,
        group="train",
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        source=scripts((*signed["source"], "response_timing", "response_timing_run")),
        plan=digest(Path(__file__).with_name("RESPONSE_TIMING_PLAN.md")),
        signed_report=SIGNED_RECEIPT,
        strict_report=STRICT_RECEIPT,
        fit=ck,
        roster=train["roster"],
        strict_score_summary=strict["summary"],
        builds={},
        sites={},
    )
    verify(record["physics"] == signed["physics"] == strict["physics"], "physical tree")
    p, norm, loaded = rooted_boundary.load_fit(fit, 730)
    verify(loaded == ck, "checkpoint load")
    args.output.mkdir(parents=True, exist_ok=False)
    compiler = signed_audit.Compiler(record["builds"])
    sites, physical, forecast, clocks, rain, rainfall_means, seasons = [], [], [], [], [], [], []
    fast_error, fast_signal, fast_base = [], [], []
    example_swaps = {}
    scores = {}

    def persist():
        record.update(
            cpu_s=process_time() - start_cpu,
            wall_s=perf_counter() - start_wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        write_json(args.output / "run.json", record)

    persist()
    for row in train["roster"]["rows"]:
        site = row["site"]
        archived = train["sites"][site]
        previous = strict["sites"][site]
        if row["status"] != "admitted":
            verify(
                archived == previous == dict(status="physical_" + row["status"], reason=row["reason"]), "failure roster"
            )
            record["sites"][site] = scores[site] = archived
            persist()
            continue
        verify(
            archived["status"] == "ok" and tuple(row["arms"]) == FIT_ARMS == tuple(archived["arms"]),
            "complete TRAIN site with original arms",
        )
        case = shared_data.load_case(panel, ident, record["physics"], row)
        label, base_params, clock = spatial_evidence.physical_metadata(panel, row, record["physics"])
        verify(label["caller"] == scripts(("panel_labels",)), "original label caller")
        verify(
            label["panel"]
            == dict(
                selection=train["roster"]["selection"],
                group="train",
                admission=row["case_receipt"],
                arms=list(FIT_ARMS),
            ),
            "label panel receipt",
        )
        np.testing.assert_array_equal(case.params, base_params)
        np.testing.assert_array_equal(case.days.end_clock, clock)
        precip = np.asarray(case.days.air.precip_rain, dtype=np.float64).sum(axis=1) * 1800
        means, season = timing.rainfall_seasons(precip)
        details = record["sites"][site] = dict(status="running", origin=case.origin, arms={})
        site_phys, site_pred, site_fe, site_fs = [], [], [], []
        site_swaps = {}
        phys_obs, pred_obs = {}, {}
        initial = jax.device_get(rooted_model.begin(p, case.state))

        for arm in FIT_ARMS:
            orig = archived["arms"][arm]
            old = previous["arms"][arm]
            teacher = label["arms"][arm]
            expected = row["arms"][arm]
            actual = base_params * np.asarray(daily_labels.ARMS[arm])
            verify(
                orig["status"] == "ok" and orig["strict_status"] == old["status"] and teacher["sha"] == expected,
                "signed arm and strict receipt",
            )
            np.testing.assert_array_equal(teacher["multipliers"], daily_labels.ARMS[arm])
            for item in (orig, teacher):
                np.testing.assert_array_equal(item["parameters"], actual)
            if old["status"] == "ok":
                np.testing.assert_array_equal(old["parameters"], actual)
            # The free-running replay receives only physical setup, independent weather and weights.
            details["arms"][arm] = arm_record = dict(
                status="running", expected={"physical": expected, "signed": orig["daily"], "signed_end": orig["final"]}
            )
            persist()
            (end, (d, inlet, leaf, photo)), cost = compiler.run(
                "replay", replay, case.site, case.state, actual, case.days, p, norm
            )
            end, d, inlet, leaf, photo = jax.device_get((end, d, inlet, leaf, photo))
            fields = package.flatten(d)
            final = package.flatten(dict(column=end))
            saved = package.read_npz(signed_folder / "train" / site / f"{arm}.npz", orig["daily"])
            saved_end = package.read_npz(signed_folder / "train" / site / f"{arm}-end.npz", orig["final"])
            ev = signed_audit.compare_fields(saved, fields)
            ev_end = signed_audit.compare_fields(saved_end, final)
            max_diff = max(*ev.values(), *ev_end.values())
            verify(max_diff <= ATOL, ("signed replay mismatch", site, arm, max_diff))
            np.testing.assert_array_equal(fields["obs"][:, 0] == 0, saved["obs"][:, 0] == 0)
            np.testing.assert_array_equal(fields["obs"][:, 0] < 0, saved["obs"][:, 0] < 0)
            replay_audit = daily_run.audit(fields, initial, end)
            for k in ("last_clock", "zero_days"):
                verify(replay_audit[k] == orig[k], f"archive {k}")
            for k in ("live_gC", "npp_gC"):
                verify(abs(replay_audit["closure"][k] - orig["closure"][k]) <= ATOL, "archive closure")
            for k in ("min_q", "min_predicted_diag_temperature_K"):
                verify(abs(replay_audit[k] - orig[k]) <= ATOL, f"archive {k}")
            verify(close(daily_run.summarize(saved["obs"]), orig["total"]), "archive totals")
            if old["status"] == "ok":
                old_d = package.read_npz(strict_folder / site / f"{arm}.npz", old["daily"])
                old_final = package.read_npz(strict_folder / site / f"{arm}-end.npz", old["final"])
                comparison = signed_audit.compare_success(old_d, old_final, saved, saved_end)
            else:
                comparison = signed_audit.compare_failures(old, saved["obs"][:, 0], clock)
            verify(close(comparison, orig["comparison"]), "original strict/signed comparison")
            # Teacher inputs and labels are accessed only after pure free-running replay checks.
            params, z = shared_data.reference(panel, row, case, arm)
            np.testing.assert_array_equal(params, actual)
            closure = physical_check(case, z, teacher, clock)
            diag = daily_assess.scores(z["obs"], saved["obs"], (1095,))
            verify(close(diag, orig["diagnostics"]), "signed daily/annual score receipt")
            a, b, fast_ref, fast_hyb = observed_arrays(fields, inlet, leaf, photo, case, z)
            # Preserve the archived values for fields that were already present.
            a[:, : len(OBS)], b[:, : len(OBS)] = z["obs"], saved["obs"]
            for metric, values in (
                ("humrel", saved["h_mean"]),
                ("supplied_fraction", saved["supplied"] / 48),
                ("available_carbon", saved["carbon.available_carbon"]),
                ("resource", saved["carbon.resource"]),
            ):
                b[:, timing.METRICS.index(metric)] = values
            if arm == "base":
                base_ref, base_hyb = fast_ref, fast_hyb
                site_fb = timing.rms(base_hyb - base_ref, 1)
            else:
                delta_ref, delta_hyb = fast_ref - base_ref, fast_hyb - base_hyb
                site_fe.append(timing.rms(delta_hyb - delta_ref, 1))
                site_fs.append(timing.rms(delta_ref, 1))
            if site in timing.EXAMPLES and arm in ("base", "vc110"):
                site_swaps[arm], ctl = local_swap(compiler, case, inlet, photo, z)
                arm_record["swap"] = ctl
            site_phys.append(a)
            site_pred.append(b)
            phys_obs[arm], pred_obs[arm] = z["obs"], saved["obs"]
            arm_record.update(
                status="ok",
                timing=cost,
                signed_archive_max_abs=max_diff,
                replay_day=ev,
                replay_end=ev_end,
                strict_status=old["status"],
                strict_reason=old.get("reason"),
                negative_days=len(orig["negative"]),
                zero_days=orig["zero_days"],
                teacher_closure=closure,
                parameters=actual.tolist(),
            )
            persist()
        score = shared_score.score(phys_obs, pred_obs)
        verify(close(score, archived["score"]), "original signed score")
        scores[site] = dict(status="ok", score=score)
        details.update(status="ok", score=score, rainfall_month_means=means.tolist())
        sites.append(site)
        physical.append(site_phys)
        forecast.append(site_pred)
        clocks.append(clock)
        rain.append(precip)
        rainfall_means.append(means)
        seasons.append(season)
        fast_error.append(site_fe)
        fast_signal.append(site_fs)
        fast_base.append(site_fb)
        if site in timing.EXAMPLES:
            example_swaps[site] = np.stack([site_swaps[arm] for arm in ("base", "vc110")])
        persist()
        print(site, "complete signed five-arm replay", flush=True)
    verify(len(sites) == 29 and close(shared_score.summary(scores), train["summary"]), "complete signed cohort")
    verify(set(example_swaps) == set(timing.EXAMPLES), "three predefined site swaps")
    physical, forecast, seasons = np.asarray(physical), np.asarray(forecast), np.asarray(seasons)
    scales = np.stack([timing.scale(v[0]) for v in physical])
    error, ref, pred, base_error = timing.paired(physical, forecast, scales)
    daily_summary, error30, teacher30 = timing.daily_cohort(error, ref, base_error)
    arr = dict(
        physical=physical,
        hybrid=forecast,
        scale=scales,
        sites=np.asarray(sites),
        arms=np.asarray(FIT_ARMS),
        day=np.arange(1, timing.DAYS + 1),
        metrics=np.asarray(timing.METRICS),
        units=np.asarray(timing.UNITS),
        clock=np.stack(clocks),
        precipitation=np.stack(rain),
        climatology=np.stack(rainfall_means),
        season=seasons,
        fast_error_rms=np.stack(fast_error),
        fast_teacher_rms=np.stack(fast_signal),
        fast_base_rms=np.stack(fast_base),
        fast_metrics=np.asarray(("humrel", "qsurf")),
    )
    artifact = {"daily.npz": package.save_npz(args.output / "daily.npz", arr)}
    common = dict(
        metrics=arr["metrics"],
        day=arr["day"],
        groups=np.asarray(timing.GROUPS),
        statistic=np.asarray(("mean", "q25", "median", "q75")),
    )
    artifact["daily_cohort.npz"] = package.save_npz(args.output / "daily_cohort.npz", {**daily_summary, **common})
    swaps = np.stack([example_swaps[s] for s in timing.EXAMPLES])
    artifact["same_day_c3.npz"] = package.save_npz(
        args.output / "same_day_c3.npz",
        dict(
            gpp=swaps,
            sites=np.asarray(timing.EXAMPLES),
            arms=np.asarray(("base", "vc110")),
            substitutions=np.asarray(tuple(SWAPS)),
            day=arr["day"],
        ),
    )
    onsets = timing.onset_rows(sites, error30, teacher30)
    tables = {
        "onsets.csv": onsets,
        "onset_cohort.csv": timing.onset_cohort(onsets),
        "period_cohort.csv": timing.period_rows(error, ref, pred, base_error, seasons),
        "examples.csv": example_rows(sites, physical, forecast, swaps),
    }
    for name, rows in tables.items():
        write_csv(args.output / name, rows)
        artifact[name] = digest(args.output / name)
    verify(scripts(tuple(record["source"])) == record["source"], "source changed during run")
    record.update(
        status="complete",
        artifact=artifact,
        admitted=len(sites),
        signed_summary=shared_score.summary(scores),
        planned=32,
        arms=29 * len(FIT_ARMS),
        metrics=list(timing.METRICS),
        strict_failure_arms=sum(
            a["strict_status"] != "ok" for s in record["sites"].values() for a in s.get("arms", {}).values()
        ),
        signed_negative_days=sum(
            a["negative_days"] for s in record["sites"].values() for a in s.get("arms", {}).values()
        ),
        max_archived_replay_abs=max(
            a["signed_archive_max_abs"] for s in record["sites"].values() for a in s.get("arms", {}).values()
        ),
    )
    persist()
    write_json(args.output / "complete.json", dict(run=digest(args.output / "run.json"), **artifact))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=8)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
