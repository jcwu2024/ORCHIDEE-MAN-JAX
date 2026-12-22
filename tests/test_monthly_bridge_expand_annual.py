"""Synthetic B15b annual readback, failures and the two distinct cohorts."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_expand_annual as expand
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def synthetic_roster():
    return {
        f"s{i}": dict(
            rank=i,
            group="transfer" if i <= 4 else "other_control" if i == 15 else "unavailable" if i == 16 else "added",
            teacher_status="admitted" if i < 15 else "physical_failed",
            physical_verified=i < 16,
            row_sha=f"row{i}",
        )
        for i in range(1, 17)
    }


def test_sealed_attempt_index_cannot_drop_strict_failure(tmp_path):
    roster = synthetic_roster()
    rows, runs = [], []
    for kind in expand.KINDS:
        for seed in expand.SEEDS:
            run = dict(kind=kind, seed=seed, report=f"run-{kind}-{seed}", fit=f"fit-{kind}-{seed}", weights="weights")
            runs.append(run)
            for backend in expand.BACKENDS:
                n = 0
                for site, spec in roster.items():
                    ok = spec["physical_verified"] and (kind, seed, backend, site) != ("historical", 71, "strict", "s5")
                    rows.append(
                        dict(
                            kind=kind,
                            seed=seed,
                            backend=backend,
                            site=site,
                            **spec,
                            run=run["report"],
                            fit=run["fit"],
                            weights=run["weights"],
                            status="ok" if ok else "failed",
                        )
                    )
                    n += int(ok)
                run[f"{backend}_ok_after_readback"] = n
    path = tmp_path / "BRIDGE_EXPAND_TIMES_SITES.tsv"
    seal = expand.review.table(path, rows)
    report = dict(tables={"sites": seal}, runs=runs)
    index, _ = expand.report_index(tmp_path, report, roster)
    assert len(index) == 128 and index["historical", 71, "strict", "s5"]["status"] == "failed"
    assert index["historical", 71, "signed", "s5"]["status"] == "ok"
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError):
        expand.report_index(tmp_path, report, roster)


def archive(folder, name, fields):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    np.savez_compressed(path, **fields)
    return sha(path)


def test_readback_preserves_single_strict_failure_and_signed_success(tmp_path):
    annual = expand.annual
    n = annual.long.DAYS
    obs = np.tile([4.0, 2.0, 12.0, 20.0, 1.0, 1.0], (n, 1))
    fields = dict(obs=obs, clock=annual.CLOCKS, **{"carbon.valid": np.ones(n, bool)})
    params, physical = [1.0, 1.0, 1.0, 1.0], {"synthetic": "physical"}
    entry = dict(
        status="model_failed",
        parameters=params,
        physical=physical,
        reference=archive(tmp_path, "reference.npz", fields),
        backends={},
    )
    strict = dict(status="failed", reason="synthetic strict gate")
    folder = tmp_path / "strict"
    folder.mkdir()
    write(folder / "attempt.json", strict)
    strict["attempt_receipt"] = sha(folder / "attempt.json")
    entry["backends"]["strict"] = strict
    pred = obs.copy()
    pred[:, 2] += 2
    daily = dict(fields, obs=pred, **{"carbon.live_carbon": np.full(n, 12.0)})
    daily.update({"carbon." + name: pred[:, i] for i, name in enumerate(annual.CARBON)})
    folder = tmp_path / "signed"
    signed = dict(
        status="ok",
        daily=archive(folder, "base.npz", daily),
        final=archive(
            folder,
            "base-end.npz",
            {"column.clock": np.asarray(annual.long.END_CLOCK), "column.plant.carbon": np.ones(12)},
        ),
        last_clock=annual.long.END_CLOCK,
        zero_days=0,
        negative=[],
        total=annual.daily_run.summarize(pred),
    )
    write(folder / "attempt.json", signed)
    signed["attempt_receipt"] = sha(folder / "attempt.json")
    periods = annual.long.periods(obs, pred)
    signed["periods"] = periods
    entry["backends"]["signed"] = signed
    rows = {}
    for backend, saved in entry["backends"].items():
        rows[backend] = dict(
            status=saved["status"],
            raw_status=saved["status"],
            readback="verified",
            reason=saved.get("reason", ""),
            attempt=saved["attempt_receipt"],
            fit="fit",
            weights="weights",
            training_years="6",
        )
    future = periods["future24"]
    rows["signed"].update(
        T=future["T"],
        **future["components"],
        daily=signed["daily"],
        final=signed["final"],
        last_clock=annual.long.END_CLOCK,
        negative_days=0,
    )
    for stock in ("AGB", "BGB"):
        rows["signed"].update(
            {
                f"{stock}_error": future["stock_end_error"][stock],
                f"{stock}_abs_error": abs(future["stock_end_error"][stock]),
                f"{stock}_physical_end": future["physical"][stock],
                f"{stock}_predicted_end": future["predicted"][stock],
            }
        )
    outcomes = expand.site_readback(tmp_path, entry, rows, obs, params, physical, "source")
    assert outcomes["strict"]["modeled"] is None and outcomes["strict"]["status"] == "failed"
    assert outcomes["signed"]["modeled"][-1, 2] - outcomes["signed"]["physical"][-1, 2] == 2
    rows["signed"]["status"] = "readback_failed"
    rows["signed"]["reason"] = "previous independent readback rejected"
    preserved = expand.site_readback(tmp_path, entry, rows, obs, params, physical, "source")
    assert preserved["signed"]["modeled"] is None and preserved["signed"]["status"] == "readback_failed"


def test_cohort_means_and_both_seeds_keep_nominal_sixteen_slots():
    roster = synthetic_roster()
    ref = np.full((48, len(expand.OBS)), 10.0)
    results = {}
    for kind in expand.KINDS:
        for seed in expand.SEEDS:
            for backend in expand.BACKENDS:
                for site, spec in roster.items():
                    absent = not spec["physical_verified"]
                    failed = absent or (kind, seed, backend, site) == ("historical", 71, "strict", "s5")
                    value = 2.0 if kind == "historical" else -0.5
                    results[kind, seed, backend, site] = dict(
                        status="failed" if failed else "ok",
                        raw_status="failed" if failed else "ok",
                        readback="verified",
                        reason="synthetic" if failed else "",
                        physical=None if absent else ref,
                        modeled=None if failed else ref + value,
                        parameters=None if absent else [1, 1, 1, 1],
                        physical_sha="physical" if not absent else None,
                        reference_sha="ref",
                        daily_sha="daily",
                        final_sha="final",
                        attempt_sha="attempt",
                        fit="fit",
                        weights="weights",
                        training_years=6,
                    )
    tables = expand.tables(results, roster)
    assert len(tables["ATTEMPTS"]) == 128 and len(tables["TRAJECTORIES"]) == 128 * 48
    assert len(tables["SITE_PERIODS"]) == 128 * 4 * 6
    paired = next(
        r
        for r in tables["PAIRS"]
        if (r["cohort"], r["backend"], r["aggregation"], r["window"], r["variable"], r["metric"])
        == ("new12", "strict", "two_seed_site_mean", "future24", "AGB", "bias")
    )
    assert paired["expected"] == 12 and paired["n_paired"] == 10
    assert paired["historical"] == 2 and paired["expand"] == -0.5 and paired["magnitude_delta"] == -1.5
    assert paired["improved"] == 10
    transfer = next(
        r
        for r in tables["ANNUAL_MEANS"]
        if (r["cohort"], r["backend"], r["aggregation"], r["year"])
        == ("transfer4", "strict", "two_seed_site_mean", 2010)
    )
    assert transfer["expected"] == transfer["n_paired"] == 4 and transfer["AGB_expand"] == 9.5
    unavailable = next(r for r in tables["TRAJECTORIES"] if r["site"] == "s16")
    assert unavailable["AGB_physical"] is unavailable["AGB_predicted"] is None
    assert "other_control" in {r["cohort"] for r in tables["PAIRS"]}
    results.pop(("expand", 43, "signed", "s7"))
    with pytest.raises(ValueError, match="grid"):
        expand.tables(results, roster)
