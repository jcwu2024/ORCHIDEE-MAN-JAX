"""Synthetic annual readback and equal-station paired statistics."""

from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_annual as annual
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def daily_observations():
    n = annual.long.DAYS
    years = np.arange(n) // 365
    days = np.arange(n) % 365
    obs = np.column_stack(
        (
            np.ones(n) * 4,
            np.ones(n) * 2,
            10 + years + days / 365,
            20 + 2 * years + days / 365,
            np.ones(n),
            np.ones(n),
        )
    ).astype(np.float64)
    return dict(obs=obs, clock=annual.CLOCKS.copy(), **{"carbon.valid": np.ones(n, dtype=bool)})


def save(folder, name, fields):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    np.savez_compressed(path, **fields)
    return sha(path)


def test_annual_stock_endpoint_and_flux_sum_with_original_periods(tmp_path):
    fields = daily_observations()
    observations = annual.checked_observations(fields)
    values = annual.annual_values(observations)
    assert values.shape == (48, 6)
    assert values[0, 0] == 4 * 365 and values[-1, 1] == 2 * 365
    assert values[0, 2] == observations[364, 2]
    assert values[-1, 3] == observations[-1, 3]
    site = tmp_path / "synthetic"
    entry = dict(
        reference=save(site, "reference.npz", fields),
        parameters=[1.0, 2.0, 0.5, 1.0],
        physical=dict(
            study="original",
            verification=dict(
                initial=dict(pass_all=True, case="case", initial="restart"),
                control=dict(pass_all=True, daily="physical", last_clock=annual.long.END_CLOCK),
            ),
        ),
    )
    ref, provenance = annual.reference(site, entry)
    assert provenance["daily"] == "physical" and np.array_equal(ref, observations)
    prediction = observations.copy()
    prediction[:, 2] += 1
    prediction[-1, 2] = ref[-1, 2]
    modeled = dict(fields, obs=prediction, **{"carbon.live_carbon": np.full(len(prediction), 12.0)})
    modeled.update({"carbon." + name: prediction[:, i] for i, name in enumerate(annual.CARBON)})
    folder = site / "strict"
    daily_sha = save(folder, "base.npz", modeled)
    final_sha = save(
        folder,
        "base-end.npz",
        {
            "column.clock": np.asarray(annual.long.END_CLOCK),
            "column.plant.carbon": np.ones(12),
        },
    )
    attempt = dict(
        status="ok",
        daily=daily_sha,
        final=final_sha,
        last_clock=annual.long.END_CLOCK,
        zero_days=0,
        negative=[],
        total=annual.daily_run.summarize(prediction),
    )
    write(folder / "attempt.json", attempt)
    attempt["attempt_receipt"] = sha(folder / "attempt.json")
    attempt["periods"] = annual.long.periods(ref, prediction)
    raw, original = annual.prediction(folder, attempt, "strict", ref)
    assert original["future24"]["stock_end_error"]["AGB"] == 0.0
    scores = annual.period_errors(values, annual.annual_values(raw), "future24")
    assert scores["mae"][2] == pytest.approx(23 / 24)
    assert scores["rmse"][2] == pytest.approx(np.sqrt(23 / 24))
    assert scores["end_error"][2] == 0.0
    altered = deepcopy(attempt)
    altered["periods"]["future24"]["T"] += 0.1
    with pytest.raises(ValueError, match="recomputed"):
        annual.prediction(folder, altered, "strict", ref)
    broken = dict(fields, clock=fields["clock"].copy())
    broken["clock"][365] += 48
    with pytest.raises(ValueError, match="clock"):
        annual.checked_observations(broken)


def test_failed_prediction_and_summary_binding_do_not_open_other_forecasts(tmp_path):
    folder = tmp_path / "failed"
    folder.mkdir()
    failed = dict(status="failed", reason="synthetic model failure")
    write(folder / "attempt.json", failed)
    failed["attempt_receipt"] = sha(folder / "attempt.json")
    assert annual.prediction(folder, failed, "signed", daily_observations()["obs"]) == (None, None)

    fit, forecast, summary = (tmp_path / p for p in ("fit", "long", "summary"))
    summary.mkdir()
    # Neither the development forecast nor any score table is present in this fixture.
    source = {"method": "source"}
    record = dict(seed=43, fit={"report": "fit"}, runtime={"cpu": "mock"}, starting={"step": 1450}, protocol="scoring")
    body = dict(
        objective="joint",
        seed=43,
        fit=record["fit"],
        runtime=record["runtime"],
        fit_path=str(fit.resolve()),
        starting=record["starting"],
        source=source,
        protocol="training",
        scoring_protocol="scoring",
        main=list(annual.MAIN),
        proof={
            str(fit.resolve()): "fit",
            str(forecast.resolve()): "long",
            str((tmp_path / "validation").resolve()): "missing by design",
        },
        counts={"attempts": 68},
        prediction_paths={"long": str(forecast.resolve())},
    )
    write(summary / "run.json", body)
    write(summary / "complete.json", dict(run=sha(summary / "run.json"), attempts="sealed-table"))
    assert annual.bind_summary(summary, fit, forecast, "long", record, "joint", source, "training")["source"] == source
    with pytest.raises(ValueError, match="readback"):
        annual.bind_summary(summary, fit, forecast, "wrong-long", record, "joint", source, "training")


def test_complete_station_denominators_and_signed_bias_magnitude():
    group = "direction"
    models, contrasts = annual.model_grid(group)
    assert models == ("historical", "joint", "rotate")
    assert contrasts == (("rotate", "historical"), ("rotate", "joint"))
    lost = annual.MAIN[0]
    reference = annual.annual_values(daily_observations()["obs"])
    results = {}
    for model in models:
        for seed in annual.SEEDS:
            for backend in annual.BACKENDS:
                for site in annual.MAIN:
                    failed = (model, seed, backend, site) == ("rotate", 71, "strict", lost)
                    modeled = reference + {"historical": 2.0, "joint": 1.0, "rotate": -0.5}[model]
                    scores = {
                        w: dict(T=0.1, components=dict.fromkeys(annual.OBS, 0.1), stock_end_error={"AGB": 0, "BGB": 0})
                        for w in annual.WINDOWS
                    }
                    results[model, seed, backend, site] = dict(
                        status="failed" if failed else "ok",
                        reason="synthetic" if failed else None,
                        physical=reference,
                        modeled=None if failed else modeled,
                        original_scores=None if failed else scores,
                        reference_sha="ref",
                        daily_sha=None if failed else "daily",
                        final_sha=None if failed else "final",
                        attempt_sha="attempt",
                        report="report",
                        checkpoint="weights",
                        parameters=[1, 1, 1, 1],
                        training_years=24,
                    )
    tables = annual.tables(results, group)
    expected = len(models) * len(annual.SEEDS) * len(annual.BACKENDS) * len(annual.MAIN)
    assert len(tables["attempts".upper()]) == expected
    assert len(tables["TRAJECTORIES"]) == expected * 48
    assert len(tables["SITE_PERIODS"]) == expected * 4 * 6
    assert (
        len(tables["PAIR_SITES"])
        == len(contrasts) * len(annual.SEEDS) * len(annual.BACKENDS) * len(annual.MAIN) * 4 * 6 * 4
    )
    row = next(
        r
        for r in tables["PAIRS"]
        if (r["model"], r["reference"], r["seed"], r["backend"], r["window"], r["variable"], r["metric"])
        == ("rotate", "joint", 71, "strict", "future24", "BGB", "bias")
    )
    assert row["expected"] == 8 and row["n"] == 7 and row["improved"] == 7
    assert row["before_mean"] == 1 and row["after_mean"] == -0.5 and row["mean_change"] == -1.5
    assert row["magnitude_change"] == -0.5 and row["reduction_pct"] == 50
    failed_year = next(
        r
        for r in tables["TRAJECTORIES"]
        if (r["model"], r["seed"], r["backend"], r["site"], r["year"]) == ("rotate", 71, "strict", lost, 2010)
    )
    assert failed_year["AGB_physical"] is not None and failed_year["AGB_predicted"] is None
    assert (
        next(r for r in tables["ANNUAL_MEANS"] if (r["model"], r["backend"], r["year"]) == ("rotate", "strict", 2010))[
            "n_sites"
        ]
        == 7
    )
    assert {r["site"] for r in tables["EXCLUSIONS"]} == {annual.long.OLD_FAILURE, annual.long.EXTRA}
    assert all(not ({annual.long.OLD_FAILURE, annual.long.EXTRA} & {r["site"]}) for r in tables["ATTEMPTS"])
    results.pop(("rotate", 71, "strict", lost))
    with pytest.raises(ValueError, match="planned"):
        annual.tables(results, group)
