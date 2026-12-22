"""B15 synthetic cohort, receipt and failed-attempt gates."""

import copy

import pytest

from research.monthly_coarse_graining import bridge_expand_assess as assess
from research.monthly_coarse_graining import bridge_expand_readback as read


def training(seed=43, admitted=6):
    sites = [*assess.long.MAIN, assess.long.OLD_FAILURE, assess.long.EXTRA, *(f"mock{i}" for i in range(48))]
    network = dict(seed=seed, width=24, memory=48)
    old = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        completed=1450,
        control=False,
        network=network,
        parameters=34512,
        physics=assess.long.long_panel.PHYSICS,
        rate=0.00025,
        epochs=10,
        batch=2,
        arms=list(assess.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        starting=dict(report="pre", step=2900, weights="initial", network=network),
        initial=dict(sha="initial", optimizer_sha="adam"),
        contract=dict(
            seed=seed,
            protocol="old",
            schedule="same",
            normalization_years=6,
            updates=1450,
            years={s: 24 if s in assess.long.MAIN else 6 for s in sites},
            total_years=24600,
        ),
        runtime={"backend": "cpu"},
    )
    receipt = assess.acceptance_proof(
        dict(rows=[dict(site=f"mock{i}", status="admitted" if i < admitted else "physical_failed") for i in range(12)]),
        "a" * 64,
    )
    current = copy.deepcopy(old)
    current.update(objective="expand")
    current["contract"].update(
        protocol=assess.expand.PROTOCOL,
        expansion=receipt["report"],
        years={s: 24 if s in set(assess.long.MAIN) | set(receipt["admitted"]) else 6 for s in sites},
        total_years=24600 + 900 * admitted,
    )
    return current, old, receipt


@pytest.mark.parametrize("seed", assess.SEEDS)
@pytest.mark.parametrize("admitted", (4, 6, 12))
def test_exact_new_years_and_same_old_roster(seed, admitted):
    meta, old, receipt = training(seed, admitted)
    assert len(assess.training_sites(meta, old, "validation", seed, receipt)) == 58
    assert len(assess.training_sites(meta, old, "long", seed, receipt)) == 58
    assert sum(y == 24 for y in meta["contract"]["years"].values()) == 8 + admitted


def test_failed_admissions_remain_six_years_and_no_extra_windows():
    meta, old, receipt = training()
    for site, years in (("mock6", 24), ("mock0", 6), (assess.long.MAIN[0], 6), (assess.long.EXTRA, 24)):
        wrong = copy.deepcopy(meta)
        wrong["contract"]["years"][site] = years
        with pytest.raises(ValueError, match="windows"):
            assess.training_sites(wrong, old, "long", 43, receipt)
    for contract in (
        {"total_years": 24600},
        {"schedule": "changed"},
        {"expansion": "other"},
        {"normalization_years": 24},
    ):
        wrong = dict(meta, contract=meta["contract"] | contract)
        with pytest.raises(ValueError):
            assess.training_sites(wrong, old, "validation", 43, receipt)
    with pytest.raises(ValueError):
        assess.training_sites(dict(meta, starting={"step": 2900}), old, "validation", 43, receipt)


def test_acceptance_requires_exact_nominal_slots_and_four_admitted():
    for n in (0, 3):
        rows = [dict(site=f"mock{i}", status="admitted" if i < n else "failed") for i in range(12)]
        with pytest.raises(ValueError, match="fewer than four"):
            assess.acceptance_proof(dict(rows=rows), "a" * 64)
    meta, old, receipt = training()
    summary = copy.deepcopy(receipt)
    summary["rows"][0]["site"] = summary["rows"][1]["site"]
    with pytest.raises(ValueError, match="nominal"):
        assess.acceptance_proof(summary, receipt["report"])
    summary = copy.deepcopy(receipt)
    summary["rows"][-1]["site"] = assess.long.MAIN[0]
    summary = assess.acceptance_proof(summary, receipt["report"])
    with pytest.raises(ValueError, match="remainder"):
        assess.training_sites(meta, old, "validation", 43, summary)


def test_forecast_and_readback_use_only_registered_paths():
    root = assess.ROOT
    assert assess.forecast_path(root, "long", 71) == root / assess.ASSESS / "long/71"
    assert read.readback_path(root, 43) == root / assess.ASSESS / "readback/43"
    with pytest.raises(ValueError):
        assess.forecast_path(root, "test", 43)
    with pytest.raises(ValueError):
        assess.fit_path(root, 17)


def test_raw_receipt_binds_expansion_and_original_training_checkpoint():
    meta, old, admission = training()
    root = assess.ROOT
    fit = assess.fit_path(root, 43)
    network = meta["network"]
    ck = dict(report="new", step=1450, weights="newweights", network=network)
    old_ck = dict(report="old", step=1450, weights="oldweights", network=network)
    active = {r["site"] for r in meta["roster"]["rows"]}
    inputs = (fit, meta, active, ck, old_ck, admission)
    source = {"mock": "digest"}
    record = dict(
        format=1,
        status="complete",
        kind="validation",
        fit_kind="expand",
        objective="expand",
        starting=meta["starting"],
        historical_fit=old_ck,
        acceptance=admission,
        training_protocol=assess.expand.PROTOCOL,
        fit_path=str(fit),
        variant="m48",
        seed=43,
        task="expanded",
        mode="extended",
        network=network,
        parameters=34512,
        source=source,
        protocol=assess.batch.protocol_digest(),
        fit=ck,
        physics=meta["physics"],
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        group="validation",
        obs=list(assess.OBS),
        backend="cpu",
        precision="float64",
        runtime=meta["runtime"],
        environment=assess.ENV,
        **assess.evaluator.fingerprints(ck, meta["physics"]),
    )
    seal = assess.capacity.seal(record, "digest")
    read.verify_receipt(record, "digest", seal, inputs, meta["runtime"], source)
    with pytest.raises(ValueError, match="expansion"):
        read.verify_receipt(
            dict(record, acceptance=dict(admission, report="wrong")), "digest", seal, inputs, meta["runtime"], source
        )
    with pytest.raises(ValueError):
        read.verify_receipt(
            dict(record, training_windows=old["contract"]["years"]), "digest", seal, inputs, meta["runtime"], source
        )


def test_all_failed_prediction_grid_still_has_every_nominal_slot():
    tables = {k: [] for k in read.TABLES}
    for backend in assess.dev.BACKENDS:
        for site in (*assess.original.DEVELOPMENT, assess.original.DEV_FAILURE):
            for arm in assess.dev.ARMS:
                tables["attempts"].append(
                    dict(
                        objective="expand",
                        backend=backend,
                        domain="development",
                        site=site,
                        arm=arm,
                        status="physical_failed" if site == assess.original.DEV_FAILURE else "failed",
                        reason="recorded",
                        last_clock=None,
                    )
                )
            tables["development"].append(dict(site=site))
        for site in assess.long.SITES:
            tables["attempts"].append(
                dict(
                    objective="expand",
                    backend=backend,
                    domain="long",
                    site=site,
                    arm="base",
                    status="physical_failed" if site == assess.long.OLD_FAILURE else "failed",
                    reason="recorded",
                    last_clock=None,
                )
            )
            tables["endpoints"].append(dict(site=site))
        tables["overview"].append(dict(development_n=0))
    assert len(tables["attempts"]) == 68
    read.check_tables(tables, {"validation": 0, "long": 0})
    tables["attempts"].pop()
    with pytest.raises(ValueError, match="grid"):
        read.check_tables(tables, {"validation": 0, "long": 0})
