"""Synthetic M48 trial receipts, independent annual grids and registry evolution."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import research.monthly_coarse_graining as modules
from research.monthly_coarse_graining import bridge_trial_assess as trial
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def synthetic_fit(tmp_path, long_count):
    seed = 43
    sites = [*trial.annual.MAIN, *(f"synthetic-{i}" for i in range(50))]
    path = tmp_path / "fit"
    path.mkdir()
    weights = path / "weights.npz"
    weights.write_bytes(b"synthetic")
    meta = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        objective="joint",
        control=False,
        completed=trial.STEPS,
        runtime={"backend": "cpu", "x64": True},
        network=trial.pair.evaluator.network("m48", seed),
        parameters=trial.pair.evaluator.COUNTS["m48"],
        physics=trial.pair.long.long_panel.PHYSICS,
        arms=list(trial.pair.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        contract=dict(
            seed=seed, protocol="training", years={s: 24 if i < long_count else 6 for i, s in enumerate(sites)}
        ),
        starting=dict(step=1450, weights="initial"),
        checkpoints={str(trial.STEPS): dict(file=weights.name, sha=sha(weights))},
    )
    write(path / "run.json", meta)
    write(path / "complete.json", dict(run=sha(path / "run.json"), updates=trial.STEPS))
    ck = trial.pair.shared_assess.provenance(path, trial.STEPS, meta["roster"])
    return path.resolve(), meta, set(sites), ck, {"configuration": "original"}


def registry(monkeypatch, inputs):
    registered = SimpleNamespace(BASE=trial.BASE, SEEDS=trial.SEEDS, accepted=lambda *args: inputs)
    monkeypatch.setattr(modules, "bridge_trials", registered, raising=False)
    return registered


@pytest.mark.parametrize("count", (8, 20))
def test_trial_accepts_only_registered_m48_windows(tmp_path, monkeypatch, count):
    inputs = synthetic_fit(tmp_path, count)
    r = registry(monkeypatch, inputs)
    assert trial.registered(tmp_path, "candidate-1", 43, inputs[1]["runtime"]) == inputs
    for key, value in (("completed", 231), ("variant", "m96"), ("control", True)):
        changed = (inputs[0], inputs[1] | {key: value}, *inputs[2:])
        r.accepted = lambda *args: changed
        with pytest.raises(ValueError, match="M48"):
            trial.registered(tmp_path, "candidate-1", 43, inputs[1]["runtime"])
    changed = deepcopy(inputs)
    changed[1]["contract"]["years"][trial.annual.MAIN[0]] = 6
    r.accepted = lambda *args: changed
    with pytest.raises(ValueError, match="M48"):
        trial.registered(tmp_path, "candidate-1", 43, inputs[1]["runtime"])
    for invalid in ("../candidate", "x/y", "x:y", ""):
        with pytest.raises(ValueError, match="scope"):
            trial.forecast_path(tmp_path, invalid, 43, "summary")


def sealed_forecast(root, inputs, kind, source, registry_digest):
    meta = inputs[1]
    args = SimpleNamespace(name="candidate", seed=43, kind=kind)
    ids = dict(physics=meta["physics"], precision="float64", backend="cpu")
    record = trial.assessment_record(args, meta["runtime"], ids, source, registry_digest, inputs)
    record["status"] = "complete"
    path = trial.forecast_path(root, args.name, args.seed, kind)
    path.mkdir(parents=True)
    write(path / "run.json", record)
    digest = sha(path / "run.json")
    write(path / "complete.json", trial.pair.capacity.seal(record, digest))
    return record, digest


def test_forecast_receipt_binds_accepted_model_and_audits_registry_version(tmp_path):
    inputs = synthetic_fit(tmp_path, 8)
    ident = inputs[1]["runtime"]
    source = {"evaluation": "original"}
    saved, digest = sealed_forecast(tmp_path, inputs, "validation", source, "a" * 64)
    actual, got, n = trial.read_forecast(tmp_path, "candidate", 43, "validation", ident, inputs, source, raw=False)
    assert actual == saved and got == digest and n is None
    assert actual["registry_source"] == "a" * 64
    changed = (*inputs[:4], {"configuration": "changed"})
    with pytest.raises(ValueError, match="model proof"):
        trial.read_forecast(tmp_path, "candidate", 43, "validation", ident, changed, source, raw=False)
    with pytest.raises(ValueError, match="assessment receipt"):
        trial.read_forecast(
            tmp_path, "candidate", 43, "validation", ident, inputs, {"evaluation": "changed"}, raw=False
        )


def annual_record():
    physical = dict.fromkeys(trial.annual.OBS, 365.0)
    predicted = dict.fromkeys(trial.annual.OBS, 731.0)
    p = dict(
        annual=[
            dict(first_year=y, last_year=y, days=365, physical=physical, predicted=predicted)
            for y in trial.annual.YEARS
        ],
        **{
            w: dict(
                T=5.0,
                components=dict.fromkeys(trial.annual.OBS, 1.0),
                stock_end_error={"AGB": 366.0, "BGB": 366.0},
            )
            for w in trial.annual.WINDOWS
        },
    )
    sites = {}
    for i, site in enumerate(trial.annual.MAIN):
        attempts = {}
        for backend in trial.annual.BACKENDS:
            failed = i == 1 or (i == 0 and backend == "strict")
            attempts[backend] = (
                dict(status="failed", reason="synthetic", attempt_receipt="attempt")
                if failed
                else dict(status="ok", attempt_receipt="attempt", daily="daily", final="final", periods=p)
            )
        sites[site] = dict(
            role="main",
            status="ok" if i >= 2 else "model_failed",
            parameters=[1.0, 2.0, 3.0, 4.0],
            reference="reference",
            backends=attempts,
        )
    return dict(
        objective="candidate",
        seed=43,
        sites=sites,
        fit={"weights": "weights"},
        training_windows=dict.fromkeys(trial.annual.MAIN, 24),
    )


def test_full_annual_grid_retains_failed_entries_and_physical_values(tmp_path, monkeypatch):
    record = annual_record()
    fallback = trial.annual.MAIN[1]

    def synthetic_reference(folder, entry):
        assert folder == tmp_path / fallback
        # Give both stocks and annual fluxes the same physical value as the checked scores.
        obs = np.ones((trial.annual.long.DAYS, len(trial.annual.OBS)), dtype=np.float64)
        obs[:, trial.annual.STOCK] = 365.0
        return obs, {}

    monkeypatch.setattr(trial.annual, "reference", synthetic_reference)
    tables = trial.annual_tables(tmp_path, record, "forecast")
    trajectories = tables["annual_trajectories"]
    assert len(trajectories) == 2 * 8 * 48
    failed = [r for r in trajectories if r["status"] == "failed"]
    assert len(failed) == 3 * 48
    assert all(r["AGB_physical"] == 365.0 and r["GPP_physical"] == 365.0 for r in failed)
    assert all(r["AGB_predicted"] is None and r["GPP_error"] is None for r in failed)
    periods = tables["annual_periods"]
    assert len(periods) == 16 * 4 * 6
    good = next(r for r in periods if r["status"] == "ok" and r["window"] == "future24" and r["variable"] == "AGB")
    assert good["mae"] == 366.0 and good["end_error"] == 366.0
    for source in tables["annual_attempts"]:
        assert source["reference_sha"] == "reference" and source["report"] == "forecast"
    # A backend cannot introduce a different physical annual value.
    broken = deepcopy(record)
    site = trial.annual.MAIN[2]
    signed = deepcopy(broken["sites"][site]["backends"]["signed"]["periods"])
    signed["annual"][0]["physical"]["GPP"] = 1.0
    broken["sites"][site]["backends"]["signed"]["periods"] = signed
    with pytest.raises(AssertionError):
        trial.annual_tables(tmp_path, broken, "forecast")


def table_fixture(annual_tables):
    prefix = dict(objective="candidate", seed=43)
    tables = {name: [] for name in trial.scores.TABLES}
    tables.update(annual_tables)
    states = {(r["backend"], r["site"]): r["status"] for r in annual_tables["annual_attempts"]}
    for backend in trial.annual.BACKENDS:
        for domain, sites, arms in (
            ("development", trial.paired.DEV, trial.pair.dev.ARMS),
            ("long", trial.paired.LONG, ("base",)),
        ):
            for site in sites:
                failure = site in (trial.pair.original.DEV_FAILURE, trial.pair.long.OLD_FAILURE)
                status = "physical_failed" if failure else states.get((backend, site), "ok")
                for arm in arms:
                    tables["attempts"].append(
                        dict(
                            **prefix,
                            backend=backend,
                            domain=domain,
                            site=site,
                            arm=arm,
                            status=status,
                            reason="synthetic",
                            last_clock=140160 if domain == "development" else 876000,
                        )
                    )
                if domain == "long" and status == "ok":
                    tables["annual"].extend(
                        dict(**prefix, backend=backend, site=site, year=y) for y in trial.annual.YEARS
                    )
        tables["overview"].append(dict(**prefix, backend=backend, development_n=7))
    for table, n in (("development", 16), ("endpoints", 20), ("work", 3), ("choices", 42), ("terms", 126)):
        tables[table] = [dict(**prefix) for _ in range(n)]
    return tables


def test_old_summary_survives_registry_addition_but_not_changed_model_or_table(tmp_path, monkeypatch):
    inputs = synthetic_fit(tmp_path, 20)
    reg = registry(monkeypatch, inputs)
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    current_registry = ["b" * 64]
    monkeypatch.setattr(trial, "registry_source", lambda: current_registry[0])
    source = trial.source_ids()
    records, digests = {}, {}
    paths = {k: trial.forecast_path(tmp_path, "candidate", 43, k) for k in trial.KINDS}
    for k in trial.KINDS:
        records[k], digests[k] = sealed_forecast(tmp_path, inputs, k, source, "a" * 64)
    proof, seals = trial.dependencies(paths, inputs[0], records, digests)

    record = annual_record()
    # Make the second failed station have one successful backend so this test opens no raw archives.
    record["sites"][trial.annual.MAIN[1]]["backends"]["signed"] = deepcopy(
        record["sites"][trial.annual.MAIN[2]]["backends"]["signed"]
    )
    tables = table_fixture(trial.annual_tables(paths["long"], record, digests["long"]))
    success = {
        k: sum(r["domain"] == domain and r["status"] == "ok" for r in tables["attempts"])
        for k, domain in (("validation", "development"), ("long", "long"))
    }
    trial.check_tables(tables, "candidate", 43, success)
    folder = trial.forecast_path(tmp_path, "candidate", 43, "summary")
    hashes = trial.seed_summary.scale.export(folder, {k: v for k, v in tables.items() if v})
    protocol = trial.pair.batch.protocol_digest()
    summary = dict(
        **trial.fit_fields("candidate", 43, inputs),
        kind="summary",
        runtime=inputs[1]["runtime"],
        source=source,
        registry_source="a" * 64,
        protocol=protocol,
        scoring_protocol=protocol,
        choice_protocol=trial.choice_protocol(),
        main=list(trial.annual.MAIN),
        development=list(trial.pair.original.DEVELOPMENT),
        proof=proof,
        seals=seals,
        successful=success,
        counts={k: len(v) for k, v in tables.items()},
    )
    write(folder / "run.json", summary)
    write(folder / "complete.json", dict(run=sha(folder / "run.json"), **hashes))

    loaded, evidence = trial.load_summary(tmp_path, "candidate", 43, inputs[1]["runtime"])
    assert len(loaded["annual_trajectories"]) == 768 and evidence["registry_source"] == "a" * 64
    assert evidence["trial_proof"] == inputs[4]
    current_registry[0] = "c" * 64
    assert trial.load_summary(tmp_path, "candidate", 43, inputs[1]["runtime"])[1] == evidence
    reg.accepted = lambda *args: (*inputs[:4], {"configuration": "changed"})
    with pytest.raises(ValueError, match="model proof"):
        trial.load_summary(tmp_path, "candidate", 43, inputs[1]["runtime"])
    reg.accepted = lambda *args: inputs
    path = folder / "annual_trajectories.tsv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed B5 table"):
        trial.load_summary(tmp_path, "candidate", 43, inputs[1]["runtime"])
