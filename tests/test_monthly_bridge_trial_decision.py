"""Synthetic paired main-station, development and legacy reference evidence."""

from copy import deepcopy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_trial_decision as decision
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def model_tables(model, seed, *, lost=False, support=5, flux_bad=False):
    prefix = dict(objective=model, seed=seed)
    before = model == "joint"
    pair, annual = decision.trial.pair, decision.annual
    tables = {k: [] for k in decision.trial.TABLES}
    results = {}
    for backend in decision.BACKENDS:
        for i, site in enumerate(annual.MAIN):
            physical = np.full((48, 6), 100.0, dtype=np.float64)
            sign = 1 if seed == 43 else -1
            errors = np.full_like(physical, 4.0 if before else 3.0)
            if not before:
                errors[:, 2:4] = 1.0 if i < support else 5.0
                if flux_bad:
                    errors[:, 0] = 6.0
            errors[:, 2:4] *= sign
            fail = lost and not before and seed == 43 and backend == "strict" and i == 0
            modeled = None if fail else physical + errors
            original = (
                None
                if fail
                else {
                    w: dict(
                        T=4.0 if before else 2.0,
                        components=dict.fromkeys(annual.OBS, 1.0),
                        stock_end_error={"AGB": errors[-1, 2], "BGB": errors[-1, 3]},
                    )
                    for w in annual.WINDOWS
                }
            )
            results[model, seed, backend, site] = dict(
                status="failed" if fail else "ok",
                reason="synthetic failure" if fail else None,
                modeled=modeled,
                physical=physical,
                original_scores=original,
                reference_sha="reference",
                daily_sha=None if fail else "daily",
                final_sha=None if fail else "final",
                attempt_sha="attempt",
                report="report",
                checkpoint="weight",
                parameters=[1.0, 2.0, 3.0, 4.0],
                training_years=24,
            )
        for site in decision.paired.DEV:
            fail = site == pair.original.DEV_FAILURE
            status = "physical_failed" if fail else "ok"
            tables["development"].append(
                dict(
                    **prefix,
                    backend=backend,
                    site=site,
                    status=status,
                    A=None if fail else 4.0,
                    B=None if fail else 4.0,
                    D=None if fail else 4.0 if before else 2.0,
                )
            )
            for target in pair.dev.ARMS:
                tables["attempts"].append(
                    dict(
                        **prefix,
                        backend=backend,
                        domain="development",
                        site=site,
                        arm=target,
                        status=status,
                        reason="physical failure" if fail else None,
                        last_clock=140160,
                    )
                )
                if not fail:
                    tables["choices"].append(
                        dict(
                            **prefix,
                            backend=backend,
                            site=site,
                            target=target,
                            physical=target,
                            own=target,
                            shared=target,
                            own_fit_delta=0.0,
                            own_future_delta=0.0,
                            shared_fit_delta=0.0,
                            shared_future_delta=0.0,
                        )
                    )
        for site in decision.paired.LONG:
            item = results.get((model, seed, backend, site))
            if site == pair.long.OLD_FAILURE:
                status = "physical_failed"
            else:
                status = item["status"] if item else "ok"
            good = status == "ok"
            end = item["modeled"][-1, 2:4] - item["physical"][-1, 2:4] if good and item else [0.0, 0.0]
            tables["endpoints"].append(
                dict(
                    **prefix,
                    backend=backend,
                    site=site,
                    status=status,
                    T=(4.0 if before else 2.0) if good else None,
                    AGB_error=end[0] if good else None,
                    BGB_error=end[1] if good else None,
                )
            )
            tables["attempts"].append(
                dict(
                    **prefix,
                    backend=backend,
                    domain="long",
                    site=site,
                    arm="base",
                    status=status,
                    reason=None if good else "synthetic",
                    last_clock=876000,
                )
            )
            if good:
                tables["annual"].extend(dict(**prefix, backend=backend, site=site, year=y) for y in annual.YEARS)
        tables["overview"].append(dict(**prefix, backend=backend, development_n=7))
    tables["work"] = [dict(**prefix, stage=k) for k in ("fit", "validation", "long")]
    tables["terms"] = [dict(**prefix) for _ in range(3 * len(tables["choices"]))]
    trajectories, intervals, original, attempts = annual.site_tables(results)
    for name, rows in zip(
        decision.trial.ANNUAL_TABLES, (trajectories, list(intervals.values()), original, attempts), strict=True
    ):
        tables[name] = [dict(objective=model, **r) for r in rows]
    return tables


def evidence(model, seed):
    years = dict.fromkeys(decision.MAIN, 24) | {f"short{i}": 6 for i in range(50)}
    return dict(
        fit=dict(network=decision.trial.pair.evaluator.network("m48", seed), step=232),
        training_windows=years,
        starting=dict(step=1450, report=f"old-{seed}"),
    )


def paired_fixture(**kwargs):
    return {
        (model, seed): model_tables(model, seed, **kwargs) for model in ("joint", "leaf") for seed in decision.SEEDS
    }


def row_for(rows, *, aggregation="seed", seed=43, backend="strict", variable="AGB", metric="mae"):
    return next(
        r
        for r in rows
        if (r["aggregation"], r["seed"], r["backend"], r["window"], r["variable"], r["metric"])
        == (aggregation, seed, backend, "future24", variable, metric)
    )


def test_annual_pair_uses_mean_absolute_seed_errors_and_leave_one_out():
    intervals = decision.annual_intervals(paired_fixture())
    pairs, sites = decision.annual_pairs(intervals, "leaf", "joint")
    main = row_for(pairs)
    assert main["n"] == 8 and main["improved"] == 5
    assert main["before_magnitude"] == 4 and main["after_magnitude"] == 2.5
    assert main["magnitude_change"] == -1.5 and main["loo_n"] == 8
    assert main["loo_min"] == pytest.approx(-13 / 7)
    assert main["loo_max"] == pytest.approx(-9 / 7)
    aggregate = row_for(pairs, aggregation="two_seed_site_mean", seed=None, metric="end_error")
    assert aggregate["before_mean"] == aggregate["after_mean"] == 0.0
    assert aggregate["before_magnitude"] == 4.0 and aggregate["after_magnitude"] == 2.5
    assert aggregate["magnitude_change"] == -1.5
    omitted = row_for([r for r in sites if r["site"] == decision.MAIN[0]])
    assert omitted["loo_common_n"] == 7 and omitted["leave_one_out_magnitude_change"] == pytest.approx(-9 / 7)


@pytest.mark.parametrize(
    "kwargs, biomass, flux",
    [
        ({}, True, True),
        ({"support": 4}, False, True),
        ({"flux_bad": True}, True, False),
        ({"lost": True}, False, False),
    ],
)
def test_full_comparison_preserves_b18_tables_and_b24b_gates(monkeypatch, tmp_path, kwargs, biomass, flux):
    tables = paired_fixture(**kwargs)
    monkeypatch.setattr(
        decision, "load_model", lambda root, model, seed, ident: (tables[model, seed], evidence(model, seed))
    )
    rows, saved = decision.collect(tmp_path, {}, "leaf", "joint")
    result = rows["eligibility"][0]
    assert len(saved) == 4
    assert result["biomass_eligible"] is biomass
    assert result["flux_eligible"] is flux
    assert result["development_eligible"]
    assert result["b24b_original_scope_eligible"] is (biomass and flux)
    assert len(rows["attempts"]) == 272 and len(rows["choices"]) == 96
    assert len(rows["decisions"]) == 64 and len(rows["original_gates"]) == 4
    if kwargs.get("lost"):
        pair = row_for(rows["annual_pairs"])
        assert pair["before_n"] == 8 and pair["after_n"] == pair["n"] == 7
        aggregate = row_for(rows["annual_pairs"], aggregation="two_seed_site_mean", seed=None)
        assert aggregate["n"] == 7 and aggregate["loo_n"] == 7
        lost = next(
            r
            for r in rows["annual_pair_sites"]
            if r["aggregation"] == "two_seed_site_mean" and r["backend"] == "strict" and r["site"] == decision.MAIN[0]
        )
        assert lost["after_seed_n"] == 1 and lost["before_seed_n"] == 2
        assert lost["magnitude_change"] is None and lost["leave_one_out_magnitude_change"] is None
        assert result["biomass_signed_both_seeds"]


def test_physical_target_and_initialization_are_checked():
    tables = paired_fixture()
    tables["leaf", 43]["annual_trajectories"][0]["AGB_physical"] += 1.0
    with pytest.raises(ValueError, match="physical target"):
        decision.annual_intervals(tables)
    proof = {f"{m}/{s}": evidence(m, s) for m in ("leaf", "joint") for s in decision.SEEDS}
    proof["leaf/43"]["starting"]["report"] = "changed"
    with pytest.raises(ValueError, match="initialization"):
        decision.check_models(proof, "leaf", "joint")
    proof["expand/43"], proof["expand/71"] = proof.pop("joint/43"), proof.pop("joint/71")
    decision.check_models(proof, "leaf", "expand")


@pytest.mark.parametrize("name", decision.LEGACY)
def test_existing_reference_dispatches_to_its_original_receipt(tmp_path, monkeypatch, name):
    seed = 43
    fit = tmp_path / "fit"
    fit.mkdir()
    write(fit / "run.json", {"fit": "placeholder"})
    write(fit / "complete.json", {"run": sha(fit / "run.json")})
    ck = dict(report=sha(fit / "run.json"), step=1450 if name != "joint" else 232, weights="w")
    windows = evidence(name, seed)["training_windows"]
    meta = dict(contract=dict(years=windows))
    monkeypatch.setattr(decision.registry, "accepted", lambda *args: (fit, meta, set(windows), ck, {"model": name}))
    pair = decision.trial.pair
    if name == "historical":
        folder = pair.original.historical_path(tmp_path, "long", seed)
    elif name == "joint":
        folder = tmp_path / pair.BASE / "assess" / "joint" / str(seed) / "long"
    else:
        folder = decision.expand.assess.forecast_path(tmp_path, "long", seed)
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(seed=seed, kind="long", fit=ck, training_windows=windows)
    write(folder / "run.json", record)
    digest = sha(folder / "run.json")
    write(folder / "complete.json", {"run": digest})
    info = dict(fit=ck, proof={str(fit): ck["report"], str(folder): digest}, successful={"validation": 0, "long": 0})
    called = []

    def old_loader(*args):
        called.append(args)
        return {}, deepcopy(info)

    monkeypatch.setattr(decision.comparison, "historical", old_loader)
    monkeypatch.setattr(decision.joint, "load_summary", old_loader)
    monkeypatch.setattr(decision.expand, "load_summary", old_loader)

    def annual_tables(path, report, digest):
        assert path == folder and report["objective"] == name
        return {"annual": []}

    monkeypatch.setattr(decision.trial, "annual_tables", annual_tables)
    monkeypatch.setattr(decision.trial, "check_tables", lambda *args: None)
    tables, loaded = decision.load_model(tmp_path, name, seed, {})
    assert tables == {"annual": []} and loaded["trial_proof"] == {"model": name}
    assert len(called) == 1
    if name == "joint":
        assert called[0][1] == folder.parent / "summary"
    else:
        assert called[0][1] == seed
    assert loaded["seals"][str(folder)] == sha(folder / "complete.json")


def test_pair_output_namespaces_and_nonleaf_decision(tmp_path):
    a = decision.summary_path(tmp_path, "leaf_pair", "leaf")
    b = decision.summary_path(tmp_path, "leaf_pair", "joint")
    assert a == tmp_path / decision.trial.BASE / "leaf_pair" / "decision" / "leaf" and a != b
    for name, baseline in (("leaf", "leaf"), ("../leaf", "joint")):
        with pytest.raises(ValueError):
            decision.summary_path(tmp_path, name, baseline)
    gates = [
        dict(seed=s, backend=b, biomass_eligible=True, flux_eligible=True, development_eligible=True)
        for s in decision.SEEDS
        for b in decision.BACKENDS
    ]
    result = decision.eligibility(gates, "new", "expand")
    assert result["biomass_eligible"] and result["b24b_original_scope_eligible"] is None
