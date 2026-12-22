"""B23 synthetic assessment, annual and development gates."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_enrich_assess as assess
from research.monthly_coarse_graining import bridge_enrich_summary as summary


def training(seed):
    sites = [*assess.pair.long.MAIN, *(f"synthetic{i}" for i in range(50))]
    network = assess.pair.evaluator.network("m48", seed)
    joint = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        objective="joint",
        network=network,
        parameters=34512,
        completed=232,
        control=False,
        physics=assess.pair.long.long_panel.PHYSICS,
        arms=list(assess.pair.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sites]),
        starting=dict(step=1450, report="old", weights="weights", folder="old-fit", network=network),
        initial=dict(sha="weights", optimizer_sha="adam"),
        rate=0.0001,
        epochs=4,
        batch=5,
        runtime={"backend": "cpu"},
        contract=dict(
            protocol=assess.pair.PLAN_SHA,
            seed=seed,
            updates=232,
            normalization_years=6,
            total_years=9840,
            coefficients=[1, 1],
            inputs="same",
            catalog="same",
            years={s: 24 if s in assess.pair.long.MAIN else 6 for s in sites},
            epochs=4,
            batch=5,
            rate=0.0001,
            schedule="a" * 64,
        ),
    )
    enrich = deepcopy(joint)
    enrich["rotation"] = "enrich"
    enrich["contract"].update(
        protocol=assess.PROTOCOL,
        rotation="enrich",
        original_schedule=joint["contract"]["schedule"],
        schedule=joint["contract"]["schedule"],
        selection="c" * 64,
        teacher="d" * 64,
        joint="e" * 64,
        verification="f" * 64,
        exposure="1" * 64,
        joint_protocol=joint["contract"]["protocol"],
        rotated_sites=[f"synthetic{i}" for i in range(38)],
    )
    return enrich, joint


@pytest.mark.parametrize("seed", assess.SEEDS)
def test_enrichment_preserves_recipe_and_original_schedule(seed):
    enrich, joint = training(seed)
    for kind in assess.KINDS:
        assert len(assess.training_sites(enrich, joint, seed, kind)) == 58
    for key, value in (
        ("original_schedule", "f" * 64),
        ("schedule", "f" * 64),
        ("verification", "bad"),
        ("exposure", "bad"),
        ("joint_protocol", "wrong"),
        ("total_years", 9841),
        ("rotated_sites", [assess.pair.long.MAIN[0]]),
        ("rotated_sites", ["synthetic0", "synthetic0"]),
        ("rotated_sites", [f"synthetic{i}" for i in range(39)]),
        ("teacher", "bad"),
    ):
        with pytest.raises(ValueError):
            assess.training_sites(dict(enrich, contract=enrich["contract"] | {key: value}), joint, seed, "long")
    for changed in (dict(initial={}), dict(network=dict(seed=seed, width=24, memory=96)), dict(completed=231)):
        with pytest.raises(ValueError):
            assess.training_sites(enrich | changed, joint, seed, "validation")


def test_receipt_reuses_ordinary_fingerprints_and_proves_rotation(tmp_path):
    seed = 43
    enrich, joint = training(seed)
    path = assess.fit_path(tmp_path, seed)
    assert path == tmp_path / assess.BASE / "fit/43"
    assert assess.forecast_path(tmp_path, seed, "long") == tmp_path / assess.ASSESS / "43/long"
    with pytest.raises(ValueError):
        assess.forecast_path(tmp_path, seed, "independent")
    ck = dict(report="enrich", weights="enrich-weights", step=232, network=enrich["network"])
    joint_ck = dict(report="e" * 64, weights="joint-weights", step=232, network=joint["network"])
    inputs = (path, enrich, set(), ck, joint_ck)
    ident = enrich["runtime"]
    ids = dict(physics=enrich["physics"], backend="cpu", precision="float64")
    source = {"mock": "digest"}
    record = assess.assessment_record(SimpleNamespace(seed=seed, kind="validation"), ident, ids, source, inputs)
    record["status"] = "complete"
    assert record["objective"] == "enrich" and record["fit_objective"] == "joint"
    assert record["candidate"] == assess.pair.evaluator.fingerprints(ck, enrich["physics"])["candidate"]
    seal = assess.pair.capacity.seal(record, "digest")
    assess.verify_receipt(record, "digest", seal, inputs, ident, source)
    for change in (
        {"rotation": record["rotation"] | {"teacher": "changed"}},
        {"joint_fit": ck},
        {"candidate": record["signed_candidate"]},
        {"training_windows": {}},
        {"objective": "joint"},
    ):
        with pytest.raises(ValueError):
            assess.verify_receipt(record | change, "digest", seal, inputs, ident, source)


def annual_intervals(*, bad_support=False, bad_endpoint=False, bad_flux=False, missing_strict=False):
    intervals = {}
    for model in summary.MODELS:
        for seed in summary.SEEDS:
            for backend in summary.BACKENDS:
                for i, site in enumerate(summary.annual.MAIN):
                    physical = np.zeros((48, 6), dtype=np.float64)
                    modeled = np.full_like(physical, 4.0)
                    if model == "enrich":
                        improved_sites = 4 if bad_support else 5
                        modeled[:, 2:4] = 1.0 if i < improved_sites else 5.0
                        # Large errors in the training interval may not alter the future24 gate.
                        modeled[:24, :] = 50.0
                        if bad_endpoint:
                            modeled[-1, 2] = 15.0
                        if bad_flux:
                            modeled[24:, 0] = 5.0
                        if missing_strict and backend == "strict" and i == 0:
                            modeled = None
                    for window in summary.annual.WINDOWS:
                        errors = summary.annual.period_errors(physical, modeled, window)
                        for j, channel in enumerate(summary.annual.OBS):
                            intervals[model, seed, backend, site, window, channel] = dict(
                                status="ok" if modeled is not None else "failed",
                                **{k: v[j] for k, v in errors.items()},
                            )
    return intervals


@pytest.mark.parametrize(
    "kwargs, failed",
    [
        ({}, None),
        ({"bad_support": True}, "AGB_mae_eligible"),
        ({"bad_endpoint": True}, "AGB_end_eligible"),
        ({"bad_flux": True}, "GPP_mae_eligible"),
        ({"missing_strict": True}, "BGB_mae_eligible"),
    ],
)
def test_b23_long_criteria_are_future_annual_not_t(kwargs, failed):
    pairs, _ = summary.annual.paired_statistics(annual_intervals(**kwargs), (("enrich", "joint"),))
    gate = summary.long_gate(pairs, "joint", 43, "strict")
    assert gate["long_eligible"] is (failed is None)
    if failed:
        assert not gate[failed]
    if kwargs.get("missing_strict"):
        assert gate["AGB_mae_n"] == 7
        assert summary.long_gate(pairs, "joint", 43, "signed")["long_eligible"]


def development_results():
    sites = assess.pair.original.DEVELOPMENT
    before = {m: {s: 4.0 for s in sites} for m in ("A", "B", "D")}
    after = deepcopy(before)
    for i, site in enumerate(sites):
        after["D"][site] = 1.0 if i < 4 else 5.0
    decisions = [
        dict(band="all7", method="own", truth="base", common=7, before_wrong_move=2, after_wrong_move=1),
        dict(band="all7", method="own", truth="changed", common=14, before_correct=8, after_correct=8),
    ]
    return before, after, decisions


def test_development_gate_counts_true_changed_choices_and_missing_rows():
    before, after, decisions = development_results()
    assert summary.development_gate(before, after, decisions)["development_eligible"]
    decisions[1]["after_correct"] = 7
    result = summary.development_gate(before, after, decisions)
    assert not result["changed_hit_eligible"] and not result["development_eligible"]
    decisions[1]["after_correct"] = 8
    site = assess.pair.original.DEVELOPMENT[0]
    after["A"][site] = 6.0
    assert not summary.development_gate(before, after, decisions)["A_eligible"]
    del after["A"][site]
    assert not summary.development_gate(before, after, decisions)["development_eligible"]
    before, after, decisions = development_results()
    decisions[0]["after_wrong_move"] = 3
    assert not summary.development_gate(before, after, decisions)["base_move_eligible"]
    before, after, decisions = development_results()
    after["D"][site] = 5.0
    result = summary.development_gate(before, after, decisions)
    assert result["D_change"] < 0 and result["D_improved"] == 3 and not result["D_eligible"]


def test_stable_assessment_requires_joint_and_both_seeds_and_entries():
    gates = [
        dict(
            objective="enrich",
            reference=ref,
            seed=seed,
            backend=backend,
            long_eligible=ref == "joint",
            development_eligible=True,
        )
        for ref in summary.REFERENCES
        for seed in summary.SEEDS
        for backend in summary.BACKENDS
    ]
    _, decision = summary.eligibility(gates)
    assert decision["forecast_eligible"] and not decision["vs_historical"]
    gates[-1]["long_eligible"] = False
    _, decision = summary.eligibility(gates)
    assert decision["development_eligible"] and not decision["forecast_eligible"]
    with pytest.raises(ValueError, match="gate grid"):
        summary.eligibility(gates[:-1])


def test_annual_arrays_reject_missing_or_duplicated_year():
    rows = [
        dict(
            year=str(year),
            **{f"{name}_{kind}": "1.5" for name in summary.annual.OBS for kind in ("physical", "predicted")},
        )
        for year in summary.annual.YEARS
    ]
    a, b = summary.annual_arrays(list(reversed(rows)))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (48, 6)
    with pytest.raises(ValueError, match="annual clock"):
        summary.annual_arrays(rows[:-1])
    with pytest.raises(ValueError, match="annual clock"):
        summary.annual_arrays(rows[:-1] + rows[:1])


def test_annual_collection_binds_same_site_failure_and_receipts(tmp_path, monkeypatch):
    from research.monthly_coarse_graining.compact_audit import sha
    from research.monthly_coarse_graining.fit_horizon import write

    def folder(root, model, seed):
        return root / model / str(seed)

    monkeypatch.setattr(summary, "long_path", folder)
    tables, evidence = {}, {}
    lost = summary.annual.MAIN[0]
    physical = dict.fromkeys(summary.annual.OBS, 1.0)
    predicted = dict.fromkeys(summary.annual.OBS, 2.0)
    scores = dict(
        annual=[dict(physical=physical, predicted=predicted) for _ in summary.annual.YEARS],
        **{
            w: dict(
                T=5.0,
                components=dict.fromkeys(summary.annual.OBS, 1.0),
                stock_end_error={"AGB": 1.0, "BGB": 1.0},
            )
            for w in summary.annual.WINDOWS
        },
    )
    for model in summary.MODELS:
        for seed in summary.SEEDS:
            path = folder(tmp_path, model, seed)
            path.mkdir(parents=True)
            rows, sites = [], {}
            for site in assess.pair.long.SITES:
                if site not in summary.annual.MAIN:
                    sites[site] = {}
                    continue
                attempts = {}
                for backend in summary.BACKENDS:
                    failed = (model, seed, backend, site) == ("enrich", 43, "strict", lost)
                    attempts[backend] = (
                        dict(status="failed", reason="synthetic", attempt_receipt="attempt")
                        if failed
                        else dict(status="ok", attempt_receipt="attempt", daily="daily", final="final", periods=scores)
                    )
                    if not failed:
                        rows.extend(
                            dict(
                                site=site,
                                role="main",
                                backend=backend,
                                year=year,
                                **{
                                    f"{name}_{kind}": vals[name]
                                    for kind, vals in (("physical", physical), ("predicted", predicted))
                                    for name in summary.annual.OBS
                                },
                            )
                            for year in summary.annual.YEARS
                        )
                sites[site] = dict(
                    role="main",
                    status="ok" if all(a["status"] == "ok" for a in attempts.values()) else "model_failed",
                    physical={"key": site},
                    parameters=[1.0, 2.0, 3.0, 4.0],
                    reference="reference",
                    backends=attempts,
                )
            ck = {"weights": f"{model}/{seed}/weights"}
            record = dict(
                fit=ck,
                seed=seed,
                kind="long",
                sites=sites,
                physical={"manifest": "frozen"},
                training_windows=dict.fromkeys(summary.annual.MAIN, 24),
            )
            write(path / "run.json", record)
            digest = sha(path / "run.json")
            write(path / "complete.json", {"run": digest})
            tables[model, seed] = {"annual": rows}
            evidence[f"{model}/{seed}"] = dict(fit=ck, proof={str(path): digest})
    results, receipts = summary.annual_results(tmp_path, tables, evidence)
    failed = results["enrich", 43, "strict", lost]
    assert failed["status"] == "failed" and failed["modeled"] is None
    assert failed["reason"] == "synthetic"
    np.testing.assert_array_equal(failed["physical"], np.ones((48, 6)))
    assert len(receipts) == 6
    rows, _, _, _ = summary.annual.site_tables(results)
    assert len(rows) == 6 * 2 * 8 * 48
    missing = [r for r in rows if r["status"] == "failed"]
    assert len(missing) == 48 and all(r["BGB_predicted"] is None and r["BGB_physical"] == 1.0 for r in missing)
    tables["joint", 43]["annual"][0]["AGB_physical"] = 9.0
    with pytest.raises(AssertionError):
        summary.annual_results(tmp_path, tables, evidence)
