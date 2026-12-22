"""Synthetic B17 five contrasts, failures, physical choices and two-seed gates."""

import pytest

from research.monthly_coarse_graining import bridge_lag_summary as summary

assess = summary.assess
DEV = (*assess.original.DEVELOPMENT, assess.original.DEV_FAILURE)


def model_tables(label, seed, fail=None, wrong_base=None):
    score = {"historical": 3.0, "joint": 2.0, "water": 1.0, "canopy": 0.5}[label]
    rows = {k: [] for k in summary.read.TABLES}
    for backend in summary.BACKENDS:
        prefix = dict(objective=label, seed=seed, backend=backend)
        for site in DEV:
            status = (
                "physical_failed"
                if site == assess.original.DEV_FAILURE
                else "failed"
                if (backend, site) == fail
                else "ok"
            )
            value = score if status == "ok" else None
            rows["development"].append(dict(**prefix, site=site, status=status, A=value, B=value, D=value))
            for arm in assess.dev.ARMS:
                rows["attempts"].append(
                    dict(
                        **prefix,
                        site=site,
                        domain="development",
                        arm=arm,
                        status=status,
                        reason=None if status == "ok" else "synthetic",
                        last_clock=140160,
                    )
                )
                if status == "ok":
                    move = assess.dev.ARMS[1] if arm == "base" and (backend, site) == wrong_base else arm
                    rows["choices"].append(
                        dict(
                            **prefix,
                            site=site,
                            target=arm,
                            physical=arm,
                            own=move,
                            shared=arm,
                            own_fit_delta=1.0 if move != arm else 0.0,
                            own_future_delta=2.0 if move != arm else 0.0,
                            shared_fit_delta=0.0,
                            shared_future_delta=0.0,
                        )
                    )
        for site in assess.long.SITES:
            status = (
                "physical_failed" if site == assess.long.OLD_FAILURE else "failed" if (backend, site) == fail else "ok"
            )
            value = score if status == "ok" else None
            rows["endpoints"].append(
                dict(
                    **prefix,
                    site=site,
                    status=status,
                    role="main" if site in assess.long.MAIN else "other",
                    T=value,
                    AGB_error=-value if value is not None else None,
                    BGB_error=value,
                )
            )
            rows["attempts"].append(
                dict(
                    **prefix,
                    site=site,
                    domain="long",
                    arm="base",
                    status=status,
                    reason=None if status == "ok" else "synthetic",
                    last_clock=876000,
                )
            )
    rows["work"] = [dict(objective=label, seed=seed, stage=k) for k in ("fit", *assess.KINDS)]
    return rows


def fit_evidence(label, seed):
    old = dict(
        report=f"old-{seed}", weights=f"old-weights-{seed}", step=1450, network=assess.evaluator.network("m48", seed)
    )
    joint = dict(old, report=f"joint-{seed}", weights=f"joint-weights-{seed}", step=232)
    start = dict(old, folder=f"old-folder-{seed}")
    if label == "historical":
        return dict(fit=old)
    if label == "joint":
        return dict(fit=joint, starting=start)
    return dict(
        fit=dict(report=f"{label}-{seed}", weights=f"{label}-{seed}", step=232, network=assess.network(label, seed)),
        starting=start,
        joint_fit=joint,
        training_windows={"s": 6},
    )


def bind_models(monkeypatch, failure=None, wrong_move=None):
    def synthetic(label, seed):
        fail = failure[2:] if failure and (label, seed) == failure[:2] else None
        wrong = wrong_move[2:] if wrong_move and (label, seed) == wrong_move[:2] else None
        return model_tables(label, seed, fail, wrong), fit_evidence(label, seed)

    monkeypatch.setattr(summary.comparison, "historical", lambda _, seed, __: synthetic("historical", seed))
    monkeypatch.setattr(summary, "joint_summary", lambda _, seed, __: synthetic("joint", seed))
    monkeypatch.setattr(summary.read, "load_summary", lambda _, mode, seed, __: synthetic(mode, seed))


def test_five_comparisons_keep_all_planned_slots_and_missing_seed(monkeypatch, tmp_path):
    lost = "163.0-101.0"
    bind_models(monkeypatch, failure=("canopy", 71, "strict", lost))
    rows, evidence = summary.collect(tmp_path, {})
    assert len(evidence) == 8 and len(rows["attempts"]) == 544 and len(rows["sites"]) == 1350
    assert len(rows["choices"]) == 480 and len(rows["gates"]) == 20
    eligibility = {(r["objective"], r["reference"]): r for r in rows["eligibility"]}
    assert eligibility["water", "historical"]["full_eligible"]
    assert eligibility["water", "joint"]["full_eligible"]
    assert not eligibility["canopy", "water"]["strict_both_seeds"]
    assert eligibility["canopy", "water"]["signed_both_seeds"]
    candidates = {r["objective"]: r for r in rows["candidates"]}
    assert candidates["water"]["forecast_eligible"] and not candidates["canopy"]["forecast_eligible"]
    assert set(r["band"] for r in rows["decisions"]) == {"163", "321", "other5", "all7"}
    physical = {r["site"] for r in rows["attempts"] if r["status"] == "physical_failed"}
    assert physical == {assess.original.DEV_FAILURE, assess.long.OLD_FAILURE}
    assert any(r["site"] == assess.long.EXTRA for r in rows["endpoints"])
    item = next(
        r
        for r in rows["sites"]
        if (r["objective"], r["reference"], r["backend"], r["aggregation"], r["site"], r["metric"])
        == ("canopy", "water", "strict", "two_seed_site_mean", lost, "D")
    )
    assert item["status"] == "reference_only" and item["after_seed_count"] == 1


def test_lower_errors_do_not_override_an_increased_wrong_base_move(monkeypatch, tmp_path):
    bind_models(monkeypatch, wrong_move=("water", 43, "strict", "321.0-075.0"))
    rows, _ = summary.collect(tmp_path, {})
    gate = next(
        r
        for r in rows["gates"]
        if (r["objective"], r["reference"], r["seed"], r["backend"]) == ("water", "joint", 43, "strict")
    )
    assert gate["dev_eligible"] and gate["time_eligible"] and gate["endpoints_eligible"]
    assert gate["base_after_wrong_move"] == 1 and not gate["base_move_eligible"] and not gate["full_eligible"]
    assert not next(r for r in rows["candidates"] if r["objective"] == "water")["forecast_eligible"]
    with pytest.raises(ValueError, match="grid"):
        summary.eligibility(rows["gates"][:-1])


def test_canopy_water_contrast_is_reported_alongside_two_required_references():
    gates = [
        dict(objective=a, reference=b, seed=s, backend=backend, full_eligible=(a, b) != ("canopy", "water"))
        for a, b in summary.COMPARISONS
        for s in summary.SEEDS
        for backend in summary.BACKENDS
    ]
    pairs, candidates = summary.eligibility(gates)
    assert len(pairs) == 5
    assert next(r for r in candidates if r["objective"] == "canopy") == dict(
        objective="canopy", vs_historical=True, vs_joint=True, vs_water=False, forecast_eligible=True
    )
