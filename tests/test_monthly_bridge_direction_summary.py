"""B18 synthetic two-reference comparison and physical consequence gates."""

import pytest

from research.monthly_coarse_graining import bridge_direction_summary as summary

pair = summary.assess.pair
DEV = (*pair.original.DEVELOPMENT, pair.original.DEV_FAILURE)


def model_tables(label, seed, missing=None, wrong_move=None):
    score = {"historical": 3.0, "joint": 2.0, "rotate": 1.0}[label]
    rows = {k: [] for k in summary.read.TABLES}
    for backend in summary.BACKENDS:
        prefix = dict(objective=label, seed=seed, backend=backend)
        for site in DEV:
            status = (
                "physical_failed"
                if site == pair.original.DEV_FAILURE
                else "failed"
                if (backend, site) == missing
                else "ok"
            )
            value = score if status == "ok" else None
            rows["development"].append(dict(**prefix, site=site, status=status, A=value, B=value, D=value))
            for arm in pair.dev.ARMS:
                rows["attempts"].append(
                    dict(
                        **prefix,
                        domain="development",
                        site=site,
                        arm=arm,
                        status=status,
                        reason=None if value is not None else "synthetic",
                        last_clock=140160,
                    )
                )
                if status == "ok":
                    move = pair.dev.ARMS[1] if arm == "base" and (backend, site) == wrong_move else arm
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
        for site in pair.long.SITES:
            status = (
                "physical_failed" if site == pair.long.OLD_FAILURE else "failed" if (backend, site) == missing else "ok"
            )
            value = score if status == "ok" else None
            rows["endpoints"].append(
                dict(
                    **prefix,
                    site=site,
                    status=status,
                    role="main" if site in pair.long.MAIN else "other",
                    T=value,
                    AGB_error=-value if value is not None else None,
                    BGB_error=value,
                )
            )
            rows["attempts"].append(
                dict(
                    **prefix,
                    domain="long",
                    site=site,
                    arm="base",
                    status=status,
                    reason=None if value is not None else "synthetic",
                    last_clock=876000,
                )
            )
    rows["work"] = [dict(objective=label, seed=seed, stage=k) for k in ("fit", *summary.assess.KINDS)]
    return rows


def evidence(label, seed):
    old = dict(report=f"old-{seed}", weights=f"weights-{seed}", step=1450, network=pair.evaluator.network("m48", seed))
    joint = dict(old, report=f"joint-{seed}", weights=f"joint-{seed}", step=232)
    start = dict(old, folder=f"old-folder-{seed}")
    if label == "historical":
        return dict(fit=old)
    if label == "joint":
        return dict(fit=joint, starting=start)
    return dict(
        fit=dict(joint, report=f"rotate-{seed}", weights=f"rotate-{seed}"),
        starting=start,
        joint_fit=joint,
        training_windows={"s": 6},
        rotation=dict(joint=joint["report"], selection="selection", teacher="teacher", rotated_sites=["s"]),
    )


def synthetic(monkeypatch, missing=None, wrong_move=None):
    monkeypatch.setattr(
        summary.comparison,
        "historical",
        lambda _, seed, __: (model_tables("historical", seed), evidence("historical", seed)),
    )
    monkeypatch.setattr(
        summary, "joint_summary", lambda _, seed, __: (model_tables("joint", seed), evidence("joint", seed))
    )

    def rotate(_, seed, __):
        return model_tables(
            "rotate", seed, missing if seed == 71 else None, wrong_move if seed == 43 else None
        ), evidence("rotate", seed)

    monkeypatch.setattr(summary.read, "load_summary", rotate)


def test_ordinary_forecast_candidate_requires_both_references_and_preserves_failed_seed(tmp_path, monkeypatch):
    lost = pair.long.MAIN[0]
    synthetic(monkeypatch, missing=("strict", lost))
    rows, inputs = summary.collect(tmp_path, {})
    assert len(inputs) == 6
    assert len(rows["attempts"]) == 408 and len(rows["choices"]) == 192 and len(rows["gates"]) == 8
    assert len(rows["sites"]) == 540
    assert set(r["reference"] for r in rows["eligibility"]) == {"historical", "joint"}
    assert all(not r["strict_both_seeds"] and r["signed_both_seeds"] for r in rows["eligibility"])
    assert not rows["candidate"][0]["forecast_eligible"]
    assert {r["band"] for r in rows["decisions"]} == {"163", "321", "other5", "all7"}
    assert {r["site"] for r in rows["attempts"] if r["status"] == "physical_failed"} == {
        pair.original.DEV_FAILURE,
        pair.long.OLD_FAILURE,
    }
    assert any(r["site"] == pair.long.EXTRA for r in rows["endpoints"])
    item = next(
        r
        for r in rows["sites"]
        if (r["reference"], r["backend"], r["aggregation"], r["site"], r["metric"])
        == ("joint", "strict", "two_seed_site_mean", lost, "T")
    )
    assert item["status"] == "reference_only" and item["after_seed_count"] == 1


def test_original_fit_improvement_does_not_override_wrong_base_move(tmp_path, monkeypatch):
    synthetic(monkeypatch, wrong_move=("strict", "321.0-075.0"))
    rows, _ = summary.collect(tmp_path, {})
    gate = next(r for r in rows["gates"] if (r["reference"], r["seed"], r["backend"]) == ("joint", 43, "strict"))
    assert gate["dev_eligible"] and gate["time_eligible"] and gate["endpoints_eligible"]
    assert gate["base_after_wrong_move"] == 1 and not gate["base_move_eligible"]
    assert not rows["candidate"][0]["forecast_eligible"]
    with pytest.raises(ValueError, match="grid"):
        summary.eligibility(rows["gates"][:-1])


def test_both_comparators_and_signed_support_are_required():
    gates = [
        dict(
            objective="rotate",
            reference=ref,
            seed=seed,
            backend=backend,
            full_eligible=not (ref == "joint" and seed == 71 and backend == "signed"),
        )
        for ref in summary.REFERENCES
        for seed in summary.SEEDS
        for backend in summary.BACKENDS
    ]
    rows, decision = summary.eligibility(gates)
    assert len(rows) == 2
    assert decision == dict(objective="rotate", vs_historical=True, vs_joint=False, forecast_eligible=False)
