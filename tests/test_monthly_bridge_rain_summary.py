"""B20 synthetic nine contrasts, strict/signed denominators and physical decisions."""

import pytest

from research.monthly_coarse_graining import bridge_rain_summary as summary

pair = summary.assess.pair
DEV = (*pair.original.DEVELOPMENT, pair.original.DEV_FAILURE)


def model_tables(label, seed, missing=None, wrong_base=None):
    score = {"historical": 4.0, "joint": 3.0, "today": 2.0, "weather": 1.0, "living": 0.5}[label]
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
                    move = pair.dev.ARMS[1] if arm == "base" and (backend, site) == wrong_base else arm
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


def test_nine_contrasts_keep_failed_sites_and_wrong_base_moves():
    site = pair.long.MAIN[0]
    tables = {
        (label, seed): model_tables(
            label,
            seed,
            missing=("strict", site) if (label, seed) == ("living", 71) else None,
            wrong_base=("strict", "321.0-075.0") if (label, seed) == ("weather", 43) else None,
        )
        for label in summary.MODELS
        for seed in summary.SEEDS
    }
    rows = summary.comparison_rows(tables)
    assert len(rows["attempts"]) == 680 and len(rows["choices"]) == 864 and len(rows["gates"]) == 36
    assert len(rows["sites"]) == 2430 and len(rows["decisions"]) == 576
    eligibility = {(r["objective"], r["reference"]): r for r in rows["eligibility"]}
    assert set(eligibility) == set(summary.COMPARISONS)
    assert eligibility["today", "historical"]["full_eligible"] and eligibility["today", "joint"]["full_eligible"]
    assert eligibility["living", "weather"]["signed_both_seeds"]
    assert not eligibility["living", "weather"]["strict_both_seeds"]
    gate = next(
        r
        for r in rows["gates"]
        if (r["objective"], r["reference"], r["seed"], r["backend"]) == ("weather", "joint", 43, "strict")
    )
    assert gate["dev_eligible"] and gate["time_eligible"] and gate["endpoints_eligible"]
    assert gate["base_after_wrong_move"] == 1 and not gate["base_move_eligible"]
    assert [r["objective"] for r in rows["candidates"]] == list(summary.PRIORITY)
    assert [r["forecast_eligible"] for r in rows["candidates"]] == [False, False, True]
    assert {r["band"] for r in rows["decisions"]} == {"163", "321", "other5", "all7"}
    assert {r["site"] for r in rows["attempts"] if r["status"] == "physical_failed"} == {
        pair.original.DEV_FAILURE,
        pair.long.OLD_FAILURE,
    }
    assert any(r["site"] == pair.long.EXTRA for r in rows["endpoints"])
    row = next(
        r
        for r in rows["sites"]
        if (r["objective"], r["reference"], r["backend"], r["aggregation"], r["site"], r["metric"])
        == ("living", "weather", "strict", "two_seed_site_mean", site, "T")
    )
    assert row["status"] == "reference_only" and row["after_seed_count"] == 1


def test_nested_contrast_is_diagnostic_to_both_required_references():
    gates = [
        dict(objective=a, reference=b, seed=s, backend=backend, full_eligible=(a, b) not in summary.NESTED)
        for a, b in summary.COMPARISONS
        for s in summary.SEEDS
        for backend in summary.BACKENDS
    ]
    rows, candidates = summary.eligibility(gates)
    assert len(rows) == 9
    assert all(r["forecast_eligible"] for r in candidates)
    assert candidates[0]["vs_today"] is False and candidates[0]["vs_weather"] is False
    with pytest.raises(ValueError, match="grid"):
        summary.eligibility(gates[:-1])


def test_comparators_must_use_same_starting_weights_and_matching_mode():
    seed = 43
    old = dict(report="old", weights="old", step=1450, network=pair.evaluator.network("m48", seed))
    joint = dict(old, report="joint", weights="joint", step=232)
    start = dict(old, folder="old-fit")
    inputs = {
        f"historical/{seed}": dict(fit=old),
        f"joint/{seed}": dict(fit=joint, starting=start),
        **{
            f"{mode}/{seed}": dict(
                fit=dict(report=mode, weights=mode, step=232, network=summary.assess.network(mode, seed)),
                joint_fit=joint,
                starting=start,
                training_windows={"s": 6},
            )
            for mode in summary.assess.MODES
        },
    }
    summary.check_pairing(inputs, seed)
    inputs[f"living/{seed}"]["fit"]["network"] = summary.assess.network("weather", seed)
    with pytest.raises(ValueError):
        summary.check_pairing(inputs, seed)
