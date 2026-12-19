import json

import pytest

from research.monthly_coarse_graining.live_response import (
    read_delivery,
    scaled_deck,
    summarize_metric,
    verify_response_batch,
    verify_scaled_metadata,
)
from research.monthly_coarse_graining.live_summary import hash_file


def series(values, metric="GPP"):
    return [{metric: v} for v in values]


def test_own_baseline_response_and_zero_switches():
    r = {100: series([0, 2, 0, 3]), 90: series([0, 1, 0, 4]), 110: series([3, 2, 0, 4])}
    a = {100: series([1, 2, 0, 5]), 90: series([0, 1, 2, 6]), 110: series([1, 4, 0, 6])}
    out = summarize_metric(r, a, "GPP", slice(0, 4))
    assert out["ref_change_90"] == 0
    assert out["alt_change_90"] == 1
    assert out["response_gap_90"] == 1
    assert out["relative_response_gap_90"] is None
    assert out["daily_response_abs_sum_90"] == 3
    assert out["zero_switch_mismatch_days_90"] == 2
    assert out["alt_90_zero_to_nonzero_days"] == 1
    assert out["alt_90_nonzero_to_zero_days"] == 1
    assert out["ref_change_110"] == 4
    assert out["alt_change_110"] == 3
    assert out["response_gap_110"] == -1
    assert out["relative_response_gap_110"] == -0.25
    assert out["ref_amplitude_110_minus_90"] == 4
    assert out["alt_amplitude_110_minus_90"] == 2
    assert out["response_gap_amplitude"] == -2
    assert out["relative_response_gap_amplitude"] == -0.5


def test_stock_uses_end_and_partial_failures_remain_readable():
    r = {100: series([100, 101], "AGB"), 90: series([99, 100], "AGB"), 110: series([103, 105], "AGB")}
    a = {100: series([100, 101], "AGB"), 90: None, 110: series([104, 104], "AGB")}
    out = summarize_metric(r, a, "AGB", slice(0, 2))
    assert out["ref_100"] == 101
    assert out["ref_change_90"] == -1
    assert out["alt_change_110"] == 3
    assert out["response_gap_110"] == -1
    assert out["daily_response_abs_sum_110"] == 2
    assert "alt_change_90" not in out
    assert "response_gap_amplitude" not in out
    a[90], a[100] = series([98, 99], "AGB"), None
    out = summarize_metric(r, a, "AGB", slice(0, 2))
    assert out["alt_amplitude_110_minus_90"] == 5
    assert out["response_gap_amplitude"] == 0
    assert "alt_change_110" not in out


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def source():
    return dict(
        site="359.0-071.0",
        year=1963,
        initial_clock=35040,
        days=7,
        checkpoint_sha256="initial",
        forcing_sha256="forcing",
        runtime=dict(source_sha256="physics"),
        parameters=[63.292943, 0.0296371, 0.2323072, 12.6732218],
        arjv=2.45,
        physics="tree",
        vcmax_scale=1.0,
        rain=[1.0, 1, 1],
    )


DECK = b"KEEP = 2\r\n VCMAX25__00014   = 63.292943\r\n ARJV__00014 = 2.45\r\n"


def test_scaled_deck_exact_only_vcmax_and_archive_daily(tmp_path):
    ref = source()
    used, params = scaled_deck(DECK, ref["parameters"], 90)
    assert used.splitlines()[0] == DECK.splitlines()[0]
    assert used.splitlines()[2] == DECK.splitlines()[2]
    assert params[1:] == ref["parameters"][1:]
    assert params[0] == ref["parameters"][0] * 0.9
    (tmp_path / "used_run.def").write_bytes(used)
    info = ref | dict(parameters=params, deck_sha256=hash_file(tmp_path / "used_run.def"))
    verify_scaled_metadata(info, ref, DECK, 90, tmp_path, legacy=True)
    rows = []
    for d in range(1, 8):
        rows.append(
            dict(
                day=d,
                clock=35040 + 48 * d,
                GPP=1,
                NPP=1,
                AGB=10,
                BGB=5,
                resp_maint=0,
                resp_growth=0,
                biomass=10 + d,
                previous_carbon=9 + d,
                co2_to_bm=0,
                bm_to_litter=0,
                turnover_daily=0,
            )
        )
    daily = tmp_path / "daily.jsonl"
    daily.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    write_json(tmp_path / "run.json", info | dict(daily_sha256=hash_file(daily)))
    _, frames, saved, _, checks = read_delivery(tmp_path, 90, (ref, None, None, None, None), DECK)
    assert frames is None and saved == rows and checks == {"npp_gC": 0, "live_gC": 0}
    with pytest.raises(ValueError, match="scaled parameters"):
        verify_scaled_metadata(info | dict(arjv=2), ref, DECK, 90, tmp_path, legacy=True)
    (tmp_path / "used_run.def").write_bytes(used.replace(b"KEEP = 2", b"KEEP = 3"))
    with pytest.raises(ValueError, match="VCMAX25-only"):
        verify_scaled_metadata(info, ref, DECK, 90, tmp_path, legacy=True)


def test_response_plan_matches_fixed_seed_snapshot(tmp_path):
    from research.monthly_coarse_graining.delivery_capture import sha

    ref = source()
    path = tmp_path / "batch"
    path.mkdir()
    weights = tmp_path / "weights"
    weights.mkdir()
    plan_trials, items, trained = [], {}, {}
    for phase in "ABC":
        name = f"feedback_17_{phase}"
        w = weights / f"{name}.npz"
        w.write_bytes(name.encode())
        digest = hash_file(w)
        trial = dict(name=name, seed=17, weights=str(w), weights_sha=digest)
        plan_trials.append(trial)
        items[name] = (trial, w.resolve(), {})
        trained[name] = dict(seed=17, final=digest, updates=360, failed_at=None)
    fit = dict(
        arm="feedback",
        physics="tree",
        seeds=[17, 41, 83],
        fit_days=[84, 7],
        block_days=7,
        daily=400,
        updates=360,
        budget_cpu_s=12,
        trials=trained,
    )
    snapshot = json.dumps(fit)
    p = dict(fit=str(weights), fit_snapshot=snapshot, fit_snapshot_sha256=sha(snapshot.encode()), trials=plan_trials)
    plan = tmp_path / "plan.json"
    write_json(plan, p)
    used, _ = scaled_deck(DECK, ref["parameters"], 110)
    (path / "used_run.def").write_bytes(used)
    contract = dict(
        site="359",
        mode="feedback",
        days=7,
        vcmax_scale=1.1,
        rain=ref["rain"],
        checkpoint_sha256="initial",
        forcing_sha256="forcing",
        deck_sha256=sha(DECK),
        source_sha256="physics",
        plan_sha256=hash_file(plan),
    )
    batch = dict(
        contract=contract,
        plan=str(plan),
        trials={
            "feedback_17_A": dict(status="complete", directory="feedback_17_A", manifest="digest"),
            "feedback_17_B": dict(status="failed", directory="feedback_17_B", error="infeasible"),
        },
    )
    write_json(path / "batch.json", batch)
    actual, proof = verify_response_batch(path, "359", "feedback", ref, 110, DECK, p, items, {})
    assert actual["feedback_17_B"][2]["status"] == "failed"
    assert actual["feedback_17_C"][2]["status"] == "unrecorded"
    assert proof["fit_snapshot_sha256"] == p["fit_snapshot_sha256"]

    contract["deck_sha256"] = sha(used)
    write_json(path / "batch.json", batch)
    with pytest.raises(ValueError, match="batch contract"):
        verify_response_batch(path, "359", "feedback", ref, 110, DECK, p, items, {})
    contract["deck_sha256"] = sha(DECK)
    write_json(path / "batch.json", batch)
    (path / "used_run.def").write_bytes(DECK)
    with pytest.raises(ValueError, match="batch deck"):
        verify_response_batch(path, "359", "feedback", ref, 110, DECK, p, items, {})
    (path / "used_run.def").write_bytes(used)

    p["fit_snapshot"] += " "
    write_json(plan, p)
    contract["plan_sha256"] = hash_file(plan)
    write_json(path / "batch.json", batch)
    with pytest.raises(ValueError, match="snapshot digest"):
        verify_response_batch(path, "359", "feedback", ref, 110, DECK, p, items, {})
