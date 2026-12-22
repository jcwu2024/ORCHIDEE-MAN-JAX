"""Synthetic single-model B15b transfer receipts, annual scores and failure slots."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_trial_transfer as transfer


def roster():
    return {
        f"site{i}": dict(
            rank=i,
            group="transfer" if i <= 4 else "added",
            teacher_status="admitted",
            physical_verified=True,
            row_sha=f"row{i}",
        )
        for i in range(1, 17)
    }


def synthetic_model(seed, extended=False):
    from research.monthly_coarse_graining import window_long as long

    sites = roster()
    active = set(sites) | set(long.MAIN) | {f"other{i}" for i in range(34)}
    long_sites = set(long.MAIN) | ({s for s, r in sites.items() if r["group"] == "added"} if extended else set())
    network = dict(seed=seed, width=24, memory=48)
    refs = dict(sites=sites, seals={"expand_reference": "reference"})
    meta = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        control=False,
        parameters=34512,
        network=network,
        completed=232,
        physics=long.long_panel.PHYSICS,
        runtime={"backend": "cpu"},
        contract=dict(seed=seed, years={s: 24 if s in long_sites else 6 for s in active}),
        roster=dict(group="train", rows=[dict(site=s, status="admitted") for s in sorted(active)]),
    )
    if extended:
        meta["contract"]["expansion"] = "reference"
    ck = dict(report="fit", weights="weights", step=232, network=network)
    return refs, meta, active, ck


@pytest.mark.parametrize("extended", (False, True))
def test_scope_and_exact_model_acceptance_receipt(tmp_path, extended):
    seed, name = 43, "trial-model"
    refs, meta, active, ck = synthetic_model(seed, extended)
    transfer.model_scope(meta, active, ck, seed, refs)
    wrong = deepcopy(meta)
    wrong["contract"]["years"]["site1"] = 24
    with pytest.raises(ValueError):
        transfer.model_scope(wrong, active, ck, seed, refs)
    wrong = deepcopy(meta)
    wrong["contract"]["years"]["site5"] = 6 if extended else 24
    with pytest.raises(ValueError):
        transfer.model_scope(wrong, active, ck, seed, refs)
    path = transfer.output_path(tmp_path, name, seed)
    assert path == tmp_path / transfer.BASE / name / "transfer/43"
    with pytest.raises(ValueError):
        transfer.output_path(tmp_path, "..", seed)
    args = SimpleNamespace(name=name, seed=seed)
    source = {"method": "test"}
    proof = {"method": "model-accepted", **({"expansion": "reference"} if extended else {})}
    accepted = (tmp_path / "fit", meta, active, ck, proof)
    ids = dict(physics=meta["physics"], backend="cpu", precision="float64")
    raw = transfer.forecast_record(args, meta["runtime"], ids, refs, accepted, source)
    raw.update(status="complete", sites={s: {} for s in refs["sites"]})
    seal = {"run": "digest"}
    transfer.verify_receipt(raw, "digest", seal, name, seed, meta["runtime"], refs, accepted, source)
    with pytest.raises(ValueError, match="proof"):
        transfer.verify_receipt(
            raw | {"acceptance": {"method": "other"}},
            "digest",
            seal,
            name,
            seed,
            meta["runtime"],
            refs,
            accepted,
            source,
        )
    assert "bridge_trials" not in transfer.source_ids()


def test_strict_failure_retained_and_signed_annual_values():
    from research.monthly_coarse_graining import bridge_annual as annual

    n = annual.long.DAYS
    obs = np.tile([4.0, 2.0, 10.0, 20.0, 1.0, 1.0], (n, 1))
    forecast = obs.copy()
    forecast[:, 2] += 1
    forecast[-1, 2] -= 1
    periods = annual.long.periods(obs, forecast)
    strict = dict(status="failed", reason="synthetic strict failure", attempt_receipt="strict", cpu_s=1, wall_s=2)
    signed = dict(
        status="ok",
        daily="daily",
        final="final",
        attempt_receipt="signed",
        periods=periods,
        closure={"live_gC": 0.0, "npp_gC": 0.0},
        zero_days=0,
        negative=[],
        cpu_s=1,
        wall_s=2,
    )
    entry = dict(
        status="model_failed",
        reference="reference",
        backends={"strict": strict, "signed": signed},
        comparison=dict(status="signed_only", strict_negative_event=dict(clock=annual.CLOCKS[0].item(), gpp=-0.01)),
    )
    outcomes = dict(
        strict=(None, None, strict), signed=({"obs": forecast}, {"column.clock": annual.long.END_CLOCK}, signed)
    )
    rows = transfer.successful_results(entry, outcomes, obs, [1.0, 1.0, 1.0, 1.0], {"control": {"daily": "physical"}})
    assert rows["strict"]["status"] == "failed" and rows["strict"]["modeled"] is None
    assert rows["strict"]["first_negative_gpp"] == -0.01
    assert rows["signed"]["status"] == "ok" and rows["signed"]["AGB_error"] == 0
    stats = annual.period_errors(rows["signed"]["physical"], rows["signed"]["modeled"], "future24")
    assert stats["mae"][2] == pytest.approx(23 / 24) and rows["signed"]["closure_npp_gC"] == 0
    failed = transfer.failure_results(
        entry,
        "verification_failed",
        "old failure retained",
        "original_failure_retained",
        obs,
        [1.0, 1.0, 1.0, 1.0],
        {"control": {"daily": "physical"}},
    )
    assert all(row["status"] == "verification_failed" and row["modeled"] is None for row in failed.values())


def test_full_annual_tables_and_seals(tmp_path):
    from research.monthly_coarse_graining import bridge_expand_time_report as review

    sites = roster()
    sites["site16"].update(group="unavailable", teacher_status="physical_failed", physical_verified=False)
    name, seed = "trial-model", 71
    ref = np.full((48, 6), 10.0)
    results = {}
    for site, spec in sites.items():
        for backend in transfer.BACKENDS:
            absent = not spec["physical_verified"]
            failure = absent or (site, backend) == ("site5", "strict")
            results[backend, site] = dict(
                status="failed" if failure else "ok",
                raw_status="failed" if failure else "ok",
                reason="synthetic" if failure else "",
                readback="verified",
                physical=None if absent else ref,
                modeled=None if failure else ref + 1,
                parameters=None if absent else [1, 1, 1, 1],
                physical_sha=None if absent else "target",
                reference_sha="reference",
                daily_sha="daily",
                final_sha="final",
                attempt_sha="attempt",
                fit="fit",
                weights="weights",
                training_years=6,
                T=None if failure else 0.1,
            )
    tables = transfer.site_tables(name, seed, sites, results)
    counts = {
        b: dict(Counter(x["status"] for (backend, _), x in results.items() if backend == b)) for b in transfer.BACKENDS
    }
    transfer.check_tables(tables, name, seed, sites, counts)
    assert len(tables["ATTEMPTS"]) == 32 and len(tables["TRAJECTORIES"]) == 32 * 48
    assert len(tables["SITE_PERIODS"]) == 32 * 4 * 6
    failed = next(r for r in tables["TRAJECTORIES"] if (r["site"], r["backend"]) == ("site16", "strict"))
    assert failed["AGB_physical"] is failed["AGB_predicted"] is None
    assert {r["cohort"] for r in tables["ATTEMPTS"]} == {"transfer4", "new12"}
    sealed = dict(
        counts=counts,
        tables={k: review.table(tmp_path / f"BRIDGE_TRIAL_TRANSFER_{k}.tsv", v) for k, v in tables.items()},
    )
    assert len(transfer.load_tables(tmp_path, sealed, name, seed, sites)["ATTEMPTS"]) == 32
    with (tmp_path / "BRIDGE_TRIAL_TRANSFER_ATTEMPTS.tsv").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError):
        transfer.load_tables(tmp_path, sealed, name, seed, sites)
