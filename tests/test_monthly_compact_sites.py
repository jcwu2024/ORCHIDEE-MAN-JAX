"""Admission rejects corrupted checkpoints and mismatched materialized decks."""

import hashlib
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining.compact_sites import OLD_SOURCE, inspect_site


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path, monkeypatch):
    from jax_orchidee.driver import orchestration, run_def_materialization

    old = tmp_path / "outputs/e8-17080612"
    site = "085.0-105.0"
    deck = old / "cache/shard-0/paper_250919_materialized_run_defs" / site / "used_run.fake.def"
    deck.parent.mkdir(parents=True)
    deck.write_text("materialized", encoding="utf8")
    receipt = old / "receipt/prepare/paper_250919_materialized_run_defs" / site / deck.name
    receipt.parent.mkdir(parents=True)
    receipt.write_bytes(deck.read_bytes())
    reference = tmp_path / "reference/OUT" / site / "run.def"
    reference.parent.mkdir(parents=True)
    reference.write_text("original", encoding="utf8")
    (old / "site-staging.json").write_text(
        json.dumps(
            [dict(id=site, member=f"OUT/{site}/run.def", bytes=reference.stat().st_size, sha256=digest(reference))]
        ),
        encoding="utf8",
    )
    values = {
        f"{k}__00014": v
        for k, v in zip(
            ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME", "ARJV"),
            (50, 0.02, 0.3, 70, 2.5),
            strict=True,
        )
    }
    monkeypatch.setattr(run_def_materialization, "read_run_def_values", lambda _: values)
    monkeypatch.setattr(orchestration, "driver_year_handoff_state_gaps", lambda _: ())
    state = SimpleNamespace(
        tstep=17519,
        source_clock_runtime=SimpleNamespace(last_applied_istp=35040),
        fields_by_component={"hydrol_previous_step_state": {"njsc": np.array([2])}},
    )
    years = [
        dict(
            year=y,
            requested_days=365,
            closed_modelout_days=365,
            ready_for_requested_days=True,
            handoff_gap_count_before_year=0,
            source_clock=dict(last_istp=17520 * (y - 1960)),
        )
        for y in (1961, 1962)
    ]
    payload = dict(
        run_identity=dict(runtime=dict(source_sha256=OLD_SOURCE), initial_source="cold-start"),
        start_year=1961,
        end_year=1962,
        landpoint_id=site,
        year_summaries=years,
        pft_layout=dict(fractions=[0.0] * 13 + [1.0], fortran_pft_ids=list(range(1, 15))),
        state=state,
        days_per_year=365,
        previous_state_cache=None,
        run_def=str(deck),
    )
    directory = old / "results" / site / "compiled_checkpoints"
    directory.mkdir(parents=True)
    checkpoint = directory / "paper_driver_1962_year_end_state.pkl"
    checkpoint.write_bytes(pickle.dumps(payload))
    summary = {k: v for k, v in payload.items() if k != "state"}
    summary["state_sha256"] = digest(checkpoint)
    (directory / "multiyear_partial_through_1962.json").write_text(json.dumps(summary), encoding="utf8")
    return old, site, checkpoint, receipt


def test_checkpoint_and_deck_receipt_are_required(tmp_path, monkeypatch):
    old, site, checkpoint, receipt = fixture(tmp_path, monkeypatch)
    result = inspect_site(old, site, 0)
    assert result["status"] == "candidate" and result["njsc"] == 2
    receipt.write_text("altered", encoding="utf8")
    with pytest.raises(ValueError, match="materialized deck receipt"):
        inspect_site(old, site, 0)
    receipt.write_text("materialized", encoding="utf8")
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checkpoint-summary SHA256"):
        inspect_site(old, site, 0)
