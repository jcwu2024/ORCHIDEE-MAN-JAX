"""Test the bounded CPU queue without starting a real child process."""

import json
import sys
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import teacher_bulk_batch as batch


def test_exact_cohorts_preassigned_extras_and_pilots():
    all_sites = tuple(s for b in batch.BATCHES for s in batch.sites(b))
    stages = [batch.schedule(s) for s in all_sites]
    assert all_sites == batch.bulk.SITES and len(set(all_sites)) == 84
    assert sum("input" in x for x in stages) == 82
    assert sum("reader" in x for x in stages) == 82
    assert sum("extra" in x for x in stages) == 20
    assert batch.schedule(batch.FIRST) == tuple(batch.STAGES)
    assert batch.schedule("021.0-111.0") == ()
    assert batch.schedule("281.0-103.0") == ("extra", "augment", "extended")
    for s in all_sites:
        if s not in batch.store.SITES:
            assert batch.schedule(s)[:6] == ("input", "native", "physical", "base", "accept", "reader")


def test_plan_invokes_just_the_current_local_python(tmp_path):
    args = SimpleNamespace(root=tmp_path, cache=tmp_path / "local")
    command = batch.command(args, batch.FIRST, "extra", 6)
    assert command[:4] == [sys.executable, "-B", "-u", "-m"]
    assert command[4] == "research.monthly_coarse_graining.teacher_bulk_run"
    assert command[command.index("--cpu") + 1] == "6"
    with pytest.raises(ValueError, match="outside plan"):
        batch.command(args, "021.0-111.0", "base", 2)
    with pytest.raises(ValueError, match="not ready"):
        batch.require_prior(tmp_path, batch.BATCHES[0])


def test_failures_require_individual_evidence(tmp_path):
    root = batch.bulk.station(tmp_path, batch.FIRST)
    output = root / "base-01"
    output.mkdir(parents=True)
    assert batch.status(tmp_path, batch.FIRST, "base")["status"] == "interrupted"
    args = SimpleNamespace(root=tmp_path, cache=tmp_path / "local")
    with pytest.raises(ValueError, match="overwrite"):
        batch.command(args, batch.FIRST, "base", 4)
    r = dict(site=batch.FIRST, stage="base", cpu_s=3, wall_s=4, active={"arm": "vc90", "year": 1971})
    for reason, expected in (("unsupported daily plant transition", "unsupported"), ("index mismatch", "failed")):
        (output / "failure.json").write_text(json.dumps(dict(r, reason=reason)), encoding="utf8")
        outcome = batch.status(tmp_path, batch.FIRST, "base")
        assert outcome["status"] == expected and outcome["active"] == r["active"]


def test_no_later_cohort_can_start_at_an_unfinished_station(tmp_path, monkeypatch):
    first, second, third = batch.BATCHES
    missing = batch.sites(second)[-1]

    def status(root, site, stage):
        return None if site == missing and stage == "input" else {"status": "passed"}

    monkeypatch.setattr(batch, "status", status)
    batch.require_prior(tmp_path, first)
    batch.require_prior(tmp_path, second)
    with pytest.raises(ValueError, match="incomplete earlier"):
        batch.require_prior(tmp_path, third)
