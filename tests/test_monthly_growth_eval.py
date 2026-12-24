"""Check receipt handling with synthetic trajectories and no teacher files."""

import csv

import numpy as np
import pytest

from research.monthly_coarse_graining import growth_eval as study


def test_extension_rechecks_training_keys_cutoffs_loss_and_ledger():
    with (study.plan.HERE / "TEACHER_BULK_SITES.tsv").open(encoding="utf8") as stream:
        roster = {
            r["site"]: dict(last=int(r["last"]), groups={"base": True, **({"extra": True} if r["extra"] == "4" else {})})
            for r in csv.DictReader(stream, delimiter="\t") if r["reason"] == "OK"
        }
    t = dict(wall_s=1.0, cpu_s=0.9)
    rows = [
        dict(
            step=i, key=list(key), days=(roster[key[1]]["last"] - 1960) * 365,
            wall_s=2.1, cpu_s=1.9, read=t, compute=t, summary=[0.0] * 9,
            terms=[0.5] * 5 + [0.25] * 10, grad_norm=1.0, update_norm=0.125, loss=0.75,
        )
        for i, key in enumerate(study.plan.extension(roster), 1)
    ]
    study.check_extension(rows, roster)
    for change in (dict(days=365), dict(key=rows[2]["key"]), dict(summary=[1.0] * 9), dict(terms=[0.0])):
        with pytest.raises(ValueError):
            study.check_extension([dict(rows[0], **change), *rows[1:]], roster)
    with pytest.raises(AssertionError):
        study.check_extension([dict(rows[0], loss=0.125), *rows[1:]], roster)


def test_cross_missing_physics_cannot_be_scored(monkeypatch, tmp_path):
    monkeypatch.setattr(study.dev, "source_scope", lambda path: None)
    first = study.dev.ORDER[0]
    monkeypatch.setattr(
        study.dev, "status", lambda root, site: dict(status="failed" if site == first else "ok"),
    )
    r = study.dev_roster(tmp_path)
    assert len(r) == 8 and r[first]["status"] == "failed"
    with pytest.raises(ValueError, match="development reference"):
        study.cross_site(tmp_path, tmp_path, first, r[first], None, {})
    monkeypatch.setattr(study.dev, "status", lambda root, site: dict(status="pending"))
    with pytest.raises(ValueError, match="pending"):
        study.dev_roster(tmp_path)


def test_cross_reads_success_and_preserves_a_checked_rejection(tmp_path):
    length = 365 * 50
    site = study.dev.ORDER[1]
    y = np.zeros((length, 6), dtype=np.float64)
    y[:, 2] = np.arange(1, length + 1) / 365
    spec = dict(status="ok", report="reference")
    p = [1.0] * 4
    common = dict(parameters=p, initial_clock=0, days=length, first_day_clock=48)
    accepted = dict(
        **common, status="ok", signed=True, last_clock=length * 48, negative_days=0,
        closure={"npp_gC": 0.0}, carbon_valid_prefix_days=length, terminal=dict(AGB=50.0, BGB=0.0),
    )
    rejected = dict(**common, status="failed", signed=False, phase="checked", reason="invalid", last_clock=None)
    arrays = dict(obs=y, annual=study.core.annual(y))
    modes = {
        "strict": dict(calls=dict(full=rejected), checksum=None),
        "signed": dict(calls=dict(full=accepted), checksum=study.store.saved(tmp_path / "signed.npz", arrays)),
    }
    r = dict(
        site=site, params=p, ARJV=1.0, reference=spec, modes=modes,
        physical=study.store.saved(tmp_path / "physical.npz", arrays),
    )
    pin = study.store.seal(tmp_path, r)
    out = study.read_cross(tmp_path, site, spec, pin)
    assert out["series"]["strict"] == (None, None) and out["entrance_max_abs"] is None
    assert out["series"]["signed"][0][-1, 0] == 50.0
    with pytest.raises(ValueError, match="cross-site"):
        study.read_cross(tmp_path, site, dict(spec, report="wrong"), pin)
