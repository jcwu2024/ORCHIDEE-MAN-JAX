"""Recompute only accepted trajectories from their stored original outputs."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import large_eval_report as report


def test_read_site_checks_physical_and_hybrid_ledgers_and_failure_denominator(tmp_path):
    site = "synthetic"
    spec = {"last": 1995}
    obs = np.tile(np.array([12.0, 7.0, 20.0, 10.0, 3.0, 2.0]), (report.ref.DAYS, 1))
    annual = report.core.annual(obs)
    physical = report.store.saved(tmp_path / "physical.npz", dict(obs=obs, annual=annual))
    predicted = obs.copy()
    predicted[-1, 3] = 11
    y = report.core.annual(predicted)
    terms = np.zeros((50, 4))
    ok = report.store.saved(tmp_path / "signed.npz", dict(obs=predicted, annual=y, process=terms))
    params = [1.0, 2.0, 3.0, 4.0]
    n = len(predicted)
    call = dict(days=n, parameters=params, initial_clock=0)
    success = dict(
        **call,
        signed=True,
        status="ok",
        last_clock=n * 48,
        first_day_clock=48,
        carbon_valid_prefix_days=n,
        negative_days=0,
        closure={"npp_gC": 0},
        terminal={"AGB": 20.0, "BGB": 11.0},
    )
    failed = dict(**call, signed=False, status="failed", phase="checked", reason="first bad day", last_clock=None)
    signed = dict(
        calls={"full": success}, outcome=report.score.yearly(y, annual, terms), response=None, prefix=None, checksum=ok
    )
    strict = dict(calls={"full": failed}, outcome=None, response=None, prefix=None, checksum=None)
    modes = {"strict": strict, "signed": signed}
    for mode, r in modes.items():
        (tmp_path / (mode + ".json")).write_text(json.dumps(r))
    packet = dict(site=site, spec=spec, params=params, ARJV=2.0, modes=modes, physical=physical, response_identity=None)
    digest = report.store.seal(tmp_path, packet)
    result = report.read_site(tmp_path, site, spec, digest)
    assert result["entrance_max_abs"] is None
    assert result["modes"]["signed"]["outcome"]["late"]["mae_BGB"] == 1 / 15
    assert result["series"]["strict"] == (None, None)
    with pytest.raises(ValueError, match="site identity"):
        report.read_site(tmp_path, site, dict(last=1966), digest)
    changed = obs.copy()
    changed[365, 1] += 1.0
    with pytest.raises(ValueError, match="ledger"):
        report.observations(changed)
    signed["outcome"]["late"]["mae_BGB"] = 0.0
    (tmp_path / "signed.json").write_text(json.dumps(signed))
    with pytest.raises(ValueError, match="unreproducible"):
        report.read_mode(tmp_path, packet, {"annual": annual}, "signed")
