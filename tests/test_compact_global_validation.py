"""No simulation, training data or archive targets required."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics.global_validation import dispatch, routes, scan, station
from research.compact_physics.supply import resume
from research.monthly_coarse_graining.delivery_capture import sha


def test_clock_and_static_entry():
    assert routes.when(1) == dict(clock=1, year=1961, day=1, step=1)
    assert routes.when(35 * 17520 + 1)["year"] == 1996 and routes.when(876000) == dict(
        clock=876000, year=2010, day=365, step=48
    )
    for n in (0, 876001):
        with pytest.raises(ValueError):
            routes.when(n)
    for isolation in ("train", "dev", "test"):
        row = dict(isolation=isolation, paper={}, reuse=None)
        assert routes.route(row, {}) == "new"
        assert routes.route(row, dict(first_air=1)) == "forcing_excluded"
        assert routes.route(row, dict(first_snow=876000)) == "forcing_excluded"
        row.update(reuse=dict(passed=False))
        assert routes.route(row, {}) == "reuse"
        with pytest.raises(ValueError):
            routes.route(row, dict(first_snow=14))


def test_aborted_day_and_nonfinite_tail():
    c = np.ones((3, 25))
    c[1, 0] = 1e-9
    c[2, 0] = np.nan
    daily = NS(
        clock=np.array([17520, 17568, 17616]),
        obs=np.zeros((3, 6)),
        ledger=NS(
            heat_min=[274] * 3,
            soil=[0.0, 0.0, 0.0],
            canopy=[0.0, 0.0, 0.0],
            evaporation=[0.0, 0.0, 0.0],
            energy=[0.0, 0.0, np.nan],
        ),
        carbon=NS(valid=[True, False, False], balance=[0, 0, 0]),
    )
    findings = scan.diagnose(daily, dict(carbon=c), np.ones(25), "invalid carbon transition")["observed"]
    assert findings[0]["reason"] == "leaf_floor" and findings[0]["clock"] == 17568 and findings[0]["day"] == 1
    daily.ledger.energy[0] = 1e-7
    first = scan.diagnose(daily, dict(carbon=c), np.ones(25), "water or energy imbalance")["observed"][0]
    assert first["reason"] == "energy_balance" and (first["from_k"], first["to_k"]) == (17473, 17520)
    assert "clock" not in first


def test_claim_and_immutable_readback(tmp_path):
    f = tmp_path / "site"
    assert dispatch.claim(f) and not dispatch.claim(f)
    ident = dict(site="mock", n=2)
    with pytest.raises(ValueError):
        station.check(f, ident)
    home = f / "partial"
    home.mkdir()
    (home / "a").write_bytes(b"one")
    r = dict(
        status="physical_exit", site="mock", identity=ident, release=False, training=False, extra=dict(a=sha(b"one"))
    )
    pin, size = station.seal(f, home, r)
    marker = dict(status=r["status"], site="mock", identity=ident, size=size, pin=pin)
    resume.write(f / "terminal.json", marker)
    assert station.check(f, ident) == marker
    assert not dispatch.claim(f)
    with pytest.raises(ValueError):
        station.check(f, dict(site="different"))
    with pytest.raises(FileExistsError):
        resume.write(f / "terminal.json", marker)
    (f / "evidence.zip").write_bytes(b"truncated")
    with pytest.raises(ValueError):
        station.check(f, ident)
    assert json.loads((f / "terminal.json").read_bytes()) == marker


def test_queue_budget_and_original_gates():
    sites = {str(i): dict(njsc=i % 3 + 1, reference=(i % 7 == 0)) for i in range(602)}
    for rank in range(dispatch.N):
        order = dispatch.priorities(sites, rank, dispatch.N)
        assert len(order) == 602 and set(order) == set(sites)
        assert sites[order[0]]["reference"]
    text = (dispatch.inv.PKG / "global_validation/panel.sh").read_text()
    assert f"--wait={dispatch.LIMIT}" in text and f"#SBATCH --ntasks={dispatch.N}" in text
    assert "--kill-on-bad-exit=0" in text and "--no-requeue" in text
    assert dispatch.N * dispatch.LIMIT * 0.05 / 3600 == 4.5
