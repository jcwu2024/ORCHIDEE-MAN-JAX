"""Small D9 checks using synthetic arrays only."""

import hashlib
import io

import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_audit as audit
from research.monthly_coarse_graining import atlas_batches as batches
from research.monthly_coarse_graining import atlas_eco as eco
from research.monthly_coarse_graining import atlas_solar as solar


def test_full_period_perturbations():
    obs = np.zeros((18250, 6))
    assert not audit.compare(obs, obs)["alert"]
    x = obs.copy()
    x[:365, 4] = 0.0002
    gap = audit.compare(obs, x)
    assert gap["alert"] and gap["max_by_field"][4] < 0.001
    x = obs.copy()
    x[364::365, 2][:35] = -0.0008
    x[364::365, 2][35:] = 0.0008
    gap = audit.compare(obs, x)
    assert gap["alert"] and gap["max_net5"][0] == gap["net15"][0] == 0.0016
    x = obs.copy()
    x[887, 0] = -1e-12
    gap = audit.compare(obs, x)
    assert gap["alert"] and gap["first_different"] == 888 and gap["sign_days"] == 1


def test_solar_both_fingerprints(tmp_path, monkeypatch):
    q = np.ones((2, 48))
    q[0, 0] = 1.0000000000000002
    v = np.ones((2, 48))
    raw = np.full((1, 4), 256.0)
    s = solar.remote.SITES[0]
    p = tmp_path / "remote"
    p.mkdir()
    b = io.BytesIO()
    np.savez(b, **{k: q for k in solar.remote.SITES})
    (p / "solar-01.npz").write_bytes(b.getvalue())
    monkeypatch.setattr(solar, "RETURN", hashlib.sha256(b.getvalue()).hexdigest())
    monkeypatch.setattr(solar, "coefficients", lambda k: v)
    monkeypatch.setattr(solar.pkg, "read_npz", lambda *args: {"SWdown": raw})
    y = lambda f: {"year": 1961, "first_forcing": {"swdown": solar.replay(raw[0], f)[1], "temp_air": "identical"}}  # noqa: E731
    w = {"years": [y(v)], "blocks": {"1965": {"raw": "demo"}}}
    other = y(q)
    result = solar.compare(tmp_path, s, p, w, [other])
    assert solar.compatible(result) and 0 < result["solar"]["max_swdown_W_m2"] < 1e-10
    other["first_forcing"]["temp_air"] = "different"
    assert not solar.compatible(solar.compare(tmp_path, s, p, w, [other]))
    other = y(v)
    assert not solar.compatible(solar.compare(tmp_path, s, p, w, [other]))
    (p / "solar-01.npz").write_bytes(b"changed")
    with pytest.raises((ValueError, RuntimeError)):
        solar.compare(tmp_path, s, p, w, [other])


def test_short_window_local_origin():
    line = np.arange(1.0, 29.0)[:, None] * np.ones((28, 6))
    for local in (True, False):
        x = line[int(local) :]
        h = 1e-6
        a = eco.measure(x, x, x * (1 - h), x * (1 + h), h, local)
        for n in (7, 28):
            z = a[str(n)]
            assert z["all_six"] and z["jvp"][2:4] == [n, n]
            assert z["jvp"][0] == (1 + n + int(local)) / 2


def test_production_groups(monkeypatch):
    r = batches.remote
    pilot = ["287.0-087.0", "283.0-089.0"]
    # Valid role lists, deliberately fictitious scheduling order.
    train = sorted(set(batches.plan.TRAIN) - set(pilot))
    dev = list(batches.plan.DEV)
    monkeypatch.setattr(batches.fleet, "recipe", lambda root: (train[:61], pilot + train[61:352], dev))
    groups = batches.groups(None)
    assert set(groups["pilot"]) == set(pilot)
    assert sum(map(len, groups.values())) == 422
    assert len(groups["t19"]) == 3
    assert all(s not in r.DEV for k, z in groups.items() if k.startswith("t") for s in z)
