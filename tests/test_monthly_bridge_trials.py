"""Regression checks for trial identity, fixed exposure, and final weight."""

import pytest

from research.monthly_coarse_graining import bridge_trials as reg
from research.monthly_coarse_graining.compact_audit import sha


def model(tmp_path, monkeypatch, expand=False):
    name = "expand" if expand else "joint"
    step, epochs = (1450, 10) if expand else (232, 4)
    sites = [*reg.pair.long.MAIN, *(f"test{i}" for i in range(50))]
    for f in ("weights", "complete.json", "run.json"):
        (tmp_path / f).write_text(f)
    rows = [dict(site=s, status="admitted") for s in sites]
    years = {s: 24 if i < (20 if expand else 8) else 6 for i, s in enumerate(sites)}
    contract = dict(
        seed=43,
        years=years,
        normalization_years=6,
        updates=step,
        protocol="proof",
        schedule="order",
        total_years=5 * epochs * sum(years.values()),
    )
    if expand:
        contract["expansion"] = reg.EXPANSION
    network = reg.pair.evaluator.network("m48", 43)
    weights = sha(tmp_path / "weights")
    meta = dict(
        runtime={},
        task="expanded",
        variant="m48",
        mode="extended",
        control=False,
        network=network,
        parameters=34512,
        physics=reg.pair.long.long_panel.PHYSICS,
        arms=list(reg.pair.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=rows),
        contract=contract,
        completed=step,
        epochs=epochs,
        checkpoints={str(step): dict(file="weights", sha=weights)},
    )
    ck = dict(network=network, step=step, weights=weights, report=sha(tmp_path / "run.json"))
    monkeypatch.setattr(reg.pair, "ROOT", tmp_path)
    monkeypatch.setattr(reg, "_resolve", lambda *_: (tmp_path, meta, set(sites), ck))
    return name, contract, ck


@pytest.mark.parametrize("expand", [False, True])
def test_registration_exposure_and_identity(tmp_path, monkeypatch, expand):
    name, contract, ck = model(tmp_path, monkeypatch, expand)
    proof = reg.accepted(tmp_path, name, 43, {})[-1]
    assert proof["nlong"] == (20 if expand else 8)
    assert proof["weights"] == ck["weights"]
    for key, value in (("seed", 71), ("normalization_years", 24), ("updates", 123), ("total_years", 0)):
        old = contract[key]
        contract[key] = value
        with pytest.raises(ValueError):
            reg.accepted(tmp_path, name, 43, {})
        contract[key] = old
    if expand:
        contract["expansion"] = "different reference"
        with pytest.raises(ValueError):
            reg.accepted(tmp_path, name, 43, {})
        contract["expansion"] = reg.EXPANSION
    (tmp_path / "weights").write_text("changed")
    with pytest.raises(ValueError):
        reg.accepted(tmp_path, name, 43, {})


def test_unregistered_model_not_accepted():
    with pytest.raises(ValueError):
        reg._resolve(reg.pair.ROOT, "unregistered", 43)
