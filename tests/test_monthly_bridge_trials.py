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


@pytest.mark.parametrize(("name", "parent", "count"), [("mean8", "joint", 8), ("mean20", "joint20", 20)])
def test_prediction_only_export_retains_audited_parent_balance(tmp_path, name, parent, count):
    import json

    from research.monthly_coarse_graining import bridge_pair_assess_summary as scores

    rows = [
        dict(step=i, epoch=(i - 1) // 58 + 1, examples=[dict(stats=[0] * 7 + [i * 1e-13, 0])] * 5)
        for i in range(1, 233)
    ]
    history_path = tmp_path / "run.json"
    spec = dict(
        completed=232,
        epochs=4,
        objective="joint",
        contract=dict(coefficients=[1, 1]),
        history=rows,
        checkpoints={str(s): {} for s in (58, 116, 174, 232)},
    )
    history_path.write_text(json.dumps(spec))
    proof = dict(report=sha(history_path), name=parent, seed=43, step=232, nlong=count)
    meta = dict(parent_path=str(tmp_path), parent=proof, derived=True, resumable=False, additional_updates=0)
    joined = reg._parent_history(meta, name, 43)
    assert scores.training_balance(joined) == 232 * 1e-13
    assert "history" not in meta and "checkpoints" not in joined
    assert joined["history_parent"] == proof["report"] and joined["additional_updates"] == 0
    with pytest.raises(ValueError):
        reg._parent_history(dict(meta, history=rows), name, 43)
    with pytest.raises(ValueError):
        reg._parent_history(meta, name, 71)
    history_path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        reg._parent_history(meta, name, 43)
