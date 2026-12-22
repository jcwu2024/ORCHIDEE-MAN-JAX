from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_direction_process as p


def matched_fit():
    data = SimpleNamespace(rows={"long": {}, "short": {}}, extended=["long"])
    network = dict(seed=43, width=24, memory=48)
    start = dict(report="original", network=network)
    original_schedule = "a" * 64
    contract = dict(
        seed=43,
        protocol=p.pair.PLAN_SHA,
        years={"long": 24, "short": 6},
        updates=232,
        total_years=9840,
        coefficients=[1, 1],
        normalization_years=6,
        epochs=4,
        batch=5,
        rate=0.0001,
        inputs={},
        catalog={},
        schedule=original_schedule,
    )
    joint = dict(
        task="expanded",
        mode="extended",
        variant="m48",
        objective="joint",
        runtime={},
        physics=p.trace.replay.PHYSICS,
        network=network,
        parameters=34512,
        arms=list(p.read.ARMS),
        roster={},
        starting=start,
        initial={},
        rate=0.0001,
        epochs=4,
        batch=5,
        control=False,
        completed=232,
        contract=contract,
    )
    rotation = dict(
        contract,
        rotation="rotate",
        protocol=p.PLAN_SHA,
        original_schedule=original_schedule,
        schedule="b" * 64,
        joint="c" * 64,
        selection="d" * 64,
        teacher="e" * 64,
        rotated_sites=["short"],
    )
    return dict(joint, rotation="rotate", contract=rotation), joint, data, start


def test_matched_training_contract_rejects_changed_schedule_budget_or_model():
    meta, joint, data, start = matched_fit()
    assert p.check_fit(meta, joint, 43, {}, data, start)["rotated_sites"] == ["short"]
    with pytest.raises(ValueError, match="architecture"):
        p.check_fit(dict(meta, parameters=43267), joint, 43, {}, data, start)
    for name, value in (("original_schedule", "f" * 64), ("total_years", 9841), ("years", {"long": 6, "short": 6})):
        with pytest.raises(ValueError, match="schedule ancestry"):
            p.check_fit(dict(meta, contract=dict(meta["contract"], **{name: value})), joint, 43, {}, data, start)


def test_rotation_preserves_frozen_site_order_and_failed_slots():
    sites = [str(i) for i in range(58)]
    new = sites[:46]
    data = SimpleNamespace(rows={s: {} for s in sites}, extended=sites[46:54], evidence={"source": "old"})
    selection = dict(
        protocol=p.PLAN_SHA,
        runtime={},
        selection=data.evidence,
        roster=data.rows,
        new=new,
        diagnostic=new[:8],
        fit=new[8:],
    )
    teacher = dict(
        protocol=p.PLAN_SHA,
        runtime={},
        selection="selection",
        arms=list(p.plan.ARMS),
        sites={s: dict(status="physical_failed" if s == new[12] else "admitted") for s in new},
    )
    admitted = [s for s in selection["fit"] if s != new[12]]
    proof = dict(selection="selection", rotated_sites=admitted)
    p.check_rotation_roster(selection, teacher, proof, data, {})
    for changed in (admitted[::-1], selection["fit"], admitted[:-1]):
        with pytest.raises(ValueError, match="frozen admitted"):
            p.check_rotation_roster(selection, teacher, dict(proof, rotated_sites=changed), data, {})


def test_reference_arm_failure_keeps_other_ordinary_attempts(tmp_path, monkeypatch):
    from jax.experimental.checkify import JaxRuntimeError

    case = SimpleNamespace(params=np.array([1.0, 1.0, 0.2, 1.0]))
    site = p.trace.REFERENCE
    row = dict(case="case", report="report", arms={arm: arm for arm in p.read.ARMS})
    data = SimpleNamespace(case=lambda _: case, paths={(site, 6): (None, None, tmp_path, row)})
    pred = dict(clock=np.arange(2), shumdiag=np.ones((2, 48, 11)), stempdiag=np.ones((2, 48, 11)))
    final = {"column.memory": np.zeros(48)}
    failed = case.params * np.asarray(p.trace.shared_data.ARMS["vc90"])
    invoked = []

    def autonomous(_, current, params, _p, _norm, control):
        assert current is case and control
        invoked.append(params.copy())
        if np.array_equal(params, failed):
            raise JaxRuntimeError("synthetic scientific failure")
        return pred, final, dict(control=dict(pass_all=True))

    def reference(_, __, current, arm):
        return current.params * np.asarray(p.trace.shared_data.ARMS[arm]), dict(
            pred, **{"carbon.valid": np.ones(2, bool), "carbon.balance": np.zeros(2)}
        )

    monkeypatch.setattr(p.trace, "autonomous", autonomous)
    monkeypatch.setattr(p.trace.shared_data, "reference", reference)
    result = p.site_trace(data, site, None, None, None, tmp_path / site)
    assert len(invoked) == 5 and result["arms"]["vc90"]["status"] == "failed"
    assert "synthetic scientific failure" in result["arms"]["vc90"]["reason"]
    assert len(list((tmp_path / site).glob("*.npz"))) == 4 and result["arms"]["slow_plus"]["status"] == "ok"


def test_other_sites_call_original_trace_and_registration(tmp_path, monkeypatch):
    sentinel = object()
    monkeypatch.setattr(p.trace, "site_trace", lambda *_: sentinel)
    assert p.site_trace(None, "non-reference", None, None, None, tmp_path) is sentinel
    args = SimpleNamespace(root=tmp_path, seed=43, output=tmp_path / p.BASE / "process/43")
    p.check_registration(args)
    args.output = args.output.parent / "71"
    with pytest.raises(ValueError, match="registered"):
        p.check_registration(args)
