from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_lag_process as p


def sample(n=366):
    from research.monthly_coarse_graining import daily_reduced, rooted_model

    Plant = namedtuple("Plant", "carbon")
    Carbon = namedtuple("Carbon", "gpp npp agb bgb resp_maint resp_growth live_carbon death turnover valid balance")
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    roots = np.broadcast_to(reset, (n, 11)).copy()
    if n > 2:
        roots[1:365, 1:3] = [1, 0]
    memory = np.r_[np.ones(48), np.zeros(48)]
    initial = rooted_model.State(
        Plant(np.ones(12)), memory, np.array(0.4), np.array(0.01), np.array(0.0), np.array(35040), reset
    )
    end_clock = 35040 + 48 * np.arange(1, n + 1)
    annual = np.arange(n) % 365 == 0
    plant = Plant(np.r_[1.0 + n, np.ones(11)])
    h = np.full((n, 48), 0.6)
    q = np.full((n, 48), 0.02)
    profile = np.full((n, 48, 11), 0.4)
    end = SimpleNamespace(humrel=h, qsurf=q, growth=h.copy(), shumdiag=profile, stempdiag=profile + 280.0)
    h_entered, q_entered = p.trace.inlet(initial.humrel, h), p.trace.inlet(initial.qsurf, q)
    gpp = np.zeros((n, 48))
    gpp[:, 0] = 2.0
    active = gpp > 0
    obs = np.tile([2.0, 1.0, 5.0, 6.0, 0.25, 0.75], (n, 1))
    carbon = Carbon(*obs.T, 12 + np.arange(1, n + 1), np.zeros(n), np.zeros(n), np.ones(n, bool), np.zeros(n))
    daily = daily_reduced.Record(
        obs,
        carbon,
        np.zeros(n),
        end_clock,
        active.sum(1),
        (h_entered > 1e-8).sum(1),
        h_entered.mean(1),
        np.ones(n),
        q_entered.min(1),
        np.full(n, 280.4),
    )
    final = rooted_model.State(plant, np.ones(96), h[-1, -1], q[-1, -1], np.array(0.0), end_clock[-1], roots[-1])
    fast = SimpleNamespace(
        humrel=initial.humrel, qsurf=initial.qsurf, soil=SimpleNamespace(soil=SimpleNamespace(roots=reset))
    )
    state = SimpleNamespace(clock=initial.clock, fast=fast)
    case = SimpleNamespace(
        state=state,
        site=SimpleNamespace(initial_roots=reset),
        days=SimpleNamespace(end_clock=end_clock, new_year=annual, air=SimpleNamespace(swdown=np.ones_like(h))),
        params=np.array([1.0, 1.0, 0.2, 1.0]),
    )
    return case, initial, (final, daily, end, roots, gpp, active)


def test_b17_trace_audit_keeps_prior_half_hour_and_full_memory():
    case, initial, out = sample()
    pred, terminal, receipt, fields = p.audit_trace(out, initial, case)
    assert receipt["memory"]["elements"] == 96 and receipt["memory"]["extra_zero"]
    assert terminal["column.memory"].shape == (96,)
    assert pred["humrel"][0, 0] == initial.humrel
    assert pred["humrel"][365, 0] == out[2].humrel[364, -1]
    np.testing.assert_array_equal(pred["gpp"].sum(1), fields["obs"][:, 0])
    # A return of positive root support is only admissible at the annual reset.
    illegal = out[3].copy()
    illegal[3, 1:3] = [0.5, 0.5]
    with pytest.raises(AssertionError):
        p.audit_trace((*out[:3], illegal, *out[4:]), initial, case)
    with pytest.raises(ValueError, match="carried memory"):
        p.audit_trace((out[0]._replace(memory=np.ones(48)), *out[1:]), initial, case)


def test_reference_control_calls_the_standard_same_candidate_and_strict_root_support():
    case, initial, out = sample(2)
    _, _, _, fields = p.audit_trace(out, initial, case)
    result = p.signed_control(lambda *_: (out[0], fields, {}), case, case.params, out[0], fields)
    assert result["standard"] == "signed" and result["mismatch"] == 0
    roots = out[0].roots.copy()
    roots[3] = 1e-12
    roots[2] -= 1e-12
    with pytest.raises(AssertionError):
        p.signed_control(lambda *_: (out[0]._replace(roots=roots), fields, {}), case, case.params, out[0], fields)


def test_trace_adapter_uses_normal_signed_forward(monkeypatch):
    from research.monthly_coarse_graining import bridge_lag as lag

    values = [object() for _ in range(6)]
    final, daily, end, roots, gpp, active = values
    inputs = [object() for _ in range(6)]

    def integrate(*args, **kwargs):
        assert list(args[:-1]) == inputs and args[-1]
        assert kwargs == {"trace": True, "signed": True}
        return final, (daily, SimpleNamespace(end=end, roots=roots), SimpleNamespace(gpp=gpp, assimilate=active))

    monkeypatch.setattr(lag, "integrate", integrate)
    assert list(p.traced(*inputs, np.bool_(True))) == values


def test_site_trace_retains_failed_reference_arm_and_continues(tmp_path, monkeypatch):
    case, initial, out = sample(2)
    pred, terminal, checks, _ = p.audit_trace(out, initial, case)
    site = p.trace.REFERENCE
    row = dict(case="case", report="report", arms={arm: arm for arm in p.read.ARMS})
    data = SimpleNamespace(case=lambda _: case, paths={(site, 6): (None, None, tmp_path, row)})
    failed = case.params * np.asarray(p.trace.shared_data.ARMS["vc90"])
    invoked = []

    def autonomous(compiler, current, params, _p, _norm, use_canopy, standard):
        assert current is case and standard is sentinel and use_canopy
        invoked.append(params.copy())
        if np.array_equal(params, failed):
            raise FloatingPointError("synthetic failure")
        return pred, terminal, checks

    def reference(_, __, current, arm):
        return current.params * np.asarray(p.trace.shared_data.ARMS[arm]), dict(
            pred, **{"carbon.valid": np.ones(2, bool), "carbon.balance": np.zeros(2)}
        )

    sentinel = object()
    monkeypatch.setattr(p, "autonomous", autonomous)
    monkeypatch.setattr(p.trace.shared_data, "reference", reference)
    result = p.site_trace(data, site, None, None, None, True, sentinel, tmp_path / site)
    assert len(invoked) == len(p.read.ARMS)
    assert result["arms"]["vc90"]["status"] == "failed" and "synthetic failure" in result["arms"]["vc90"]["reason"]
    assert len(list((tmp_path / site).glob("*.npz"))) == 4
    assert result["arms"]["slow_plus"]["status"] == "ok"


def test_fit_contract_and_registered_output(tmp_path):
    data = SimpleNamespace(rows=["a", "b"], extended=["a"])
    start = {"report": "original"}
    meta = dict(
        objective="joint",
        feedback="canopy",
        contract=dict(
            seed=43, protocol=p.PLAN_SHA, years={"a": 24, "b": 6}, updates=232, total_years=9840, coefficients=[1, 1]
        ),
        task="expanded",
        mode="extended",
        variant="m48",
        runtime={},
        physics=p.trace.replay.PHYSICS,
        completed=232,
        rate=0.0001,
        parameters=43267,
        network=p.network("canopy", 43),
        starting=start,
    )
    p.check_fit(meta, "canopy", 43, {}, data, start)
    with pytest.raises(ValueError, match="scope"):
        p.check_fit(dict(meta, completed=231), "canopy", 43, {}, data, start)
    with pytest.raises(ValueError, match="continuation"):
        p.check_fit(meta, "water", 43, {}, data, start)
    args = SimpleNamespace(root=tmp_path, mode="canopy", seed=43, output=tmp_path / p.BASE / "process/canopy/43")
    p.check_registration(args)
    args.output = args.output.parent / "71"
    with pytest.raises(ValueError, match="registered"):
        p.check_registration(args)


def test_final_weight_recheck_rejects_changed_file(tmp_path):
    import json

    folder = tmp_path / "fit"
    folder.mkdir()
    weight = folder / "weight.npz"
    weight.write_bytes(b"original")
    run = folder / "run.json"
    run.write_text(json.dumps(dict(checkpoints={"232": dict(file=weight.name)})), encoding="utf8")
    ck = dict(folder="fit", report=p.sha(run), weights=p.sha(weight), step=232)
    p.unchanged_checkpoint(tmp_path, ck)
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed process weights"):
        p.unchanged_checkpoint(tmp_path, ck)
