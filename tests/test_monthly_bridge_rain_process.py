from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_rain_process as p


def sample(n=366):
    from research.monthly_coarse_graining import daily_reduced, rooted_model

    Plant = namedtuple("Plant", "carbon")
    Carbon = namedtuple("Carbon", "gpp npp agb bgb resp_maint resp_growth live_carbon death turnover valid balance")
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    roots = np.broadcast_to(reset, (n, 11)).copy()
    if n > 2:
        roots[1:365, 1:3] = [1, 0]
    initial = rooted_model.State(
        Plant(np.ones(12)),
        np.r_[np.ones(48), np.zeros(12)],
        np.array(0.4),
        np.array(0.01),
        np.array(0.0),
        np.array(35040),
        reset,
    )
    end_clock = 35040 + 48 * np.arange(1, n + 1)
    annual = np.arange(n) % 365 == 0
    h, q = np.full((n, 48), 0.6), np.full((n, 48), 0.02)
    profile = np.full((n, 48, 11), 0.4)
    y = SimpleNamespace(humrel=h, qsurf=q, growth=h.copy(), shumdiag=profile, stempdiag=profile + 280.0)
    h0, q0 = p.trace.inlet(initial.humrel, h), p.trace.inlet(initial.qsurf, q)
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
        (h0 > 1e-8).sum(1),
        h0.mean(1),
        np.ones(n),
        q0.min(1),
        np.full(n, 280.4),
    )
    final = rooted_model.State(
        Plant(np.r_[1.0 + n, np.ones(11)]), np.ones(60), h[-1, -1], q[-1, -1], np.array(0.0), end_clock[-1], roots[-1]
    )
    fast = SimpleNamespace(
        humrel=initial.humrel, qsurf=initial.qsurf, soil=SimpleNamespace(soil=SimpleNamespace(roots=reset))
    )
    case = SimpleNamespace(
        state=SimpleNamespace(clock=initial.clock, fast=fast),
        site=SimpleNamespace(initial_roots=reset),
        days=SimpleNamespace(end_clock=end_clock, new_year=annual, air=SimpleNamespace(swdown=np.ones_like(h))),
        params=np.array([1.0, 1.0, 0.2, 1.0]),
    )
    return case, initial, (final, daily, y, roots, gpp, active)


def test_trace_keeps_b10_inlet_timing_and_complete_rain_memory():
    case, initial, out = sample()
    pred, terminal, receipt, fields = p.audit_trace(out, initial, case, "living")
    assert receipt["memory"]["elements"] == 60 and receipt["memory"]["rain_elements"] == 12
    assert receipt["memory"]["extra_zero"] and terminal["column.memory"].shape == (60,)
    assert pred["humrel"][0, 0] == initial.humrel and pred["humrel"][365, 0] == out[2].humrel[364, -1]
    np.testing.assert_array_equal(pred["gpp"].sum(1), fields["obs"][:, 0])
    inconsistent = out[3].copy()
    inconsistent[3, 1:3] = [0.5, 0.5]
    with pytest.raises(AssertionError):
        p.audit_trace((*out[:3], inconsistent, *out[4:]), initial, case, "living")
    with pytest.raises(AssertionError):
        p.audit_trace(out, initial, case, "today")
    today = (out[0]._replace(memory=np.r_[np.ones(48), np.zeros(12)]), *out[1:])
    p.audit_trace(today, initial, case, "today")


def test_terminal_memory_mode_and_weather_consistency():
    roots = np.r_[0.0, 1.0, np.zeros(9)]
    fields = {
        "column.memory": np.r_[np.ones(48), np.arange(12, dtype=float)],
        "column.clock": np.array(140160),
        "column.roots": roots,
        "column.humrel": np.array(0.5),
        "column.qsurf": np.array(0.01),
    }
    proof = p.validate_terminal(fields, 140160)
    assert proof["elements"] == 60 and len(proof["end"]) == 64
    with pytest.raises(ValueError, match="nonnegative"):
        p.validate_terminal(dict(fields, **{"column.memory": np.r_[np.ones(48), -np.ones(12)]}), 140160)
    with pytest.raises(AssertionError):
        p.validate_terminal(fields, 140160, "today")
    tail = fields["column.memory"][-12:]
    p.weather_consistency("weather", tail, tail.copy())
    with pytest.raises(ValueError, match="arm dependence"):
        p.weather_consistency("weather", tail + 1e-12, tail)
    p.weather_consistency("living", tail + 1, tail)


def test_public_control_compares_same_candidate_daily_and_terminal_outputs():
    case, initial, out = sample(2)
    _, _, _, fields = p.audit_trace(out, initial, case, "living")
    check = p.signed_control(lambda *_: (out[0], fields, {}), case, case.params, out[0], fields)
    assert check["pass_all"] and check["standard"] == "signed"
    with pytest.raises(ValueError, match="prediction"):
        p.signed_control(
            lambda *_: (out[0]._replace(memory=out[0].memory + 1), fields, {}), case, case.params, out[0], fields
        )


def test_registered_training_scope_and_mode_flags(tmp_path):
    from research.monthly_coarse_graining import bridge_rain as rain

    data = SimpleNamespace(rows=["a", "b"], extended=["a"])
    start = dict(report="original")
    meta = dict(
        objective="joint",
        feedback="weather",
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
        parameters=37704,
        network=p.network("weather", 43),
        starting=start,
    )
    p.check_fit(meta, "weather", 43, {}, data, start)
    with pytest.raises(ValueError, match="scope"):
        p.check_fit(dict(meta, completed=231), "weather", 43, {}, data, start)
    with pytest.raises(ValueError, match="scope"):
        p.check_fit(meta, "living", 43, {}, data, start)
    for mode in p.MODES:
        np.testing.assert_array_equal(rain.flags(mode), p.FLAGS[mode])
    args = SimpleNamespace(root=tmp_path, mode="weather", seed=43, output=tmp_path / p.BASE / "process/weather/43")
    p.check_registration(args)
    args.output = args.output.parent / "71"
    with pytest.raises(ValueError, match="registered"):
        p.check_registration(args)
