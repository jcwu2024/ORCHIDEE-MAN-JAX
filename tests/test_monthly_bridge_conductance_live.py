from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_conductance_live as live
from research.monthly_coarse_graining import bridge_conductance_live_summary as summary


def test_two_pass_conductance_and_raw_sum_differences():
    first = np.zeros((2, 48))
    actual = np.zeros((2, 48))
    active = np.ones((2, 48), dtype=bool)
    first[0, 0] = -2e6
    actual[1, 0] = 2e6
    actual[1, 1] = 1.25
    active[0, 3] = False
    daily = actual.sum(1) + np.array([0.0, 1e-7])
    packet = live.conductance_packet(first, actual, active, daily)
    proof = live.conductance_summary(packet, 2)
    assert proof["first"] == dict(steps=96, minimum=-2e6, maximum=0.0, abs_gt_1=1, abs_gt_1e6=1)
    assert proof["actual"] == dict(steps=96, minimum=0.0, maximum=2e6, abs_gt_1=2, abs_gt_1e6=1)
    assert proof["daily_sum"]["over_atol"] == 1
    row = dict(seed=43, **{f"{k}_{a}": v for k, fields in proof.items() for a, v in fields.items()})
    totals = summary.conductance_totals([row])
    assert totals[0]["planned"] == 290 and totals[0]["completed"] == 1
    assert totals[0]["first_abs_gt_1e6"] == 1 and totals[1]["completed"] == 0
    assert totals[2]["planned"] == 580 and totals[2]["actual_steps"] == 96
    packet["gs_actual_counts"][1, 0] = 0
    with pytest.raises(ValueError, match="counts"):
        live.conductance_summary(packet, 2)


def test_packed_terminal_and_process_selection():
    first = np.array([0.0, 1.0] + [0.0] * 9)
    corrected = np.array([0.0, 0.0, 1.0] + [0.0] * 8)
    memory = np.r_[np.zeros(48), 0.25, 0.01, first, np.zeros(32), corrected]
    packet = {
        "column.memory": memory,
        "column.clock": np.int64(140160),
        "column.roots": first,
        "column.humrel": np.float64(0.25),
        "column.qsurf": np.float64(0.01),
    }
    live.validate_terminal(packet, 140160, False, False)
    packet["column.roots"] = corrected
    packet["column.qsurf"] = np.float64(0.02)
    live.validate_terminal(packet, 140160, True, True)
    with pytest.raises(AssertionError):
        live.validate_terminal(packet, 140160, False, True)
    with pytest.raises(AssertionError):
        live.validate_terminal(packet, 140160, True, False)
    old = dict(packet, **{"column.memory": np.zeros(48)})
    summary.terminal_schema(old, packet)
    packet["column.memory"] = memory[:-1]
    with pytest.raises(ValueError, match="104"):
        live.validate_terminal(packet, 140160, True, True)


def test_q_lower_bound_only_when_enabled():
    qair = np.full((1, 48), 0.015)
    q = np.full((1, 48), 0.010)
    case = SimpleNamespace(
        days=SimpleNamespace(air=SimpleNamespace(qair=qair)),
        state=SimpleNamespace(fast=SimpleNamespace(qsurf=np.float64(0.010))),
    )
    packet = {"qsurf": q, "column.qsurf": np.float64(0.010)}
    assert live.humidity_check(packet, case, False)["negative"] == 48
    with pytest.raises(ValueError, match="lower bound"):
        live.humidity_check(packet, case, True)


def test_compiler_exposes_only_b3_tuple(monkeypatch):
    first = np.ones((2, 48), np.float64)
    actual = np.full((2, 48), 2.0)
    active = np.ones((2, 48), bool)
    daily = SimpleNamespace(gs_sum=actual.sum(1))
    output = (None, daily, None, None, None, active, first, actual)
    head = object()

    def synthetic(self, name, fn, *args):
        assert name == "b11_live" and fn is live.predict.traced
        assert args[-1] is head
        return output, {"cpu_s": 0.0}

    monkeypatch.setattr(live.trace.signed_audit.Compiler, "run", synthetic)
    compiler = live.Compiler({}, head)
    result, _ = compiler.run("trace", live.trace.trace, object())
    assert len(result) == 6
    assert live.conductance_summary(compiler.packet, 2)["actual"]["abs_gt_1"] == 96
    with pytest.raises(ValueError, match="trace entry"):
        compiler.run("trace", lambda: None)


def test_paired_primary_retains_full_58_station_denominator():
    sites = [f"site{i:02}" for i in range(58)]
    rows = []
    for seed in live.SEEDS:
        for i, site in enumerate(sites):
            for mode in summary.MODES:
                value = 1.0 if mode == "old" else (0.1 if i < 30 else 1.1)
                rows.append(dict(seed=seed, site=site, cohort="other50", mode=mode, A=value, D=value))
    pairs = summary.compare_sites(rows, sites)
    assert summary.decision(pairs)
    rows = [r for r in rows if not (r["seed"] == 71 and r["site"] == sites[0] and r["mode"] == live.MODE)]
    pairs = summary.compare_sites(rows, sites)
    assert not summary.decision(pairs)
    (row,) = [r for r in pairs if r["cohort"] == "all58" and r["seed"] == "71" and r["metric"] == "A"]
    assert (row["n"], row["expected"], row["old_available"], row["joint_available"]) == (57, 58, 58, 57)


def test_synthetic_b3_process_readback_and_response():
    n = 365
    sw = np.ones((n, 48))
    roots = np.zeros((n, 11))
    roots[:, 1] = 1

    def fields(gpp, q):
        values = np.full((n, 48), gpp)
        obs = np.zeros((n, 6))
        obs[:, 0] = values.sum(1)
        return dict(
            humrel=np.full((n, 48), 0.5),
            qsurf=np.full((n, 48), q),
            growth=np.full((n, 48), 0.4),
            roots=roots,
            obs=obs,
            gpp=values,
            active=np.ones((n, 48), bool),
        )

    def archive_fields(values):
        profile = np.zeros((n, 11, 3))
        return dict(
            values,
            shumdiag=profile,
            stempdiag=profile,
            shumdiag_delta=profile,
            stempdiag_delta=profile,
            profile_switch=np.zeros((n, 11), np.uint8),
        )

    rows = {k: [] for k in summary.TABLES}
    common = dict(mode="joint", seed=43, site="s", cohort="other50")
    ref = fields(1.0, 0.01)
    pred = archive_fields(fields(1.1, 0.012))
    base = summary.process_entries(dict(**common, arm="base"), ref, pred, sw, None, rows)
    ref = fields(1.5, 0.02)
    pred = archive_fields(fields(1.6, 0.022))
    summary.process_entries(dict(**common, arm="vc90"), ref, pred, sw, base, rows)
    assert len(rows["TARGET_ENTRIES"]) == 3 and len(rows["LAYER_ENTRIES"]) == 33
    (response,) = rows["RESPONSE_ENTRIES"]
    np.testing.assert_allclose(response["GPP_error_abs"], 0, atol=1e-12)
    np.testing.assert_allclose(response["qsurf_error_abs"], 0, atol=1e-12)


def test_guard_stops_before_forecast_or_output(tmp_path, monkeypatch):
    for k, v in live.ENV.items():
        monkeypatch.setenv(k, v)
    args = SimpleNamespace(
        root=tmp_path,
        output=tmp_path / live.BASE / "live/43",
        cache=tmp_path / "cache",
        seed=43,
        cpu=22,
        gate_sha="a" * 64,
    )
    monkeypatch.setattr(live, "runtime", lambda args: (None, {"synthetic": True}))
    monkeypatch.setattr(live, "identity", lambda args: {})
    monkeypatch.setattr(live.trace.batch_parents, "check_runtime", lambda *a: None)

    def rejected(*args):
        raise ValueError("synthetic disqualification")

    def forbidden(*args):
        raise AssertionError("real source entry reached")

    monkeypatch.setattr(live.guard, "ready", rejected)
    monkeypatch.setattr(live.trace, "inputs", forbidden)
    with pytest.raises(ValueError, match="synthetic disqualification"):
        live.run(args)
    assert not args.output.exists()
    args.output = tmp_path / live.BASE / "live_summary"
    monkeypatch.setattr(summary, "runtime", lambda args: (None, {"synthetic": True}))
    monkeypatch.setattr(summary, "identity", lambda args: {})
    with pytest.raises(ValueError, match="synthetic disqualification"):
        summary.run(args)
    assert not args.output.exists()
