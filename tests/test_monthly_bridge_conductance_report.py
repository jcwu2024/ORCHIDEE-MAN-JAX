import numpy as np

from research.monthly_coarse_graining import bridge_conductance_report as r


def primary():
    data = {}
    for s in (43, 71):
        for site in ("a", "b"):
            for variable in ("h", "dq"):
                for mode, val in (("plain", 4), ("signal", 3), ("response", 2), ("joint", 1), ("old", 3)):
                    score = float(val if variable == "h" or mode != "old" else 0.5)
                    data[variable, mode, s, "free", "late", site] = dict(level=score, response=score, zero_response=0.5)
    return data


def test_process_selection_is_separate_from_zero_response_and_interaction():
    data = primary()
    pairs = r.comparisons(data, expected=2, minimum=2)
    result = r.decisions(pairs)
    assert result["selected_for_carbon_feedback"] == ["h"]
    assert result["processes"]["h"]["stable"]["joint_vs_response"]
    assert result["processes"]["h"]["stable"]["joint_vs_signal"]
    assert not result["processes"]["h"]["better_zero"]["joint"]
    interaction = next(
        x
        for x in r.interactions(data)
        if x["variable"] == "h" and x["seed"] == 43 and x["window"] == "late" and x["metric"] == "response"
    )
    assert interaction["interaction"] == 0 and interaction["equal"] == 2
    del data["h", "joint", 71, "free", "late", "b"]
    assert r.decisions(r.comparisons(data, expected=2, minimum=2))["selected_for_carbon_feedback"] == []


def test_streaming_summary_keeps_station_equal():
    summary = r.StationSummary(("mode",), ("mae",))
    summary.add(
        [
            dict(mode="joint", site="a", arm="base", count=1, mae=2.0),
            dict(mode="joint", site="a", arm="vc90", count=99, mae=4.0),
        ],
        "complete",
    )
    summary.add([dict(mode="joint", site="b", arm="base", count=100, mae=10.0)], "complete")
    row = next(x for x in summary.rows() if x["arm"] == "all")
    assert row["mae"] == 6.5 and row["count"] == 200 and row["sites"] == 2 and row["mae_rows"] == 3


def test_month_year_scales_preserve_lit_step_and_cancel_signed_errors(monkeypatch):
    monkeypatch.setattr(r.c, "WINDOWS", {"early": slice(0, 365), "late": slice(365, 730), "full": slice(0, 730)})
    shape = (730, 48)
    truth = np.zeros(shape)
    predicted = truth.copy()
    predicted[0, :2] = [1.0, -1.0]
    predicted[365, :2] = [2.0, -2.0]
    light = np.zeros(shape, bool)
    light[0, :2] = light[365, :2] = True
    target = r.b.Target(truth, truth, None, None, truth, None)
    raw = dict(h=predicted, dq=predicted)
    levels = [
        dict(
            variable=v, window=w, period="lit", mae=abs(predicted[cut][light[cut]]).mean(), count=int(light[cut].sum())
        )
        for v in r.PROCESSES
        for w, cut in r.c.WINDOWS.items()
    ]
    rows = r.temporal_rows({}, target, raw, light, levels, [])
    h = {v["scale"]: v for v in rows if v["variable"] == "h" and v["segment"] == "full"}
    assert h["step"]["error_abs"] == 1.5
    assert h["day"]["error_abs"] == h["month"]["error_abs"] == h["year"]["error_abs"] == 0


def test_readback_packet_and_profile_change(tmp_path, monkeypatch):
    monkeypatch.setattr(r.b, "N_DAYS", 2)
    monkeypatch.setattr(r.c, "WINDOWS", {"early": slice(0, 1), "late": slice(1, 2), "full": slice(0, 2)})
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    entering = np.tile(reset, (2, 1))
    shape = (2, 48, 11)
    profile_base = np.full(shape, 0.3)
    profile = np.full(shape, 0.4)
    pred_profile = np.full(shape, 0.5)
    pred_base_profile = np.full(shape, 0.45)

    def target(soil):
        roots, h, growth = r.e.root_replay(entering, soil)
        return r.b.Target(h, growth, soil, roots, h, growth)

    a0, a = target(profile_base), target(profile)
    p0, p = target(pred_base_profile), target(pred_profile)
    output = r.b.Output(
        p.h, p.growth, p.profile, p.roots, p.dq, p.transpir, np.ones(shape), pred_profile, np.ones((2, 48))
    )
    packed = r.c.packet(a, output, a0.profile, p0.profile)
    receipt = r.e.save_payload(tmp_path / "arm.npz", packed)
    loaded = r.checked_packet(tmp_path, receipt, a, reset, True, a0)
    base_output = r.b.Output(
        p0.h, p0.growth, p0.profile, p0.roots, p0.dq, p0.transpir, np.ones(shape), p0.profile, np.ones((2, 48))
    )
    base = r.c.packet(a0, base_output)
    light = np.ones((2, 48), bool)
    rows, layer_rows = r.change_rows({}, a, loaded, a0, base, light)
    full = next(row for row in rows if row["window"] == "full" and row["variable"] == "profile")
    np.testing.assert_allclose(full["physical"], 0.1, atol=1e-14)
    np.testing.assert_allclose(full["predicted"], 0.05, atol=1e-14)
    np.testing.assert_allclose(full["error_abs"], 0.05, atol=1e-14)
    assert len(layer_rows) == 33
