import jax
import numpy as np

from research.monthly_coarse_graining import bridge_nodes_report as r


def table():
    result = {}
    for seed in (43, 71):
        for site in ("a", "b"):
            for condition in ("day", "free"):
                for mode, value in (("split", 2.0), ("linked", 1.0), ("old", 3.0), ("paired", 2.5)):
                    if mode == "old" and condition == "day":
                        continue
                    result[mode, seed, condition, "late", site] = dict(level=value, response=value, zero_response=0.5)
    return result


def test_registered_selection_priority_and_zero_baseline():
    scores = table()
    gate = r.decisions(r.comparisons(scores, expected=2, minimum=2))
    assert gate["selected_for_carbon_feedback"] == "linked"
    assert gate["stable"]["linked_vs_split"] and gate["eligible"]["split"]
    assert not gate["better_zero"]["linked"]
    del scores["linked", 71, "free", "late", "b"]
    gate = r.decisions(r.comparisons(scores, expected=2, minimum=2))
    assert gate["selected_for_carbon_feedback"] == "split" and not gate["eligible"]["linked"]


def test_root_history_separates_daily_support_and_annual_loss_dates(monkeypatch):
    monkeypatch.setattr(r.c, "WINDOWS", dict(early=slice(0, 365), late=slice(365, 730), full=slice(0, 730)))
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    a = np.tile(reset, (730, 1))
    v = a.copy()
    a[20:365, 1:3] = [0, 1]
    v[10:365, 1:3] = [0, 1]
    a[365 + 40 :, 1:3] = [1, 0]
    v[365 + 50 :, 1:3] = [1, 0]
    rows = r.root_history(dict(condition="free"), a, v, reset)
    first = next(x for x in rows if x["window"] == "early" and x["layer"] == 2)
    assert first["first_early"] == 1 and first["timing_bias"] == -10 and first["early_end"] == 10
    late = next(x for x in rows if x["window"] == "late" and x["layer"] == 3)
    assert late["first_late"] == 1 and late["timing_bias"] == 10 and late["late_end"] == 10
    rows = r.root_history(dict(condition="day"), a, v, reset)
    assert all(x["years"] == 0 and x["timing_bias"] is None for x in rows)
    assert next(x for x in rows if x["window"] == "early" and x["layer"] == 2)["early_end"] == 10


def test_compact_raw_packet_and_independent_endpoints(tmp_path, monkeypatch):
    n = 2
    windows = dict(early=slice(0, 1), late=slice(1, 2), full=slice(0, 2))
    monkeypatch.setattr(r.c, "WINDOWS", windows)
    monkeypatch.setattr(r.e, "WINDOWS", windows)
    monkeypatch.setattr(r.e, "DAYS", n)
    dz = np.r_[0.0, 2.0 ** np.arange(10)] * (2000 / 1023)
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    initial = r.b.State(np.full(11, 0.065), reset, np.array(0.5), np.zeros(r.b.HIDDEN))
    nodes = np.full((n, 48, 11), 0.064)
    base_nodes = nodes.copy()
    predicted_nodes = nodes + 0.001
    annual = np.array([True, False])
    actual = jax.device_get(r.c.diagnostic.replay(nodes, dz, reset, annual))
    predicted = jax.device_get(r.c.diagnostic.replay(predicted_nodes, dz, reset, annual))
    target = r.e.Output(actual.h, actual.growth, actual.profile, nodes[:, -1], actual.roots)
    shape = nodes.shape
    pred = r.b.Output(
        predicted_nodes,
        predicted.roots,
        predicted.h,
        predicted.growth,
        predicted.profile,
        predicted.profile,
        np.ones(shape),
        predicted.profile,
        np.ones(shape),
        np.ones(shape),
        np.ones((n, 48)),
    )
    previous = r.e.previous(r.c.water_state(initial), r.c.water_output(pred, True))
    memory = np.ones((n, r.b.HIDDEN))
    entered = r.b.State(*previous, r.c.expected_memory(initial, memory))
    base = dict(mc=nodes, diagnostic=actual.profile, direct=actual.profile)
    raw = r.c.packet(target, nodes, pred, entered, memory, True, base, target, base_nodes)
    receipt = r.e.save_payload(tmp_path / "raw.npz", raw)
    loaded = r.checked_packet(tmp_path, receipt, target, nodes, True, target, base_nodes)
    fn = jax.jit(r.c.diagnostic.profile)
    proof = r.endpoints(loaded["mc"], dz, loaded["diagnostic_end"], fn, fn)
    assert proof["max_abs"] <= 1e-10
    light = np.ones((n, 48), bool)
    width = (dz + np.r_[dz[1:], 0.0]) / 2
    levels, layers = r.level_rows({}, target, loaded, light, width)
    node = next(v for v in levels if v["window"] == "full" and v["variable"] == "node")
    np.testing.assert_allclose(node["mae"], 0.001, atol=1e-12)
    assert node["pred_above"] == 1 and node["wet_switch"] == 0
    assert any(v["variable"] == "profile_cross" and v["mae"] == 0 for v in layers)
    base_output = r.b.Output(
        nodes,
        actual.roots,
        actual.h,
        actual.growth,
        actual.profile,
        actual.profile,
        np.ones(shape),
        actual.profile,
        np.ones(shape),
        np.ones(shape),
        np.ones((n, 48)),
    )
    base_raw = r.c.packet(target, nodes, base_output, entered, memory, True)
    changes, layer_changes = r.response_rows(dict(mode="linked"), target, loaded, target, base_raw, width, light)
    node_response = next(v for v in changes if v["window"] == "full" and v["variable"] == "node")
    np.testing.assert_allclose(node_response["error_abs"], 0.001, atol=1e-12)
    assert any(v["variable"] == "profile" and v["metric"] == "response" for v in layer_changes)


def test_shape_extreme_summary_preserves_counts():
    rows = [
        dict(site="a", arm="base", count=10, rate=0.1, low=1, minimum=0.03, maximum=0.3),
        dict(site="a", arm="vc90", count=10, rate=0.3, low=3, minimum=0.04, maximum=0.4),
        dict(site="b", arm="base", count=20, rate=0.2, low=4, minimum=0.05, maximum=0.2),
    ]
    summary = r.budget_report.summaries_with_extremes(rows, (), ("rate",), ("minimum",), ("maximum",), ("low",))
    all_arms = next(x for x in summary if x["arm"] == "all")
    assert (
        all_arms["rate"] == 0.2 and all_arms["low"] == 8 and all_arms["minimum"] == 0.03 and all_arms["maximum"] == 0.4
    )
