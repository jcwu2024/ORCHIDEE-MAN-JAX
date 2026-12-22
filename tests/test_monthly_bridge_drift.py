import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_drift as d


def fixture(condition):
    n = 3
    width = np.full(11, 100.0)
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    roots = np.tile(reset, (n, 1))
    h = np.full((n, 48), 0.5)
    mc = np.full((n, 11), 0.1)
    teacher = d.teacher_inputs(h, mc, roots, mc[0], 0.5, reset, np.zeros((n, 48, 11)), width)
    q = np.zeros_like(mc)
    q[:, 0] = [3, -1, 2]
    u = np.zeros_like(mc)
    u[:, 1] = 1
    change = (q - u) / width
    predicted_mc = mc + (change.cumsum(0) if condition == "free" else change)
    predicted_h = h.copy()
    predicted_h[:, 0] = [0.55, 0.45, 0.60]
    predicted_roots = roots.copy()
    predicted_roots[1:, 1:3] = [1, 0]
    if condition == "free":
        entry = (d.prior(mc[0], predicted_mc), d.prior(0.5, predicted_h[:, -1]), d.prior(reset, predicted_roots))
    else:
        entry = teacher.entry_mc, teacher.entry_h, teacher.entry_roots
    pred = d.Prediction(predicted_h, predicted_mc, predicted_roots, *entry, q, u)
    error, proof = d.budget_errors(teacher, pred, width, condition, np.array([True, False, False]), reset)
    return width, reset, teacher, pred, error, proof


def test_free_inventory_exact_signed_contributions_and_day_reset():
    width, reset, t, p, error, proof = fixture("free")
    np.testing.assert_allclose(error.net, [2.0, -2.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(error.soil, [2.0, 0.0, 1.0], atol=1e-12)
    assert proof["daily_layer_max_abs"] < 1e-10 and proof["daily_column_max_abs"] < 1e-10
    cuts = dict(d1=slice(0, 1), d2=slice(0, 2), late=slice(1, 3))
    ledger = d.ledger_rows(dict(condition="free"), error, cuts)
    first, second, late = ledger
    assert first["q_contribution"] == 3 and first["uptake_contribution"] == -1 and first["opposite_sign"] == 1
    assert second["between_cancellation"] == 1 and second["net_contribution"] == 0
    np.testing.assert_allclose(
        [late["start_error"], late["end_error"], late["net_contribution"]], [2, 1, -1], atol=1e-12
    )
    _, _, _, _, day, _ = fixture("day")
    np.testing.assert_allclose(day.entry, 0.0, atol=1e-12)
    np.testing.assert_allclose(day.soil, [2.0, -2.0, 1.0], atol=1e-12)
    with pytest.raises(ValueError, match="continuous carrying"):
        d.ledger_rows(dict(condition="day"), day, cuts)
    with pytest.raises(ValueError, match="water readback"):
        d.budget_errors(t, p._replace(q=p.q + 1), width, "free", np.array([True, False, False]), reset)
    with pytest.raises(AssertionError):
        d.budget_errors(t, p._replace(entry_mc=t.entry_mc), width, "free", np.array([True, False, False]), reset)


def test_fixed_window_boundaries_and_global_next_light_at_day_seam():
    windows = list(d.WINDOWS.values())
    assert [cut.stop for cut in windows[:9]] == list(d.ENDS)
    assert windows[9] == slice(365, 730) and windows[13] == slice(1825, 2190)
    assert d.WINDOWS["early"] == slice(0, 1460) and d.WINDOWS["late"] == slice(1460, 2190)
    swdown = np.zeros((2, 48))
    swdown[1, 0] = 1.0
    light = d.e.next_light(swdown)
    assert light.sum() == 1 and light[0, -1]


def test_window_level_and_same_arm_response_use_lit_mask_and_native_storage():
    width, _, t, p, error, _ = fixture("free")
    light = np.zeros_like(t.h, bool)
    light[:2, 0] = True
    base_t = t
    base_p = p._replace(h=t.h, mc=t.mc)
    rows = d.window_rows({}, t, p, error, light, width, base_t, base_p, dict(first=slice(0, 2), dark=slice(2, 3)))
    first, dark = rows
    np.testing.assert_allclose(first["h_mae"], 0.05)
    np.testing.assert_allclose(first["h_response_mae"], 0.05)
    assert first["h_zero_response"] == 0 and first["root_miss_days"] == 1 and first["root_miss_rate"] == 0.5
    np.testing.assert_allclose(first["soil_response_mae"], 1.0, atol=1e-12)
    assert dark["h_mae"] is None and dark["h_response_mae"] is None


def test_annual_first_wrong_day_and_explicit_no_event():
    rows = d.first_roots({}, np.array([False, True, True, False, False, False]), year=3)
    assert rows[0]["first_wrong_day"] == 2 and rows[0]["wrong_days"] == 2 and rows[0]["observed"] == 1
    assert rows[1]["first_wrong_day"] is None and rows[1]["first_global_day"] is None and rows[1]["observed"] == 0
    entries = [
        dict(
            arm=arm,
            year=1,
            root_miss_rate=0.5,
            wrong_days=1,
            observed=int(i < 2),
            first_wrong_day=i + 1 if i < 2 else None,
        )
        for i, arm in enumerate(d.c.b.ARMS)
    ]
    row = d.site_measures({}, entries, "year", [1], d.ROOT_FIELDS, conditional=("first_wrong_day",))[0]
    assert (
        row["complete"]
        and row["observed"] == 0.4
        and row["first_wrong_day"] == 1.5
        and row["first_wrong_day_arms"] == 2
    )


def test_incomplete_arms_remain_undefined_and_complete_stations_are_equal_weight():
    group = dict(mode="aux", seed=43, condition="free")
    fields = ("h_mae", "h_response_mae")
    entries = [
        dict(arm=arm, window="d1", h_mae=float(i), h_response_mae=None if i == 0 else float(i))
        for i, arm in enumerate(d.c.b.ARMS)
    ]
    a = d.site_measures(dict(**group, site="a"), entries, "window", ["d1"], fields, response=("h_response_mae",))[0]
    b = d.site_measures(dict(**group, site="b"), entries[:-1], "window", ["d1"], fields, response=("h_response_mae",))[
        0
    ]
    assert a["h_mae"] == 2 and a["h_response_mae"] == 2.5 and a["h_response_mae_arms"] == 4
    assert not b["complete"] and b["h_mae"] is None and b["h_response_mae"] is None
    c = dict(a, site="c", h_mae=8.0)
    summary = d.summaries([a, b, c], "window", fields, {43: {"a"}}, 3)
    assert summary[0]["h_mae"] == 5 and summary[0]["h_mae_sites"] == 2
    assert summary[1]["h_mae"] == 2 and summary[1]["sites"] == 1


def test_daily_flux_source_totals_match_inherited_window_packet(monkeypatch):
    width, _, t, p, _, _ = fixture("free")
    monkeypatch.setattr(d.c, "WINDOWS", dict(early=slice(0, 2), late=slice(2, 3), full=slice(0, 3)))
    packet = {
        k: d.c.statistics(a[:, None, :], v[:, None, :])
        for k, a, v in (
            ("q_actual", t.q, p.q),
            ("n_actual", t.q.sum(-1, keepdims=True), p.q.sum(-1, keepdims=True)),
            ("u", t.u, p.u),
            ("u_total", t.u.sum(-1, keepdims=True), p.u.sum(-1, keepdims=True)),
        )
    }
    proof = d.compare_saved_sums(t, p, packet, width, 0.0)
    assert proof["saved_q_sum_max_abs"] <= 1e-12 and proof["source_u_sum_max_abs"] <= 1e-12
    packet["n_actual"][0, 0, d.c.STAT_FIELDS.index("predicted_sum")] += 0.1
    with pytest.raises(ValueError, match="water readback"):
        d.compare_saved_sums(t, p, packet, width, 0.0)


def test_official_early_late_site_comparison_rejects_mismatch():
    row = dict(
        mode="aux",
        seed=43,
        condition="free",
        site="a",
        window="early",
        h_mae=0.1,
        h_response_mae=0.2,
        h_zero_response=0.3,
        soil_mae=4.0,
        soil_response_mae=5.0,
        soil_zero_response=6.0,
    )
    key = ("aux", 43, "free", "a", "early")
    original = {
        (*key, "h"): dict(level=0.1, response=0.2, zero_response=0.3),
        (*key, "soil_end"): dict(level=4.0, response=5.0, zero_response=6.0),
    }
    assert len(d.official_checks([row], original)) == 2
    with pytest.raises(AssertionError):
        d.official_checks([dict(row, h_response_mae=0.21)], original)
    with pytest.raises(ValueError, match="denominator"):
        d.official_checks([], original)


def test_read_subset_authenticates_packet_and_uses_only_header_fields(tmp_path):
    receipt = d.e.save_payload(tmp_path / "little.npz", {"needed": np.ones((2, 11)), "ignored": np.zeros(4)})
    got = d.load_subset(tmp_path, receipt, "little.npz", dict(needed=(2, 11)))
    assert set(got) == {"needed"}
    with pytest.raises(ValueError, match="archived packet"):
        d.load_subset(tmp_path, dict(receipt, sha="false"), "little.npz", dict(needed=(2, 11)))


def test_site_stream_preserves_failed_attempt_and_distinct_free_day_rows(tmp_path, monkeypatch):
    width, reset, teacher, free, _, _ = fixture("free")
    _, _, _, day, _, _ = fixture("day")
    windows = dict(early=slice(0, 2), late=slice(2, 3))
    monkeypatch.setattr(d, "DAYS", 3)
    monkeypatch.setattr(d, "YEAR", 3)
    monkeypatch.setattr(d, "WINDOWS", windows)
    monkeypatch.setattr(d, "PREFIXES", dict(d1=slice(0, 1), late=slice(2, 3)))
    monkeypatch.setattr(d.c, "WINDOWS", dict(**windows, full=slice(0, 3)))
    monkeypatch.setattr(
        d,
        "site_inputs",
        lambda *_: ({a: teacher for a in d.c.b.ARMS}, np.ones((3, 48), bool), reset, np.array([True, False, False])),
    )
    arms = {condition: {a: dict(status="ok") for a in d.c.b.ARMS} for condition in d.c.CONDITIONS}
    arms["free"]["slow_plus"] = dict(status="failed", reason="recorded synthetic failure")
    monkeypatch.setattr(d, "site_ticket", lambda *_: dict(conditions=arms))

    def prediction(_, __, condition, ___, n):
        assert n == 3
        pred = free if condition == "free" else day
        packet = {
            k: d.c.statistics(a[:, None, :], v[:, None, :])
            for k, a, v in (
                ("q_actual", teacher.q, pred.q),
                ("n_actual", teacher.q.sum(-1, keepdims=True), pred.q.sum(-1, keepdims=True)),
                ("u", teacher.u, pred.u),
                ("u_total", teacher.u.sum(-1, keepdims=True), pred.u.sum(-1, keepdims=True)),
            )
        }
        return pred, packet

    monkeypatch.setattr(d, "read_prediction", prediction)
    streams = d.streams_for(tmp_path)
    w, r, ledger, attempts = d.site_run(
        "a", 0, {}, {}, {}, {("aux", 43): (tmp_path, {}, "receipt")}, width, 0.0, streams
    )
    files = {name: stream.close() for name, stream in streams.items()}
    assert len(attempts) == 10 and files["arm_windows"]["count"] == 18 and files["checks"]["count"] == 9
    assert files["ledger_entries"]["count"] == 8
    assert len(r) == 2 and len(ledger) == 2 and all(not x["complete"] for x in ledger)
    assert all(x["complete"] for x in w if x["condition"] == "day")
    assert all(x["soil_mae"] is None for x in w if x["condition"] == "free")
