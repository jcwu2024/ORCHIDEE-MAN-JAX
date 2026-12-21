import numpy as np

from research.monthly_coarse_graining import bridge_budget_report as r


def test_hydrol_end_profile_and_root_fixedpoint():
    dz = np.r_[0.0, np.geomspace(1, 512, 10)]
    mc = np.broadcast_to(np.array([0.057, 0.064, 0.071])[:, None], (3, 11))
    roots = np.broadcast_to(np.r_[0.0, 0.5, 0.5, np.zeros(8)], (3, 11))
    actual = r.physical_end(mc, roots, dz)
    np.testing.assert_allclose(actual["profile"], np.broadcast_to(np.array([0, 0.5, 1])[:, None], (3, 11)), atol=1e-12)
    np.testing.assert_allclose(actual["h"], [0, 0.625, 1], atol=1e-12)
    np.testing.assert_allclose(actual["growth"], [0, 0.5, 1], atol=1e-12)
    np.testing.assert_allclose(actual["fixed"], roots, atol=1e-12)


def score_tables():
    supply, soil = {}, {}
    for seed in (43, 71):
        for site in ("a", "b"):
            for condition in ("free", "day"):
                for mode, mae in (("open", 4), ("penalty", 3), ("closed", 2), ("paired", 3), ("old", 3)):
                    if mode == "old" and condition == "day":
                        continue
                    key = (mode, seed, condition, "late", site)
                    supply[key] = dict(level=float(mae), response=float(mae), zero_response=0.1)
                    if mode in r.c.MODES:
                        # One station worsens, but the mean still improves for
                        # closed vs open. Storage has its distinct mean rule.
                        volume = 1.0 if (mode == "closed" and site == "a") else 5.0 if mode == "closed" else float(mae)
                        soil[key] = dict(level=volume, response=volume, zero_response=0.1)
    return supply, soil


def test_registered_budget_supply_and_storage_gates():
    supply, soil = score_tables()
    rows = r.comparisons(supply, soil, expected=2, minimum=2)
    gate = r.decisions(rows, dict(day=True, free=True), expected=2)
    assert gate["supply_stable"]["closed_vs_old"] and gate["soil_mean_improvement"]["closed_vs_open"]
    assert gate["carbon_feedback"]
    assert not gate["better_zero"]["closed"]
    assert not r.decisions(rows, dict(day=False, free=True), expected=2)["carbon_feedback"]
    del supply["closed", 71, "free", "late", "a"]
    assert not r.decisions(r.comparisons(supply, soil, expected=2, minimum=2), dict(day=True, free=True), expected=2)[
        "carbon_feedback"
    ]


def test_budget_summary_extrema_and_counts_are_preserved():
    rows = [
        dict(site="a", arm="base", count=20, mae=1.0, extreme=4.0, negatives=2),
        dict(site="a", arm="vc90", count=10, mae=3.0, extreme=3.0, negatives=1),
        dict(site="b", arm="base", count=20, mae=9.0, extreme=8.0, negatives=4),
    ]
    all_arms = next(
        rw
        for rw in r.summaries_with_extremes(rows, (), ("mae",), (), ("extreme",), ("negatives",))
        if rw["arm"] == "all"
    )
    assert all_arms["mae"] == 5.5 and all_arms["extreme"] == 8 and all_arms["negatives"] == 7
    assert all_arms["sites"] == 2 and all_arms["count"] == 50


def test_daily_responses_are_within_site_base_and_layers(monkeypatch):
    monkeypatch.setattr(r.c, "WINDOWS", {"early": slice(0, 1), "late": slice(1, 2), "full": slice(0, 2)})
    base = {k: np.zeros(2) for k in r.FIELDS}
    actual = {k: np.array([1.0, -2.0]) for k in r.FIELDS}
    predicted = {k: np.array([1.5, -1.0]) for k in r.FIELDS}
    a = r.e.Output(None, None, None, np.tile([0.1, 0.3], (11, 1)).T, None)
    a0 = a._replace(mc=np.zeros((2, 11)))
    p = {"mc": a.mc + 0.2}
    p0 = {"mc": a0.mc + 0.1}
    rows, layers = r.daily_changes({}, actual, predicted, base, base, a, p, a0, p0)
    full = next(v for v in rows if v["window"] == "full" and v["variable"] == "soil_end")
    assert full["error_abs"] == 0.75
    assert len(layers) == 33
    np.testing.assert_allclose([v["error_abs"] for v in layers], 0.1, atol=1e-12)


def test_raw_receipt_daily_range_and_diagnostic_readback(tmp_path, monkeypatch):
    n = 2
    windows = {"early": slice(0, 1), "late": slice(1, 2), "full": slice(0, 2)}
    monkeypatch.setattr(r.e, "DAYS", n)
    monkeypatch.setattr(r.e, "WINDOWS", windows)
    monkeypatch.setattr(r.c, "WINDOWS", windows)
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    roots = np.tile(reset, (n, 1))
    mc = np.full((n, 11), 0.064)
    width = np.ones(11)
    dz = np.r_[0.0, np.full(10, 2.0)]
    profile = np.ones((n, 48, 11)) * 0.5
    h = np.full((n, 48), 0.625)
    growth = np.full((n, 48), 0.5)
    target = r.e.Output(h, growth, profile, mc, roots)
    pred = r.b.day.Prediction(h, growth, profile, mc, roots, np.zeros_like(mc), h, profile, profile)
    rain = np.full(n, 1.0)
    store = np.array([0.1, 0.2])
    ledger = np.column_stack((store, [0.2, 0.1], [-0.02, 0.1], [0.2, 0.2], [0.0, 0.0], [0.1, 0.1]))
    entry = r.b.State(mc.copy(), roots.copy(), np.full(n, 0.6), np.r_[0.0, store[:-1]])
    values = r.c.budget_values(
        dict(mc=mc, raw_mc=mc, entry_mc=entry.mc, entry_store=entry.store, ledger=ledger, raw_ledger=ledger),
        rain,
        width,
    )
    y = r.b.Output(pred, ledger, mc, ledger, values["residual"], values["imbalance"], values["ground"])
    raw = r.c.packet(target, y, entry)
    receipt = r.e.save_payload(tmp_path / "raw.npz", raw)
    loaded = r.checked_packet(tmp_path, receipt, target)
    np.testing.assert_array_equal(loaded["ledger"], ledger)
    fields = dict(soil_end=mc @ width, **{k: ledger[:, i].copy() for i, k in enumerate(r.b.LEDGER)})
    fields["bare"][:] = 0.05
    rows, ranges = r.balance_rows({}, loaded, rain, width, fields, mc)
    bare = next(v for v in ranges if v["window"] == "full" and v["variable"] == "bare")
    assert bare["final_negative"] == 1 and bare["final_below_teacher_min"] == 1
    assert bare["final_above_teacher_max"] == 1 and bare["shift_max"] == 0
    full = next(v for v in rows if v["window"] == "full")
    np.testing.assert_allclose(full["residual_sum"], loaded["residual"].sum(), atol=1e-12)
    diag = r.diagnostic_rows({}, loaded, target, dz, np.ones_like(h, bool))
    assert all(v["h_internal_mae"] <= 1e-12 and v["profile_internal_mae"] <= 1e-12 for v in diag)
