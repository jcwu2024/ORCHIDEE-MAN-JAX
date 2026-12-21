import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_flux_report as r


def test_comparisons_keep_independent_supply_storage_and_zero_gates():
    supply, soil = {}, {}
    for seed in r.c.SEEDS:
        for site in ("a", "b"):
            for condition in r.c.CONDITIONS:
                for mode, value in (("coupled", 1.0), ("aux", 2.0), ("linked", 1.5), ("old", 4.0)):
                    if mode == "old" and condition == "day":
                        continue
                    key = (mode, seed, condition, "late", site)
                    supply[key] = dict(level=value, response=value, zero_response=0.5)
                    if mode in r.c.MODES:
                        soil[key] = dict(level=value, response=value, zero_response=3)
    gate = r.decisions(r.comparisons(supply, soil, expected=2, minimum=2), expected=2)
    assert gate["supply_stable"]["coupled_vs_aux"] and gate["storage_mean_improvement"]
    assert gate["selected_for_carbon_feedback"] == "coupled" and not gate["better_zero"]["coupled"]
    del supply["coupled", 71, "free", "late", "b"]
    gate = r.decisions(r.comparisons(supply, soil, expected=2, minimum=2), expected=2)
    assert not gate["supply_stable"]["coupled_vs_aux"] and gate["selected_for_carbon_feedback"] == "aux"
    assert gate["storage_mean_improvement"]


def test_flux_packet_recomputes_source_response_and_daily_ledger(tmp_path, monkeypatch):
    c = r.c
    n = 2
    windows = dict(early=slice(0, 1), late=slice(1, 2), full=slice(0, 2))
    monkeypatch.setattr(c, "WINDOWS", windows)
    width = np.arange(1, 12, dtype=float)
    roots = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    us = roots * 0.5
    initial = c.b.State(np.full(11, 0.1), roots, np.array(0.5), np.zeros(c.b.HIDDEN), us)
    mc = np.full((n, 48, 11), 0.1)
    profile = np.full_like(mc, 0.4)
    h = np.full((n, 48), 0.5)
    growth = np.full((n, 48), 0.4)
    daily_roots = np.tile(roots, (n, 1))
    daily_us = np.tile(us, (n, 1))
    entry = c.b.State(np.tile(initial.mc, (n, 1)), daily_roots, h[:, 0], np.zeros((n, c.b.HIDDEN)), daily_us)
    teacher = c.Morning(entry.mc, entry.roots, entry.h, entry.us)
    q = np.full_like(mc, 0.001)
    demand = np.full((n, 48), 0.02)
    demand[:, 1] = -0.02
    uptake = demand[..., None] * roots
    gain = np.full_like(mc, 0.25)
    routed = np.clip(mc + gain * (q - uptake) / width, c.WILT, c.SATURATION)
    water = c.parent.b.Output(
        mc,
        daily_roots,
        h,
        growth,
        profile,
        profile,
        np.ones_like(mc),
        profile,
        np.ones_like(mc),
        np.ones_like(mc),
        np.ones_like(h),
    )
    pred = c.b.Output(water, q, demand, uptake, gain, mc, routed)
    plant = np.zeros((n, 8))
    plant[0, -1] = 1.0
    proof, fields, diagnostic = c.flux_controls(
        pred, entry, daily_us, initial, teacher, plant, roots, width, False, "day"
    )
    proof["first_us"] = c.compare(us, us, "first")
    proof["first"] = {k: c.compare(getattr(pred, k)[0], getattr(pred, k)[0], k) for k in c.b.Output._fields[1:]}
    actual = c.columns(q * 2, q * 2, uptake * 2)
    base_actual = c.columns(q, q, uptake)
    base_raw = c.flux_packet(base_actual, fields, entry, daily_us, diagnostic)
    packet = c.flux_packet(actual, fields, entry, daily_us, diagnostic, base_actual, fields)
    raw = dict(diagnostic_end=profile[:, -1], roots=daily_roots, entry_h=entry.h, h=h, mc=mc[:, -1], entry_mc=entry.mc)
    receipt = c.e.save_payload(tmp_path / "flux.npz", packet)
    out, checks = r.checked_flux(
        tmp_path, receipt, actual, raw, teacher, initial, width, "day", "aux", proof, base_actual, base_raw
    )
    assert len(checks) == 2
    rows, events = r.flux_rows({}, out, n)
    q_resp = next(
        x
        for x in rows
        if x["window"] == "full" and x["variable"] == "q_star" and x["metric"] == "response" and x["layer"] == 1
    )
    np.testing.assert_allclose(q_resp["mae"], 0.001)
    assert q_resp["error_sum"] < 0
    event = next(x for x in events if x["window"] == "full" and x["layer"] == 2)
    assert event["negative_u"] == 1 / 48 and event["gain_mean"] == 0.25
    packet["daily_q_actual"][0, 0] += 1.0
    corrupt = c.e.save_payload(tmp_path / "corrupt.npz", packet)
    with pytest.raises(AssertionError):
        r.checked_flux(
            tmp_path, corrupt, actual, raw, teacher, initial, width, "day", "aux", proof, base_actual, base_raw
        )
