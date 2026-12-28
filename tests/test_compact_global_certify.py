"""Receipt and evidence tests. No simulations, station files or scheduler calls."""

import csv
import gzip
import io

import numpy as np
import pytest

from research.compact_physics.global_validation import certify as c
from research.compact_physics.global_validation import compare, synthesis
from research.compact_physics.global_validation import paired_audit as panel


def test_charge_uses_the_allocation_only():
    first = "17767748|CANCELLED by 10341|3063|20|06:12:58|node|0:0|"
    step = "17767748.0|CANCELLED|3064|20|06:12:57|node|0:9|7721256K"
    second = first[:-1].replace("06:12:58", "00:00:00")
    line = "\n".join((first, step, second))
    r = c.accounting(line, c.A)
    assert r["allocated_hours"] == pytest.approx(3063 * 20 / 3600)
    assert r["estimated_cny"] == pytest.approx(0.8508333333)
    assert r["cpu_hours"] == pytest.approx(6 + 12 / 60 + 58 / 3600)
    assert c.seconds("01:02.34") == pytest.approx(62.34)
    assert c.seconds("1-10:01:03") == 34 * 3600 + 63
    assert c.seconds("99:50:02") == 99 * 3600 + 3002
    for token in ("", "12:60:02", "one", "-1", "01:60.01"):
        with pytest.raises(ValueError):
            c.seconds(token)
    for invalid in (
        line + "\n" + first,
        line + "\n" + second.replace("3063", "3010"),
        step,
        first,
        line.replace("3063", "0"),
    ):
        with pytest.raises(ValueError):
            c.accounting(invalid, c.A)
    last = "17769158|COMPLETED|23400|24|4-03:12:11|nodes|0:0||cpu=24"
    both = last + "\n" + last.replace("17769158|", "17769158.0|")
    assert c.accounting(both, c.B)["estimated_cny"] == pytest.approx(7.8)
    for invalid in (both.replace("23400", "23401"), both.replace("COMPLETED", "FAILED"), both.replace("0:0|", "0:9|")):
        with pytest.raises(ValueError):
            c.accounting(invalid, c.B)


def test_stage_cost_not_assigned_to_physics_twice():
    def times(t):
        return dict(cpu_s=t, wall_s=2 * t)

    m = dict(
        rank=4,
        launch="n",
        peak=1,
        time=times(22),
        prepare=times(1),
        execute=dict(plain=times(8), labels=times(9)),
        compile=dict(plain=times(0), labels=times(0)),
    )
    x = dict(job=c.B, status="completed", bytes=42, time=m)
    row = c.timing("any", x, {})
    assert row["remaining_cpu_s"] == 4 and row["labels_execute_wall_s"] == 18
    assert c.summarize_times([row])["hot_recovery"]["remaining_wall_s"]["p50"] == 8
    m["time"] = times(12)
    with pytest.raises(ValueError):
        c.timing("any", x, {})


def test_serialized_annual_cut_has_no_leaks():
    values = np.ones((50, 4))
    chamber = dict(means=values, ends=values[:, :2], annual_flux=values * 365)
    paper = ("test", values, values[-2:, :2], None)
    data = synthesis.year_file(synthesis.series("any", "test", chamber, paper, None, {}))
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(data).decode()), delimiter="\t"))
    r = dict(
        site="any",
        role="test",
        integrated="True",
        paper_annual="True",
        paper_full_annual="",
        full_source="",
        paper_C108="",
        paper_points="200",
        paper_series="4",
    )
    for k in ("AGB", "BGB"):
        for key in ("end", "growth_2010", "net_1996_2010", "net49", "paper_end_delta"):
            r[key + "_" + k] = "1." if key == "end" else "0."
    assert c.validate_years(r, rows) == ("compact", "paper")
    for i, k, v in (
        (35, "clock", "613200"),
        (49, "C108_end_AGB", "7"),
        (0, "paper_end_BGB", "0"),
        (0, "full_total_NPP", "0"),
        (0, "site", "other"),
        (49, "compact_growth_AGB", "1.0"),
    ):
        change = list(rows)
        change[i] = dict(change[i], **{k: v})
        with pytest.raises((ValueError, AssertionError)):
            c.validate_years(r, change)


def test_first_mask_can_follow_a_carbon_excess_without_being_its_cause():
    z = np.zeros((18250, 6))
    ref = z.copy()
    ref[5, 2] = 1
    ref[10, 0] = 1e-9
    ref[10, 4] = 2
    supplied = np.zeros(len(z))
    supplied[9] = 1
    d = {
        k: np.zeros(len(z))
        for k in (
            "carbon.live_carbon",
            "carbon.death",
            "carbon.turnover",
            "ledger.active_roots",
            "ledger.heat_min",
            "carbon.balance",
            "carbon.maintenance_uncut",
        )
    }
    d.update({"obs": z, "clock": np.arange(1, len(z) + 1) * 48, "ledger.water_available": supplied})
    rec = dict(
        seed=1.0,
        status="completed",
        scope="example",
        role="dev",
        roots=0,
        root_switches=0,
        dry_flips=2,
        dry_days=18249,
        match=dict(strict=None, daily=compare.six_fields(ref, z), signs=1, first_zero=11),
    )
    result, events = panel.daily("example", rec, d, ref)
    assert [q["index"] for q in events] == [6, 11]
    assert events[-1]["step"] == 48 and events[-1]["prior_water_light_slots"] == 1
    assert result["pre_zero_excess"] == result["zero_maintenance"] == 1 and result["first_gpp"] is None
    assert (result["first_maintenance"], result["first_stock"]) == (11, 6)
    rec["match"]["first_zero"] = 8
    with pytest.raises(ValueError):
        panel.daily("example", rec, d, ref)


def test_boundary_counts_include_phase_even_if_december_projection_passes():
    ok = dict(fields=1, samples=1, max_scaled=0.0, absolute={"x": 0.0}, failed={}, beyond=0, worst="x")
    fail = dict(
        ok,
        max_scaled=2.0,
        absolute={"x": 2e-8},
        beyond=1,
        failed=dict(x=dict(size=1, max_abs=2e-8, max_scaled=2.0, beyond=1)),
    )
    phase = {str(y): ok for y in range(1961, 2011)}
    pair = dict(annual={k: dict(state=ok) for k in phase}, phase_states=phase)
    phase["1995"] = fail
    m = dict(strict=None, origin_bad=None, jan_bad=None, phase_bad=1, dec_bad=0)
    rec = dict(role="dev", match=m)
    t, rows = panel.states("dev", rec, pair)
    assert (t["records"], t["samples"], t["first_k"], t["phase_dec_at_handoff"]) == (100, 100, 613200, 1)
    assert t["dec_at_handoff"] == 0 and len(rows) == 1
    m["phase_bad"] = 0
    with pytest.raises(ValueError):
        panel.states("dev", rec, pair)
