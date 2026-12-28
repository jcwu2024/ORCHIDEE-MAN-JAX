"""Cross-version diagnostics must preserve the state clocks and separate all mask differences."""

import numpy as np
import pytest

from research.compact_physics.atlas import compatibility, control, delivery, subdaily, year_exchange


def test_zeros_and_signs_use_the_actual_recorded_field():
    old = {k: np.zeros((1825, 6 if k == "obs" else 1)) for k in compatibility.cache.TARGETS}
    new = {k: v.copy() for k, v in old.items()}
    new["obs"][2, 0] = -0.1
    new["obs"][7, 1] = 0.2
    old["roots"][99, 0] = 1.0
    new["roots"][99, 0] = 0.5
    rows = {}
    compatibility.observe(rows, old, new, 1825)
    assert len(rows) == 20 and rows["GPP"]["zero_mismatch"] == rows["NPP"]["zero_mismatch"] == 1
    assert rows["GPP"]["max_day"] == 1828 and rows["NPP"]["max_day"] == 1833
    assert rows["roots"]["sign_mismatch"] == 0 and rows["roots"]["max_abs"] == 0.5
    assert rows["next_humrel"]["max_day"] == 0


def test_source_clock_and_thermal_events_are_distinct():
    obs = dict(
        clock=np.arange(91, 95),
        temperature=np.array([[275.0], [274.15], [274.14], [275.0]]),
        frozen=np.array([[0.0], [0.0], [0.01], [0.0]]),
        surface=np.array([275.0, 273.0, 275.0, 273.15]),
        gpp=np.array([0.0, 1.0, -0.1, 0.0]),
    )
    assert subdaily.pft_times(obs) == dict(
        pft14_transition=[92, 93], hydro=[93], surface_freeze_point=[92, 94], negative=[93]
    )


def test_liquid_mismatch_does_not_report_freezing():
    phase = dict(
        phase_beyond=3, phase_states={"jan-2000": {"failed": {}}, "2000": {"failed": {"liquid": {"beyond": 3}}}}
    )
    assert delivery.profile_failures(phase) == dict(liquid=3, frozen=0)
    with pytest.raises(ValueError, match="profile"):
        delivery.profile_failures(dict(phase, phase_beyond=4))


def test_missing_consumer_counts_actual_days(monkeypatch, tmp_path):
    obs = np.zeros((18250, 6))
    obs[[0, -1], 0] = [-1e-10, -0.1]
    obs[:, 4] = -100
    monkeypatch.setattr(delivery.phase_long, "read", lambda *args: dict(obs=obs))
    physical = dict(runs=dict(plain={}))
    assert delivery.negative_count(tmp_path, physical, None) == 2
    with pytest.raises(ValueError, match="signed count"):
        delivery.negative_count(tmp_path, physical, dict(signed=dict(counts=dict(negative_gpp=1))))


def test_year_control_rejects_single_bit_and_keeps_exact_boundaries():
    x = np.arange(18250)
    year = year_exchange.window(dict(obs=x))["obs"]
    np.testing.assert_array_equal(year, np.arange(13 * 365, 14 * 365))
    ref = (dict(end=np.array(4.0)), dict(test=year))
    assert year_exchange.control_year(ref, ref)["bits_different"] == 0
    with pytest.raises(ValueError, match="identity intervention"):
        year_exchange.control_year((dict(end=np.nextafter(4.0, 5.0)), ref[1]), ref)


def test_observer_changes_remain_failures_even_with_exact_event_cut():
    old = dict(clock=np.array([48, 96]), x=np.array([0.0, -0.0]))
    new = dict(clock=old["clock"], x=np.array([-0.0, -0.0]))
    changes = control.changed_days(old, new)
    assert list(changes) == ["48"] and np.signbit(changes["48"]["x"]["observed"])
    exact = {"bits_different": 0}
    check = dict(
        prefix_control=dict(bits_different=1),
        entry_control=exact,
        event_control=exact,
        prefix_exact=False,
        changed_days=changes,
        direct_cut={},
    )
    assert not delivery.event_verified(check)
    check["direct_cut"] = dict(previous_days=exact, entry=exact, event=exact)
    assert delivery.event_verified(check)
    assert not delivery.event_verified(dict(check, prefix_exact=True))
    assert not delivery.event_verified(dict(check, event_control={"bits_different": 1}))
    check["direct_cut"]["entry"] = {"bits_different": 1}
    assert not delivery.event_verified(check)


def test_failure_day_comes_from_uninstrumented_daily_fields():
    from types import SimpleNamespace as NS

    obs = NS(
        clock=np.array([48, 96, 144]),
        carbon=NS(valid=np.array([True, False, False])),
        ledger=NS(heat_min=np.array([275.0, 275.0, 250.0])),
    )
    assert control.plain_day(obs, control.locate.PLANT, 1) == 96
    obs.ledger.heat_min[1] = 274.15
    assert control.plain_day(obs, control.locate.HEAT, 1) == 96
    with pytest.raises(ValueError, match="failure day"):
        control.plain_day(obs, control.locate.PLANT, 1)
    with pytest.raises(ValueError, match="failure day"):
        control.plain_day(obs, control.locate.HEAT, 2)


def test_no_imputed_ice_in_failed_years():
    assert delivery.completed_years({}, 1960, "stats") == dict(years_checked=0)
    record = dict(thermal_steps=3, hydro_steps=1, hydro=2.3e-5, thermal=0.01, liquid_gap=1e-10)
    result = delivery.completed_years({"1961": dict(stats=record)}, 1961, "stats")
    assert result["transition_steps"] == 3 and result["positive_ice_steps"] == 1 and result["through_year"] == 1961
    with pytest.raises(ValueError, match="prefix"):
        delivery.completed_years({"1962": dict(stats=record)}, 1962, "stats")
