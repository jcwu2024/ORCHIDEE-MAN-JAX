"""Lightweight guards for diagnostic clocks and restricted D9 provider bindings."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics import domain, scope, unified
from research.compact_physics.atlas import consumer, delivery, replay, sensor, source, thaw


def test_daily_contribution_uses_positive_branch_and_own_opening_stock():
    native = np.zeros((730, 10))
    compact = np.zeros_like(native)
    native[0, 7] = compact[0, 7] = 4
    native[0, 0:2] = [10, 7]
    native[0, 4:6] = [2, 1]
    native[0, 8] = 1
    compact[0, 0:2] = [8, 5]
    compact[0, 4:6] = [2, 1]
    compact[0, 8] = 2
    native[365, 0:2] = [3, 1]
    native[365, 4] = 2
    compact[365, 0] = -1
    compact[365, 4] = -1
    compact[366, 0:2] = [5, 3]
    compact[366, 4:6] = [1, 1]
    native[367, 0] = -0.01
    native[367, 4] = -0.01
    for x in (native, compact):
        x[:, 6] = np.cumsum(x[:, 1] + x[:, 7] - x[:, 8] - x[:, 9])
    full = replay.contributions(native, compact, 1961)
    second = replay.contributions(native, compact, 1962)
    assert full["total"]["net_gC_m2"] == -1 and second["total"]["net_gC_m2"] == 2
    assert second["native_positive_only"]["net_gC_m2"] == -1
    assert second["compact_positive_only"]["net_gC_m2"] == 3
    assert second["same_branch"]["days"] == 363
    assert second["ledger_residual"] == full["ledger_residual"] == 0


def test_first_gate_records_zero_mismatch_even_below_amplitude_check():
    ref = np.zeros((370, 10))
    test = ref.copy()
    test[365, 0] = 1e-12
    test[366, 1] = 1e-8
    test[367:369, 1] = 2e-8
    names = list(replay.audit.ten(ref, test)["by_field"])
    details = replay.onset(ref, test, names)
    assert details["first"]["zero_mismatch"] and not details["first"]["exceeded"]
    assert details["first"]["year"] == 1962 and details["first"]["day"] == 1
    assert details["by_field"][names[1]]["days"] == 2
    assert details["by_field"][names[1]]["first"]["day"] == 3
    assert replay.onset(ref, ref, names)["first"] is None
    with pytest.raises(ValueError):
        replay.onset(ref, test, names[::-1])


def test_legacy_prefix_summary_keeps_failed_boundaries():
    ok = dict(beyond=0)
    bad = dict(beyond=3)
    with pytest.raises(ValueError):
        delivery.prefix_summary(dict(day1=ok))
    assert delivery.prefix_summary({"step1": ok, "day1": bad, "1961": bad}) == dict(
        legacy_boundaries=3, legacy_outside=2, legacy_first_outside="day1"
    )


def test_phase_writes_are_compared_to_following_reads_not_same_clock():
    data = dict(clock=np.arange(12, 17))
    for left, right in [
        ("liquid", "old_liquid"),
        ("moisture", "old_mc"),
        ("roots", "old_roots"),
        ("us", "old_us"),
        ("exit_humrel", "humrel"),
        ("exit_qsurf", "qsurf"),
    ]:
        data[left] = np.arange(5, dtype=float)
        data[right] = np.arange(5, dtype=float) - 1
    assert not thaw.transfers(data)["bits_different"]
    data["old_liquid"][3] += 0.1
    assert thaw.transfers(data)["bits_different"]


def test_end_and_increment_errors_use_distinct_bases():
    ref = np.arange(100, dtype=float).reshape(50, 2)
    trial = ref.copy()
    trial[1:, :] += 1.0
    r = dict(
        annual_ends_native=ref,
        annual_ends_compact=trial,
        selected="full_jax",
        end_difference=[1.0, 1.0],
        compact_five_year=np.r_[trial[4:5], trial[5:] - trial[:-5]],
        reference_five_year=np.r_[ref[4:5], ref[5:] - ref[:-5]],
    )
    rows = list(delivery.trajectories("test", r))
    assert rows[1]["year"] == 1962 and rows[1]["agb_increment_difference"] == 1.0
    assert rows[-1]["agb_increment_difference"] == 0.0 and rows[-1]["bgb_difference"] == 1.0
    assert rows[3]["agb_rolling_five_difference"] == ""
    assert rows[5]["agb_rolling_five_difference"] == 1.0 and rows[6]["agb_rolling_five_difference"] == 0.0
    with pytest.raises(ValueError):
        list(delivery.trajectories("test", dict(r, annual_ends_native=ref[1:])))


def test_local_bindings_are_not_a_training_roster():
    assert set(scope.ATLAS).isdisjoint((*scope.D5, *scope.D6))
    assert len(scope.CASES) == len(set(scope.CASES)) == len(scope.D5) + len(scope.D6) + len(scope.ATLAS)
    for s, (name, pin) in scope.ATLAS.items():
        assert name.startswith("native-" + s + "-") and len(pin) == 64
        assert scope.campaign(s) == "expand_837c9fb5"
        cold = domain.Event("forcing", "snowfall", 25)
        assert unified.preflight(NS(site=s, forcing=lambda: ([cold], {})))[0] == [cold]
    with pytest.raises(ValueError):
        scope.campaign("319.0-057.0")


def test_hybrid_probe_rejects_modified_functions(monkeypatch):
    monkeypatch.setattr(source.subprocess, "check_output", lambda *args, **kwargs: b"raise AssertionError")
    with pytest.raises(ValueError, match="unreviewed reader"):
        consumer.reader(NS(train={}))


def test_balance_gate_and_numerical_boundary_can_not_promote_a_probe():
    done = dict(
        forward_completed=True,
        through=2010,
        audit=dict(days=18250, last_clock=876000),
        minimum_K=274.0,
        negative_gpp=0,
        end=[7.0, 2.0],
    )
    assert delivery.probe(done)["route"] == "needs_pair"
    event = dict(reason="leaf_floor", clock=48 * 365 + 48)
    with pytest.raises(ValueError, match="ambiguous"):
        delivery.probe(dict(done, event=event))
    check = delivery.probe(dict(event=event, forward_completed=False, through=1961))
    assert check["route"] == "requires_full"
    assert (check["exit_year"], check["exit_day"], check["exit_step"]) == (1962, 1, 48)


def test_deficit_flag_is_not_deduced_from_any_small_negative_water_gap():
    dz = 0.75
    low = 0.057
    excess = np.array([0.0, 0.1e-8, 1e-8, 10e-8])
    reconstructed, flag, uncertain = sensor.shortage(low - excess * dz / 4000.0, dz)
    np.testing.assert_allclose(excess, reconstructed, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(uncertain, [False, False, True, False])
    np.testing.assert_array_equal(flag[~uncertain], [False, False, True])
