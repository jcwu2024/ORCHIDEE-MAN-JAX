"""Scope, rejection and whole-site teacher isolation. No external data required."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from research.compact_physics import domain


def forcing():
    return np.arange(1, 97).reshape(2, 48), np.full((2, 48), 285.0), np.zeros((2, 48))


def test_forcing_is_not_a_freeze_diagnosis():
    clock, air, snow = forcing()
    assert domain.forcing_events(clock, air, snow) == []
    snow[0, 40] = 1e-12
    air[0, 2] = 273.15
    events = domain.forcing_events(clock, air, snow)
    assert [(e.reason, e.clock) for e in events] == [("cold_air", 3), ("snowfall", 41)]
    assert all(e.stage == "forcing" for e in events)
    for bad in (np.nan, -1.0):
        snow[1, 20] = bad
        with pytest.raises(ValueError):
            domain.forcing_events(clock, air, snow)
    clock, air, snow = forcing()
    clock[1, 2] += 1
    with pytest.raises(ValueError):
        domain.forcing_events(clock, air, snow)


def test_249_transition_and_zero_area_slot():
    profile = np.full((48, 1, 32, 2), 280.0)
    profile[0, 0, 0, :] = 274.22347395867524
    profile[1, 0, 0, :] = 273.9660264836269
    profile[1, 0, 1, :] = 274.12191667788585
    event = domain.profile_event(profile, 18480)
    assert event.clock == 18482 and event.reason == "soil_temperature"
    assert event.details["threshold_K"] == 274.15
    assert [(p["level"], p["pft"]) for p in event.details["affected"]] == [(1, 1), (1, 14), (2, 1), (2, 14)]
    profile.fill(274.150000001)
    assert domain.profile_event(profile, 0) is None
    profile[0, 0, 31, 0] = 274.15
    assert domain.profile_event(profile, 0).clock == 1
    profile[0, 0, 7, 1] = np.nan
    with pytest.raises(ValueError):
        domain.profile_event(profile, 0)


def test_context_distinguishes_active_water_and_cold_branches():
    ctx = SimpleNamespace(
        hydrol_tides=False,
        hydrol_do_ponds=False,
        hydrol_soil_peat_hydro=False,
        thermosoil_satsoil=False,
        hydrol_agri_peat=False,
        peat_occur=False,
        dyn_peat=False,
        stomate_ok_dgvm=False,
        ok_freeze_cwrr=True,
        hydrol_dyn_nroot_larix=True,
        hydrol_ok_leak=True,
        ok_explicitsnow=True,
        rough_dyn=True,
        fire_disable=True,
        first_step_bundle=SimpleNamespace(
            vegetation=SimpleNamespace(veget_max=[[0] * 13 + [1]], soiltile=[[0, 0, 0, 1, 0, 0]])
        ),
        run_def_values={"READ_TIDE": "TRUE", "PEAT_HYDRO": "TRUE", "OK_FREEZE_THERMIX": "TRUE"},
    )
    h = SimpleNamespace(
        explicit_snow=SimpleNamespace(snowdz=[0]),
        snow=0,
        snow_nobio=0,
        profil_froz_hydro_ns=[0],
        zwt_force=[1e20],
        free_drain_coef=[1],
    )
    assert not domain.context_events(ctx, h, 3)
    ctx.run_def_values["OK_FREEZE_THERMIX"] = "FALSE"
    ctx.first_step_bundle.vegetation.veget_max = [[1] + [0] * 13]
    ctx.hydrol_tides = True
    h.profil_froz_hydro_ns = [0.1]
    h.zwt_force = [1.0]
    h.explicit_snow.snowdz = [0.2]
    assert {e.reason for e in domain.context_events(ctx, h, 6)} == {
        "hydrol_tides",
        "texture",
        "pft_or_soil_tile",
        "disabled_freeze_thermix",
        "imposed_water_table",
        "frozen_water",
        "snow_depth",
    }
    h.profil_froz_hydro_ns = [1.1]
    with pytest.raises(ValueError):
        domain.context_events(ctx, h, 3)


def test_checkify_evidence_excludes_invalid_water_and_late_failures():
    from research.compact_physics.probe import detect

    heat = np.full((1, 48, 1, 32, 2), 280.0)
    surface = np.full((1, 48), 280.0)
    snow = np.zeros((1, 48))
    flood = snow.copy()
    air = surface.copy()
    feasible = np.ones_like(surface, bool)
    data = heat, surface, snow, flood, feasible
    assert detect(data, 48, air, heat[0, 0]) is None
    heat[0, 5] = 274.0
    surface[0, 4] = 273.15
    assert detect(data, 48, air, heat[0, 0]).reason == "surface_temperature"
    snow[0, 3] = 1e-7
    flood[0, 1] = 1e-7
    assert detect(data, 48, air, heat[0, 0]).reason == "flood_flux"
    feasible[0, 1] = False
    with pytest.raises(ValueError, match="water"):
        detect(data, 48, air, heat[0, 0])


def stock(engine, value):
    daily = np.zeros((18250, 10))
    daily[:, 2:4] = value
    daily[:, 6] = daily[0, 7] = 100 * value
    return domain.Series(engine, "same-input", 1, 876000, daily)


def matched():
    from research.monthly_coarse_graining import bridge_cold_audit as audit

    zeros = np.zeros((18250, 10))
    candidate = zeros.copy()
    month = {"beyond": 0, "failed": {}}
    return dict(
        input_identity="same-input",
        full=True,
        through=2010,
        trace_and_regression=True,
        origin=dict(step1=month, day1=month),
        daily=audit.ten(zeros, candidate),
        annual={str(year): dict(january=month, state=month) for year in range(1961, 2011)},
        native_match=True,
        passed=True,
    )


def test_small_stock_delta_does_not_mask_a_state_failure_or_a_different_zero_day():
    from research.monthly_coarse_graining import bridge_cold_audit as audit

    zeros = np.zeros((18250, 10))
    candidate = zeros.copy()
    pair = matched()
    assert domain.pair_events(pair) == []
    pair["annual"]["1966"]["state"] = {"beyond": 1, "failed": {"column.fast.rstruct": {}}}
    with pytest.raises(ValueError, match="physical gate"):
        domain.pair_events(pair)
    pair.update(native_match=False, passed=False)
    assert domain.pair_events(pair)[0].details == {"1966": {"state": ["column.fast.rstruct"]}}
    candidate[8, 0] = 1e-11
    pair.update(daily=audit.ten(zeros, candidate))
    events = domain.pair_events(pair)
    assert events[0].reason == "daily" and events[0].details["zero_mismatch"] == 1
    assert events[0].details["over_days"] == 0 and events[1].reason == "state"
    pair["annual"].pop("1990")
    with pytest.raises(ValueError, match="coverage"):
        domain.pair_events(pair)


def test_context_fallback_does_not_run_compact():
    event = domain.Event("initial", "snow_depth")
    chosen, events = domain.route(
        "same-input", lambda: pytest.fail("no warm trial"), lambda: stock("full_jax", 2), [event]
    )
    assert events == [event] and chosen.first_clock == 1


def test_ten_field_readback_is_not_a_training_cache(tmp_path):
    from research.compact_physics import experiment, replay
    from research.monthly_coarse_graining import hybrid_run
    from research.monthly_coarse_graining.delivery_capture import sha

    days = stock("full_jax", 1).days
    target = tmp_path / "days.npy"
    np.save(target, days, allow_pickle=False)
    rec = dict(
        site="demo",
        usda=3,
        arm="base",
        cold=True,
        mixed=False,
        training_ready=False,
        engine="full_jax",
        input_identity="demo",
        daily=sha(target.read_bytes()),
        first_clock=1,
        last_clock=876000,
        events=[dict(stage="runtime", reason="soil_temperature", clock=18482)],
        missing_targets=list(replay.training.TARGETS[1:]),
        fields=list(hybrid_run.FIELDS),
        receipts=dict(native="example"),
        audit=hybrid_run.audit(days, 0.0),
    )
    experiment.write(tmp_path, rec)
    pin = sha((tmp_path / "run.json").read_bytes())
    row = replay.summary(tmp_path, "demo", pin)
    assert row["engine"] == "full_jax" and row["exit_clock"] == 18482 and not row["training_ready"]
    assert len(row["missing_targets"].split("|")) == 14
    with pytest.raises(ValueError):
        replay.summary(tmp_path, "wrong", pin)
    days[1, 2] = 5
    np.save(target, days, allow_pickle=False)
    with pytest.raises(ValueError):
        replay.summary(tmp_path, "demo", pin)


def test_shallow_layer_uses_both_neighbors():
    from research.compact_physics.sand_review import shallow

    m = dict(pcent=0.8, mcw_mineral=0.045, mcf_mineral=0.0493)
    weights, span, _, supply = shallow(
        np.array([[0.045, 0.045, 0.045], [0.045, 0.045, 0.051], [0.05, 0.05, 0.05]]), np.array([0.0, 1.0, 2.0]), m
    )
    np.testing.assert_allclose(weights, [1 / 12, 3 / 4, 1 / 6])
    np.testing.assert_allclose(span, 0.00344)
    np.testing.assert_allclose(supply, [0, 0.001 / 0.00344, 1], atol=1e-14)


def test_never_accept_a_partial_or_unrelated_native_run():
    ref = stock("full_jax", 2)
    decline = [domain.Event("forcing", "cold_air", 51)]
    for bad in (
        replace(ref, first_clock=51),
        replace(ref, last_clock=875999),
        replace(ref, engine="compact"),
        replace(ref, identity="other"),
        replace(ref, days=ref.days[1:]),
        stock("full_jax", np.nan),
    ):
        with pytest.raises(ValueError):
            domain.route("same-input", lambda: pytest.fail("must not start Compact"), lambda: bad, decline)
    for column, reason in ((7, "establishment"), (1, "carbon")):
        bad = stock("full_jax", 1)
        bad.days[9000, column] = 1.0
        with pytest.raises(ValueError, match=reason):
            domain.route("same-input", lambda: pytest.fail("must not start Compact"), lambda: bad, decline)


@pytest.mark.parametrize("pair", ["daily", "state", "unverified"])
def test_failed_gates_never_supply_a_prefix(pair):
    def rejected():
        gates = matched()
        gates.update(native_match=False, passed=False)
        if pair == "daily":
            gates["daily"].update(over_days=1, first_failed_day=67, max_abs=1.01e-8, passed=False)
        elif pair == "state":
            gates["annual"]["1966"]["state"] = dict(beyond=1, failed={"column.fast.rstruct": {}})
        else:
            gates["full"] = False
        return stock("compact", 1), gates

    result, events = domain.route("same-input", rejected, lambda: stock("full_jax", 2))
    assert result.engine == "full_jax" and events[0].reason == pair
    np.testing.assert_array_equal(result.days, stock("full_jax", 2).days)


def test_success_and_unclassified_failures():
    def unexpected():
        pytest.fail("unexpected fallback")

    result, events = domain.route("same-input", lambda: (stock("compact", 1), matched()), unexpected)
    assert result.engine == "compact" and not events
    for empty in ([], {}, dict(matched(), input_identity="wrong")):
        with pytest.raises(ValueError, match="unbound pair"):
            domain.route("same-input", lambda: (stock("compact", 1), empty), unexpected)

    def corrupt():
        raise ValueError("bad budget")

    with pytest.raises(ValueError, match="bad budget"):
        domain.route("same-input", corrupt, unexpected)

    def cold():
        raise domain.OutOfDomain(domain.Event("runtime", "soil_temperature", 18482))

    result, events = domain.route("same-input", cold, lambda: stock("full_jax", 2))
    assert result.days[0, 2] == 2 and events[0].clock == 18482
    result, events = domain.route("same-input", lambda: (stock("compact", 1), None), lambda: stock("full_jax", 2))
    assert result.engine == "full_jax" and events[0].reason == "unverified"
    assert domain.pair_events(None)[0].reason == "unverified"
    assert domain.pair_events({"full": False})[0].reason == "unverified"


def test_phase_reader_rejects_native_partial_or_replaced_receipts(tmp_path):
    from research.compact_physics import phase_reader
    from research.monthly_coarse_graining import teacher50_store as store

    base = dict(matched(), site="pilot", identity="same-input", selected="compact", phase_beyond=0, events=[])
    pin = store.seal(tmp_path, base)
    assert phase_reader.admitted(tmp_path, pin, "pilot") == base
    for wrong_pin, site in (("0" * 64, "pilot"), (pin, "other")):
        with pytest.raises(ValueError):
            phase_reader.admitted(tmp_path, wrong_pin, site)
    for i, change in enumerate(
        (
            dict(selected="full_jax"),
            dict(phase_beyond=1),
            dict(events=[{"reason": "snowfall"}]),
            dict(identity="other-input"),
            dict(through=1995),
            dict(trace_and_regression=False, passed=False),
        )
    ):
        folder = tmp_path / str(i)
        folder.mkdir()
        rejected = store.seal(folder, {**base, **change})
        with pytest.raises(ValueError):
            phase_reader.admitted(folder, rejected, "pilot")
