"""Lightweight checks for the annual observer, paired arm and diagnostic attribution."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics import domain, heat_audit, native_cycle, native_response, phase_grad, response, unified
from research.monthly_coarse_graining import teacher50_store as store


def pilot():
    return NS(
        identity="base",
        deck=b"ARJV__00014 = 2.70\nVCMAX25__00014 = 55.0\nVCMAX25__00013 = 70.0\n",
        weather=dict(
            paper=dict(parameter_readback=[55.0, 0.03, 0.1, 66.0], arjv=2.7), effective={"VCMAX25": 55.0, "ARJV": 2.7}
        ),
    )


def test_only_one_parameter_moves_and_no_mutation():
    case = pilot()
    keys = {case.identity}
    for name, scale in (("vcmax25_plus", 1.1), ("vcmax25_minus", 0.9)):
        meta, deck, key = native_response.scenario(case, name)
        keys.add(key)
        assert meta["paper"]["parameter_readback"] == [55.0 * scale, 0.03, 0.1, 66.0]
        assert meta["effective"] == {"ARJV": 2.7, "VCMAX25": 55.0 * scale}
        assert deck.splitlines()[::2] == case.deck.splitlines()[::2]
        assert float(deck.splitlines()[1].split(b"=")[1]) == 55.0 * scale
        assert case.deck == pilot().deck and case.weather == pilot().weather
    assert len(keys) == 3
    with pytest.raises(ValueError):
        native_response.scenario(case, "base")
    case.deck *= 2
    with pytest.raises(ValueError):
        native_response.scenario(case, "vcmax25_plus")


def segment():
    info = dict.fromkeys(
        (
            "runtime",
            "physics",
            "site",
            "identity",
            "base_identity",
            "arm",
            "inputs",
            "reference",
            "campaign_table",
            "deck",
            "parameters",
            "arjv",
        ),
        "x",
    )
    info.update(
        stage="matched_native",
        sources={"native_response.py": "a"},
        previous=["x", "pin"],
        station=["x", "pin"],
        first_clock=1,
        last_clock=87600,
        years=dict.fromkeys(map(str, range(1961, 1966))),
        through=1965,
    )
    return info


@pytest.mark.parametrize(
    "key,value",
    [
        ("identity", "y"),
        ("arm", "other"),
        ("arjv", 2),
        ("first_clock", 0),
        ("first_clock", 2),
        ("last_clock", 87599),
        ("years", {}),
        ("through", 1970),
        ("previous", ["y", "pin"]),
    ],
)
def test_native_arm_rejects_an_unpaired_restart(key, value):
    row = segment()
    native_response.check_segment(row, segment())
    row[key] = value
    with pytest.raises(ValueError):
        native_response.check_segment(row, segment())


def test_segment_start_is_the_first_source_step_after_the_prior_year():
    row = dict(
        segment(),
        first_clock=87601,
        last_clock=175200,
        through=1970,
        years=dict.fromkeys(map(str, range(1966, 1971))),
        previous=["earlier", "pin"],
    )
    native_response.check_segment(row, segment())
    row["first_clock"] -= 1
    with pytest.raises(ValueError, match="clocks"):
        native_response.check_segment(row, segment())


def rollovers(tmp_path, *, damaged=False):
    r = dict(restart=dict(clock=17520, state="dec"))
    for mode in ("observe", "plain", "reload"):
        years = (1962,) if mode == "reload" else (1961, 1962)
        r[mode] = {}
        for year in years:
            clocks = [str((year - 1961) * 17520 + (n * 28 + 1) * 48) for n in range(1, 14)]
            arrays = dict(days=np.ones((365, 10)))
            if mode != "plain":
                arrays.update(qsurf=np.ones(17520))
            if damaged and mode == "reload":
                arrays["qsurf"][0] = 0.0
            r[mode][str(year)] = dict(
                day1="jan",
                final="dec",
                matches=True,
                from_state="dec",
                file=store.saved(tmp_path / f"{mode}-{year}.npz", arrays),
                **dict.fromkeys(clocks, "payload"),
            )
    return r


def test_native_disk_restart_checks_labels_and_every_block(tmp_path):
    record = rollovers(tmp_path)
    assert all(q["passed"] for q in native_cycle.controls(tmp_path, record).values())
    record["plain"]["1961"]["1392"] = "bad"
    assert not native_cycle.controls(tmp_path, record)["plain-1961"]["passed"]
    record["reload"]["1962"]["from_state"] = "other"
    with pytest.raises(ValueError):
        native_cycle.controls(tmp_path, record)


def test_equal_carbon_does_not_validate_changed_process_labels(tmp_path):
    checks = native_cycle.controls(tmp_path, rollovers(tmp_path, damaged=True))
    assert checks["plain-1962"]["passed"] and not checks["reload-1962"]["passed"]


def test_flux_uses_source_clocks_and_reference_scaled_gate():
    ref = {"soilflx": np.array([100.0, 0.0, 0.0, 0.0])}
    a = heat_audit.compare(ref, {"soilflx": ref["soilflx"] + [1.5e-8, 2e-8, 2e-8, 0.0]}, 18790)
    b = heat_audit.compare(ref, {"soilflx": ref["soilflx"] + [1.5e-8, 0.0, 2e-8, 2e-8]}, 18790)
    assert heat_audit.attribution(a, b) == dict(shared=[18792], only_legacy=[18791], only_unified=[18793])
    with pytest.raises(ValueError):
        heat_audit.attribution(a, dict(b, first=1))


def test_displacement_uses_each_engines_own_nominal():
    base = np.zeros((18250, 10))
    full = base.copy()
    full[-1, 2:4] = [2.0, -1.0]
    compact = base + 0.25
    perturb = full + 0.25
    metrics = response.contrast(base, full, compact, perturb)
    assert metrics["native_end"] == metrics["unified_end"] == [2.0, -1.0]
    assert not any(metrics["max_abs_difference"])
    perturb[-1, 3] += 0.125
    assert response.contrast(base, full, compact, perturb)["end_delta"] == [0.0, 0.125]


def test_crossing_phase_band_at_year_end_is_not_proof_of_hydrologic_ice():
    t = np.full((1, 32, 2), 280.0)
    t[0, 0, :] = 274.14474556617404
    low = np.full(365, 278.0)
    low[-1] = t.min()
    with pytest.raises(domain.OutOfDomain) as exc:
        domain.phase_extent(low, t, np.zeros(11), 1990)
    event = exc.value.event
    assert (event.reason, event.clock) == ("icy_year_boundary", 525600)
    assert event.details["max_ice"] == 0.0 and event.details["minimum_K"] == t.min()


def test_perturbed_fallback_reads_all_native_years_and_exposes_no_labels(tmp_path, monkeypatch):
    keys = [str(y) for y in store.YEARS]
    paired = NS(identity="perturbed", ref=dict(years={k: "pin" + k for k in keys}), weather={"seed_gC": 3.0})
    record = dict(
        identity="perturbed",
        base_identity="nominal",
        site="site",
        arm="vcmax25_plus",
        diagnostic=True,
        training_ready=False,
        first_clock=1,
        last_clock=876000,
        full=False,
    )
    events = [domain.Event("runtime", "icy_year_boundary", 525600)]
    calls = []

    def annual(folder, year, weather, expected, previous, stock):
        assert folder == tmp_path / str(year) and weather is paired.weather
        assert expected == "pin" + str(year)
        assert previous == ("-" if year == 1961 else "pin" + str(year - 1))
        assert stock == (0.0 if year == 1961 else 3.0)
        calls.append(year)
        q = np.zeros((365, 10))
        q[:, 6] = 3.0
        q[:, 2] = year
        if year == 1961:
            q[0, 7] = 3.0
        return (
            dict(
                cold=dict(mode="cold_start_no_restart", first_istp=1, initial_carbon=0, first_half_hour_sha="first"),
                initial=stock,
            ),
            q,
            None,
            None,
        )

    monkeypatch.setattr(response.pairs, "native_year", annual)
    monkeypatch.setattr(response.audit, "checked", lambda path, pin: None)
    sources = {k: tmp_path / k for k in keys}
    with pytest.raises(ValueError, match="matched intervention"):
        response.fallback(tmp_path, dict(record, identity="nominal"), paired, sources, events)
    assert not calls
    response.fallback(tmp_path, record, paired, sources, events)
    assert calls == list(store.YEARS) and not record["trajectory_passed"] and "batch" not in record
    token = store.seal(tmp_path, record)
    chosen = unified.selected(tmp_path, token)
    assert chosen.engine == "full_jax" and chosen.identity == "perturbed"
    np.testing.assert_array_equal(chosen.days[:, 2], np.repeat(store.YEARS, 365))
    with pytest.raises(ValueError, match="no released"):
        unified.example(tmp_path, tmp_path, token, last=2010)


def test_phase_diagnostics_start_on_day_two():
    a = np.zeros((729, 3), dtype=int)
    b = a.copy()
    b[384, 1] = 1
    assert phase_grad.compare_events(a, b) == dict(thermal=[], hydro=[386], surface=[])


def test_legacy_derivative_summary_stops_before_the_first_phase_event():
    from research.compact_physics import legacy_grad

    data = np.zeros((4, 7, 6))
    data[0, 2, 1] = 0.01
    data[2, 4, 0] = 1.0
    prefix = legacy_grad.first_year(data, phase_grad.PREFIXES)
    result = legacy_grad.breakdown(prefix, np.zeros_like(prefix))
    assert result["misses"][0] == [0, 0, 1] and result["gap"]["misses"] == 1
    with pytest.raises(ValueError, match="D5 checkpoints"):
        legacy_grad.first_year(data, [7, 28, 367])


def test_archive_peak_keeps_true_clock_and_daily_label_phase():
    from research.compact_physics import legacy_labels

    origin = dict(clock=np.array([17520, 17568]), gsmean=np.zeros((2, 48)), roots=np.zeros((2, 11)))
    observed = {k: v.copy() for k, v in origin.items()}
    observed["gsmean"][0, 47] = 1e-8
    observed["gsmean"][1, 0] = -2e-8
    observed["roots"][0, 1] = 3e-8
    peaks = legacy_labels.locate(origin, observed)
    assert peaks["gsmean"]["above_absolute"] == 1 and peaks["gsmean"]["clock"] == 17521
    assert peaks["roots"]["day"] == 365 and peaks["roots"]["clock"] is None
    assert legacy_labels.locate(origin, origin) == {}


def test_native_profile_windows_do_not_reset_layer_or_source_time():
    from research.compact_physics import native_profiles

    year = 1970
    origin = (year - 1961) * 17520
    v = np.zeros((1825, 48, 11))
    v[4 * 365 + 1, 0, 2] = 2e-8
    v[-1, 47, 3] = -2e-8
    fields = dict(shumdiag=v, stempdiag=np.zeros_like(v), clock=87600 + 48 * np.arange(1, 1826))
    old = native_profiles.extract(fields, year)
    now = {k: np.zeros_like(x) for k, x in old.items()}
    ref = {k: x.copy() for k, x in now.items()}
    ref["shumdiag"][-1, 3] = -2e-8
    a, b = native_profiles.positions(old, now, ref, origin)
    assert (a["day"], a["clock"], a["layer"]) == (2, origin + 49, 3)
    assert (b["day"], b["clock"], b["layer"]) == (365, origin + 17520, 4)
    assert a["legacy_excess"] and not a["unified_excess"]
    assert b["unified_excess"] and not b["legacy_excess"]


def test_only_pinned_research_pairs_can_supply_examples(tmp_path):
    with pytest.raises(ValueError, match="pinned"):
        unified.selected(tmp_path, None)
    record = dict(selected="full_jax", passed=False, events=[{"reason": "snowfall"}])
    pin = store.seal(tmp_path, record)
    with pytest.raises(ValueError, match="no released"):
        unified.example(tmp_path, tmp_path, pin, last=1995)


def test_year_boundary_diagnostic_excludes_ice_and_forbids_a_released_trajectory():
    from research.compact_physics import response_boundary

    event = dict(stage="runtime", reason="icy_year_boundary", clock=525600, details=dict(year=1990, max_ice=0.0))
    rejected = dict(
        selected="full_jax",
        trajectory_passed=False,
        full=False,
        training_ready=False,
        events=[event],
        runs=dict(plain=dict(active=1990)),
    )
    assert response_boundary.rejected_year(rejected) == 1990
    for key in ("trajectory_passed", "training_ready", "full", "response", "batch"):
        with pytest.raises(ValueError, match="stopped"):
            response_boundary.rejected_year(dict(rejected, **{key: True}))
    event["details"]["max_ice"] = 1e-14
    with pytest.raises(ValueError, match="hydrological ice"):
        response_boundary.rejected_year(rejected)


def test_annual_clock_uses_the_actual_previous_december():
    assert native_cycle.previous_clock(1962) == 17520
    assert native_cycle.previous_clock(1991) == 525600
    with pytest.raises(ValueError):
        native_cycle.previous_clock(1961)
    with pytest.raises(ValueError):
        native_cycle.previous_clock(2011)


def test_capacity_readback_is_restricted_to_the_unfrozen_branch():
    from research.compact_physics import response_capacity as cap

    def profile(moisture):
        water = np.full(32, 0.2)
        water[11:] = moisture
        return dict(
            mc=np.r_[np.full(10, 0.2), moisture],
            layer=water,
            temperature=np.full((32, 2), 281.0),
            capacity=np.full((32, 2), 500000.0) + cap.th.WATER_CAPA * water[:, None],
        )

    a, b = profile(0.2), profile(0.2 + 1.5e-10)
    result = cap.water_term(a, b)
    assert {row["level"] for row in result["excess"]} == set(range(12, 33))
    assert len(result["excess"]) == 42 and result["residual"] < 1e-9
    b["temperature"][0, 1] = cap.BAND
    with pytest.raises(ValueError, match="warm finite"):
        cap.water_term(a, b)


def test_corrupt_station_link_refuses_to_read_a_prefix(tmp_path):
    folder = tmp_path / "pair"
    folder.mkdir()
    pair = store.seal(folder, dict(candidate="physical", candidate_sha="1" * 64))
    token = store.seal(tmp_path, dict(physical=["physical", "2" * 64], pair=["pair", pair]))
    with pytest.raises(ValueError, match="physical link"):
        unified.example(tmp_path, tmp_path, token, last=2010)
