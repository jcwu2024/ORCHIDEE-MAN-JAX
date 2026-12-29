"""Small process contracts only, no site simulation or compilation of a scan."""

from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

from jax_orchidee.driver.domain import PaperPointForcingCache
from research.compact_physics import activity, snow
from research.compact_physics.winter import (
    access_check,
    after,
    annual,
    chain,
    clocks,
    column,
    compare,
    contrast,
    effects,
    findings,
    forcing,
    layer_check,
    leaf_check,
    longterm,
    matched,
    midday,
    paired,
    phase_check,
    radiation,
    review,
    snow_check,
    solar,
    surface_check,
    thermal,
    viewer,
    warm_check,
)


def test_baseline_compares_flat_daily_fields_without_renaming_or_losing_bits():
    data = {"carbon.gpp": np.array([0.0]), "obs": np.zeros((1, 6))}
    a = column.baseline_fields(data, terminal={"x": np.array([1.0])})
    b = column.baseline_fields(data, terminal={"x": np.array([1.0])})
    assert set(a) == {"carbon.gpp", "obs", "terminal.x"}
    assert column.control.delta(a, b)["bits_different"] == 0
    b["carbon.gpp"] = -b["carbon.gpp"]
    assert column.control.delta(a, b)["bits_different"] == 1
    with pytest.raises(ValueError):
        column.baseline_fields(a, terminal={"x": np.zeros(1)})


def test_window_coverage():
    for name, (end, a, b) in column.WINDOWS.items():
        spans = list(column.checkpoints((a - 1) // 48, b // 48, end))
        assert [x for lo, hi, _ in spans for x in range(lo, hi)] == list(range(1, end)), name
        assert not any(lo // 365 != (hi - 1) // 365 for lo, hi, _ in spans)
        assert any(lo * 48 < a <= hi * 48 and seen for lo, hi, seen in spans)
        assert any(lo * 48 < b <= hi * 48 and seen for lo, hi, seen in spans)


@pytest.mark.parametrize("name", (*after.CASES, "repeat"))
def test_suffix_binds_its_own_cold_prefix_and_year(name):
    x = dict(site="249.0-113.0", name=name, weather=[dict(year=y) for y in range(1961, 2011)], parameters=[1.0])
    prior = dict(
        input=dict(x, weather=x["weather"][: 31 if name == "plus" else 2]),
        arm=name,
        finished=True,
        code=after.REPEAT if name == "repeat" else after.PRIOR,
        ctrl_exact=True,
        release=False,
    )
    n = after.bind(prior, x)
    steps = after.suffix(n, after.END)
    assert n == column.WINDOWS[name][0] and sum(hi - lo for lo, hi in steps) == after.END - n
    assert any(lo == 35 * 365 and hi == lo + 28 for lo, hi in steps)
    assert all(hi - lo in (28, 1) and lo // 365 == (hi - 1) // 365 for lo, hi in steps)
    with pytest.raises(ValueError, match="span"):
        after.suffix(n + 1, after.END)
    for key, bad in (("site", "249.0-115.0"), ("name", "warm"), ("parameters", [1.1])):
        with pytest.raises(ValueError):
            after.bind(prior, dict(x, **{key: bad}))
    for key, bad in (("finished", False), ("code", "legacy"), ("ctrl_exact", False)):
        with pytest.raises(ValueError):
            after.bind(dict(prior, **{key: bad}), x)


def test_move_keeps_the_forcing_vector_together_and_rejects_precipitation():
    def example(offset):
        fields = {k: (np.arange(1460.0) + offset + i)[:, None, None] for i, k in enumerate(forcing.source.RAW)}
        fields["Rainf"][:] = fields["Snowf"][:] = 0
        return PaperPointForcingCache(**fields, Areas=None, contfrac=None, Height_Lev1=2, Height_Levuv=10)

    a, b = example(0), example(90)
    r = forcing.transpose(a, b)
    for k in forcing.source.RAW:
        np.testing.assert_array_equal(getattr(r, k)[-24:], getattr(b, k)[60:84])
        np.testing.assert_array_equal(getattr(r, k)[:-24], getattr(a, k)[:-24])
    jan = forcing.repeat_cold(b)
    for k in forcing.source.RAW:
        np.testing.assert_array_equal(getattr(r, k)[-1], getattr(jan, k)[3])
        np.testing.assert_array_equal(getattr(jan, k)[:12], getattr(b, k)[80:92])
        np.testing.assert_array_equal(getattr(jan, k)[12:], getattr(b, k)[12:])
    b.Rainf[91] = 0.002
    with pytest.raises(ValueError, match="wet January"):
        forcing.repeat_cold(b)
    assert a.Tair[-1].item() == 1459
    b.Snowf[64] = 0.001
    with pytest.raises(ValueError):
        forcing.transpose(a, b)


def test_full_depth_zero_and_shallow_nodes():
    dz = np.r_[0.0, np.full(10, 200.0)]
    g = NS(dz=dz, zz=np.cumsum(dz))
    with jax.disable_jit():
        raw = activity.hy.hydrol_nroot_from_humcste(humcste=[0.8], dz_mm=dz, zz_mm=g.zz)[0, 0]
        site = NS(water=g, initial_roots=raw / raw.sum())

        def roots(z):
            return np.asarray(activity.annual_roots(site, np.asarray(z)))

        np.testing.assert_array_equal(roots(0.0), raw)
        np.testing.assert_array_equal(roots(0.2), 0)
        np.testing.assert_array_equal(roots(0.4), np.eye(11)[1])
        assert np.count_nonzero(roots(np.nextafter(0.4, 1.0))) == 2
        np.testing.assert_array_equal(roots(3.0), site.initial_roots)


def test_altcalc_last_thawed_node_and_each_day_two_reset():
    z = np.arange(1, 33, dtype=float) / 10
    site = NS(heat=NS(znt=z))
    p = np.full((1, 32, 2), 280.0)
    with jax.disable_jit():
        init = activity.initialize(site, p, np.zeros((1, 2)))
        full = activity.update(site, p, init, 1)
        np.testing.assert_array_equal(full.altmax, z[-2])
        p[:, 3] = 273.15
        cold = activity.update(site, p, full, 2)
        np.testing.assert_array_equal(cold.altmax, z[2])
        np.testing.assert_array_equal(cold.altmax_lastyear, z[-2])
        p[:, 0] = 273.15
        second = activity.update(site, p, cold, 2)
        np.testing.assert_array_equal(second.altmax_lastyear, z[2])
        np.testing.assert_array_equal(second.altmax, 0.0)
        jan = activity.initialize(site, p, cold.altmax)
        np.testing.assert_array_equal(jan.altmax, z[2])
        np.testing.assert_array_equal(jan.alt, 0)
        np.testing.assert_array_equal(jan.altmax_ind, 3)


def test_snow_optics_use_the_two_selected_deck_rows():
    values = {
        "TCST_SNOWA": "10",
        "CONDVEG_SNOWA": "1e20",
        "MIN_WIND": "0.1",
        "ALB_ICE__00001": "0.6",
        "ALB_ICE__00002": "0.2",
        "SNOWCRI_ALB": "10",
    }
    for name in ("ALB_LEAF", "SNOWA_AGED", "SNOWA_DEC"):
        for band in ("VIS", "NIR"):
            values[f"{name}_{band}__00001"] = "0.45"
            values[f"{name}_{band}__00014"] = "0.0"
    result = snow.optics(values)
    np.testing.assert_array_equal(result["albedo"]["snowa_dec_vis"], [0.45, 0.0])
    assert result["cri"] == 10
    with pytest.raises(ValueError):
        snow.optics(dict(values, CONDVEG_SNOWA="0.8"))


def test_snow_mass_and_cover_are_restart_constraints_and_skin_uses_current_layers():
    with jax.disable_jit():
        initial = snow.hy.explicitsnow_initialize_zero_state(kjpindex=1)
        site = NS(snow={k: getattr(initial, k) for k in snow.LAYERS} | {"optics": {}})
        pack = snow.origin(site, NS(fast=NS(soil=NS(ae=0.0))))
        bare = NS(frac_snow_veg=np.zeros(1), frac_snow_nobio=np.zeros((1, 1)))
        assert snow.consistent(pack, bare)
        np.testing.assert_array_equal(pack.gtemp, 0.0)
        assert snow.skin(np.asarray(274.0), pack) == 274
        layers = pack._replace(snowdz=np.array([[0.001, 0.0, 0.0]]), snow=np.array([0.05]))
        frac = snow.cv.condveg_frac_snow(
            snow=layers.snow,
            snow_nobio=layers.snow_nobio,
            snowrho=layers.snowrho,
            snowdz=layers.snowdz,
            ok_explicitsnow=True,
        )
        assert snow.consistent(layers, frac)
        assert not snow.consistent(layers, bare)
        assert not snow.consistent(layers._replace(snow=layers.snow * 2), frac)
        assert snow.skin(np.asarray(274.0), layers) == 273.15
        assert snow.skin(np.asarray(272.0), layers) == 272


def test_prefix_is_mandatory_and_clock_bound(monkeypatch):
    state = {"x": np.ones(1)}

    def restored(values, clock, prototype, *, within_day=False):
        assert values.keys() == state.keys() and within_day
        return state

    monkeypatch.setattr(activity, "restore", restored)
    data = {"state.x": state["x"]}
    for i, k in enumerate(midday.cp.c.CompactCarbonForcing._fields):
        data["prefix." + k] = np.ones((25,) if i < 3 else (25, 11))
    _, flux = midday.decode(data, 9529, state)
    assert flux.stempdiag.shape == (25, 11)
    with pytest.raises(ValueError, match="partial day"):
        midday.decode(data, 9530, state)
    data["prefix.gpp"][0] = np.nan
    with pytest.raises(ValueError, match="partial day"):
        midday.decode(data, 9529, state)


def test_snow_restart_cuts_respect_source_window_and_keep_other_snow():
    ends = np.arange(198, 226) * 48
    m = np.zeros((28, 48))
    m[1, 24:47] = 0.1
    m[12, 1] = 0.01
    events, other = midday.cuts(m, ends, 9457, 9600)
    np.testing.assert_array_equal(events[[0, -1]], [[1, 24], [1, 46]])
    np.testing.assert_array_equal(other, [48 * 209 + 2])
    m[1, 29] = 0.0
    with pytest.raises(ValueError, match="one short"):
        midday.cuts(m, ends, 9457, 9600)


@pytest.mark.parametrize("n", [1, 25, 42, 47])
def test_midday_continuation_calls_physics_only_on_missing_slots(n):
    calls = []

    def make(value):
        return midday.cp.c.CompactCarbonForcing(*[value] * 5)

    def interval(state, row):
        calls.append(int(row))
        return state + row, (make(-row), row)

    with jax.disable_jit():
        rows = midday.jnp.arange(1.0, 49.0)
        (end, frozen), output = midday.continue_day(
            interval, rows[:n].sum(), rows[n - 1], make(rows[:n]), rows, midday.jnp.asarray(n)
        )
        with pytest.raises(midday.checkify.JaxRuntimeError, match="bad prefix"):
            midday.continue_day(interval, rows[:n].sum(), rows[n - 1], make(rows[:n]), rows, midday.jnp.asarray(n - 1))
    assert calls == list(range(n + 1, 49))
    assert end == rows.sum() and frozen == 48
    np.testing.assert_array_equal(output.gpp, np.r_[np.arange(1, n + 1), -np.arange(n + 1, 49)])


def test_supply_ledger_counts_depletion_once_and_detects_double_count():
    # 0.10 mm snow lost to melt, 0.03 to sublimation. Demand exceeds
    # snow by 0.02, already included in the 0.05 tile charge.
    x = {k: np.zeros(1) for k in "wet transpir runoff drainage store_in store_out precip_snow rain".split()}
    x.update(mc=np.array([[0.15]]), previous_mc=np.array([[0.10]]), rootsink=np.zeros((1, 1)))
    x.update(
        {
            k: np.array([v])
            for k, v in dict(
                ground=0.10,
                melt=0.10,
                snow_mass=0.0,
                previous_snow=0.13,
                vevapsno=0.03,
                ae=0.05,
                potential_sub=0.05,
                subsinksoil=0.02,
                bare_charge=0.03,
            ).items()
        }
    )
    assert max(map(abs, compare.balance(x, np.ones(1)).values())) < 1e-15
    x["bare_charge"] = x["ae"]
    changed = compare.balance(x, np.ones(1))
    assert changed["combined"] == pytest.approx(0.02)
    assert changed["soil"] < 1e-15


def test_small_daily_zero_change_and_exact_event_do_not_hide_inside_tolerance():
    a = np.zeros((730, 10))
    b = a.copy()
    b[1, 0] = -1e-17
    b[364, 2] = 5e-9
    day = compare.daily(a, b, 1)
    assert day["over"] == 0 and day["zero_gpp_errors"] == 1
    assert day["annual"]["growth_peak"] == [5e-9, 0]
    k = np.array([48, 49])
    assert compare.compare(np.array([0, 1]), np.array([0, 2]), k)["first"] == 49
    assert compare.compare(np.zeros(2), np.array([1e-8, 1.01e-8]), k)["first"] == 49


def test_thermal_account_distinguishes_skin_cap_storage_and_rain_heat():
    # Empty column at equilibrium, then an isolated rain heat input.
    keys = (
        "snow_mass melt subsinksoil vevapsno potential_sub maxmass soilcap_in soilflx_in "
        "netrad sensible latent_flux temp_sol_add phpsnow pgflux surfheat_incr coldcont_incr "
        "snowflx uncovered_flx soilflx snowcap uncovered_cap soilcap cover precip_snow rain"
    )
    x = {name: np.zeros(3) for name in keys.split()}
    for name in "skin_in skin_begin skin_energy temp_air gtemp surface".split():
        x[name] = np.full(3, 274.15)
    x.update(clock=np.arange(1, 4), frozen=np.zeros((3, 11)), temperature=np.full((3, 32), 274.15))
    for name in "previous_snowdz snowdz density snowtemp snowliq snowheat melt_by_layer refreeze_by_layer".split():
        x[name] = np.zeros((3, 3))
    x["rain"][1] = 0.1
    x["pgflux"][1] = x["phpsnow"][1] = 0.1 * 4218 / 1800
    assert thermal.heat(x)["energy_checks"]
    x["phpsnow"][1] = 0
    assert not thermal.heat(x)["energy_checks"]
    x["phpsnow"][1] = x["pgflux"][1]
    x["snowdz"][1, 0] = 0.004
    assert thermal.heat(x)["branch_errors"]["skin"] == 1
    x["surface"][1] = 273.15
    assert thermal.heat(x)["energy_checks"]
    x["skin_begin"][2] = x["surface"][1]
    assert thermal.heat(x)["branch_errors"]["retained_energy_temperature"] == 1


def test_carry_bytes_and_no_carbon_injection_at_year_two():
    a = np.zeros((3, 2), dtype=float)
    b = a.copy()
    b[1, 0] = -0.0
    assert clocks.spans(np.arange(17520, 17523), clocks.changed(a, b)) == [[17521, 17521]]
    x = np.zeros((366, 10))
    x[0, 7] = 1.0
    x[:, 6] = 1.0
    assert findings.budget(x)["all_ok"]
    x[-1, 6] += 0.01
    assert not findings.budget(x)["all_ok"]
    x[-1, 7] = 0.01
    with pytest.raises(ValueError, match="carbon source"):
        findings.budget(x)


def test_historical_control_cannot_inherit_optics_kwargs():
    from collections import namedtuple

    site = namedtuple("Site", "snow")
    layers = {key: np.zeros((1, 3)) for key in snow.LAYERS}
    current, old = matched.control_sites(dict(site=site(layers), optics={"cri": 1.0}))
    assert old.snow is layers and set(old.snow) == {"snowdz", "snowtemp", "snowrho"}
    assert current.snow["optics"] == {"cri": 1.0}
    assert all(current.snow[k] is old.snow[k] for k in layers)
    with pytest.raises(ValueError, match="historical snow"):
        matched.control_sites(dict(site=current, optics={}))


def test_matched_lag_uses_midnight_then_every_preceding_step():
    clock = np.arange(1, 145).reshape(3, 48)
    values = (clock, {"layer": np.stack([clock + j for j in range(3)], axis=-1)})
    first = (np.array(0), {"layer": np.arange(3)})
    for i in (0, 1, 2):
        previous, detail = matched.lag(values, i, first)
        np.testing.assert_array_equal(previous, clock[i] - 1)
        np.testing.assert_array_equal(detail["layer"], previous[:, None] + np.arange(3))


def test_prefix_december_index_includes_all_years_and_detects_gaps():
    stamps = {"y1962.column.clock": np.array(35040), "y1961.column.clock": np.array(17520)}
    assert [int(row["column.clock"]) for row in after.decembers(stamps, 758)] == [17520, 35040]
    with pytest.raises(ValueError, match="prefix years"):
        after.decembers(stamps, 30 * 365 + 28)


def test_january_observer_compares_to_live_run_and_never_injects(monkeypatch):
    states = []

    def read(fields, clock, prototype):
        states.append((clock, fields["sample"].item()))
        return 0

    def inspect(state, lo, hi):
        assert hi == lo + 1
        return {"sample": np.array(-4.0)}, {"obs": np.ones((1, 6))}, {}, {"edge": np.array([hi])}

    monkeypatch.setattr(activity, "restore", read)
    controls = {}
    initial = {"sample": np.array(12.0)}
    early = [dict(sample=np.array(17.0))]
    later = [dict(sample=np.array(25.0)), dict(sample=np.array(28.0))]
    days = dict(obs=np.ones((3 * 365, 6)))
    after.january(inspect, initial, early, later, [dict(edge=np.array(731))], days, controls)
    assert controls["january_exact"] and states == [(17520, 17.0), (35040, 25.0)]
    days["obs"][365, 0] = 1 + 1e-12
    after.january(inspect, initial, early, later, [dict(edge=np.array(731))], days, controls)
    assert not controls["january_exact"]
    assert controls["january_controls"]["1962"]["bits_different"] == 1
    assert days["obs"][365, 0] > 1
    assert states[2:] == states[:2]


def test_snow_gone_uses_preceding_top_and_drainage_not_internal_melt():
    x = {k: np.zeros(3) for k in "previous_snow snow_mass precip_snow pgflux grndflux maxmass melt melt_heat".split()}
    x.update(clock=np.array([1, 2, 3]), snowtemp=np.full((3, 3), 272.15))
    x.update({k: np.zeros((3, 3)) for k in ("percolation", "excess", "snowheat")})
    x["precip_snow"][1] = 0.1
    x["snow_mass"][1] = x["previous_snow"][2] = 0.09
    x["percolation"][1, 2] = x["melt"][1] = 0.01
    x["snowheat"][1] = [-2700.0, -2750.0, -3550.0]
    x["pgflux"][2] = 7.0
    x["grndflux"][2] = 2.0
    x["melt"][2] = 0.09
    test = thermal.disappearance(x)
    assert test["ok"] and test["removed"] == [[3, 3]]
    assert test["fresh_enthalpy_J_m2"] == pytest.approx(-33580.6)
    x["melt"][1] += 1.0e-6
    assert not thermal.disappearance(x)["ok"]
    x["melt"][1] = 0.01
    x["grndflux"][2] = 7.0
    assert not thermal.disappearance(x)["ok"]


def test_wet_cold_and_warm_dew_read_the_old_cover_and_discharge_melt_just_once():
    x = {
        key: np.zeros(4)
        for key in (
            "vbeta1",
            "snow_mass",
            "previous_snow",
            "cover",
            "cover_in",
            "vevapsno",
            "melt",
            "ground",
            "throughfall",
            "rain",
            "swdown",
            "soilflx",
            "soilflx_in",
            "uncovered_flx",
            "z0m",
            "z0m_in",
            "qair",
            "qsatt",
        )
    }
    x.update(
        clock=np.arange(49, 53),
        temp_air=np.array([280.0, 273.15, 273.16, 280.0]),
        albedo=np.zeros((4, 2)),
        albedo_in=np.zeros((4, 2)),
    )
    x["snow_mass"][0:2] = x["previous_snow"][1:3] = 0.1
    x["qair"][1:3] = 0.01
    x["vbeta1"][1] = 1.0
    x["ground"][2] = x["melt"][2] = 0.1
    t = thermal.transfer(x)
    assert t["ok"] and t["warm_supersaturated"] == [[51, 51]] and t["cold_supersaturated"] == [[50, 50]]
    assert [e["k"] for e in t["edges"]] == [49, 51]
    x["ground"][2] += x["melt"][2]
    assert not thermal.transfer(x)["ok"]
    x["ground"][2] = 0.1
    x["vbeta1"][2] = 1.0
    assert thermal.transfer(x)["incorrect_beta"] == [[51, 51]]


def test_ice_mass_requires_true_mc_mcl_difference_at_midnight_and_byte_match():
    k = np.array([17520, 17521])
    mat = np.full((2, 11), 0.12)
    x = dict(
        clock=k,
        mc=mat.copy(),
        previous_mc=mat.copy(),
        liquid=mat.copy(),
        previous_liquid=mat.copy(),
        us=mat.copy(),
        us_in=mat.copy(),
        frozen=np.ones_like(mat) * 0.1,
        temperature=np.full((2, 32), 274.15),
    )
    grid = NS(dlh=np.full(11, 0.1), znh=np.arange(11) * 0.1)
    assert not effects.ice(x, grid)["boundaries"][0]["joint"]
    x["liquid"][0, 0] -= 0.001
    with pytest.raises(ValueError, match="handoff"):
        effects.ice(x, grid)
    x["previous_liquid"][1] = x["liquid"][0]
    ice = effects.ice(x, grid)
    assert ice["boundaries"][0]["joint"]
    assert ice["boundaries"][0]["mass_mm"] == pytest.approx(0.1)
    assert ice["positive"][17520]["hours"] == 0.5
    x["frozen"][:, 0] = 0
    assert not effects.ice(x, grid)["boundaries"][0]["joint"]


def test_liquid_after_normal_solve_does_not_use_refreshed_ice():
    # USDA 3, MC = MCR + 0.10. The outgoing diagnostic is one step too late for MCL.
    f = np.array([[0.2], [0.0]])
    x = dict(clock=np.arange(17520, 17522), entering=f, frozen=f[::-1], mc=np.full_like(f, 0.165))
    x["liquid"] = np.array([[0.145], [0.165]])
    scores = effects.retained_liquid(x, 3)
    assert scores["ok"] and scores["if_refreshed"]["over"] == 2
    np.testing.assert_allclose(scores["if_refreshed"]["peak"], 0.02)
    x["liquid"] = x["liquid"][::-1]
    assert not effects.retained_liquid(x, 3)["ok"]


def test_first_forcing_and_separate_grid_charge_at_annual_review():
    d = dict(year=1996, co2=361.2, first_forcing={str(k): "abc" for k in range(14)})
    assert annual.meteorology(d, d) == []
    assert annual.meteorology(d, dict(d, first_forcing={**d["first_forcing"], "9": "B"})) == ["9"]
    with pytest.raises(ValueError, match="CO2"):
        annual.meteorology(d, dict(d, co2=359.52))
    s = {"column.plant.firstcall_season": False, "column.fast.soil.ae": 1.6, "pack.ae_ns": np.array([0.5])}
    assert annual.projection(s)["column.fast.soil.ae"] == 0.5
    assert s["column.fast.soil.ae"] == 1.6


def test_shortwave_gate_tracks_activation_even_below_pointwise_tolerance():
    x = np.array([400.0, 1e-8])
    y = np.nextafter(x, np.inf)
    report = radiation.profile(np.arange(10, 12), x, y)
    assert report["over"] == 0 and report["differing"] == 2
    assert report["first_changed"] == 10 and report["activation_switches"] == 1
    with pytest.raises(ValueError, match="radiation clocks"):
        radiation.profile(np.array([10, 12]), x, y)


def test_only_verified_shortwave_can_change_and_switches_are_recorded():
    raw = dict(short=np.ones((365, 4)))
    sw = np.full((365, 48), 1e-8)
    block = dict(swdown=sw, qair=np.zeros_like(sw))
    entry = dict(year=1961, co2=320.0, first_forcing=dict(swdown=solar.sha(sw[0].tobytes()), qair="qair"))
    source = dict(entry, raw=solar.arrays_sha(raw), half=solar.arrays_sha(block))
    e, f, zero = solar.replace_year(entry, raw, block, source, sw)
    assert e == entry and zero["count"] == zero["gate"] == 0 and zero["prior"] == zero["current"]
    start = sw.copy()
    start[0, 0] = np.nextafter(sw[0, 0], np.inf)
    start[-1, 12] = 600.0
    e, f, z = solar.replace_year(entry, raw, dict(block, swdown=start), source, sw)
    assert e == entry and z["count"] == z["gate"] == 2 and f["swdown"] is sw
    assert z["peak"] == 600.0 - 1e-8 and start[-1, 12] == 600.0
    with pytest.raises(ValueError, match="other half-hour"):
        solar.replace_year(entry, raw, dict(block, qair=sw), source, sw)
    with pytest.raises(ValueError, match="original weather"):
        solar.replace_year(entry, dict(short=sw), block, source, sw)
    with pytest.raises(ValueError, match="different first day"):
        solar.replace_year(dict(entry, first_forcing=dict(entry["first_forcing"], qair="bad")), raw, block, source, sw)


def test_followup_shortwave_keeps_both_original_cross_years(monkeypatch):
    m = dict(source="pin", indices=[[12, 13]], date0=1.0, years=[None, None, "third"])
    monkeypatch.setattr(solar, "read", lambda site: (m, [0, 0, 3]))
    monkeypatch.setattr(solar, "replace_year", lambda e, r, p, src, sw: (e, sw, src))
    record = dict(name="cross", forcing_indices=m["indices"], date0=1.0)
    result = {}
    change = solar.control("site", record, result)
    for y in (1961, 1962):
        entry = dict(year=y)
        assert change(entry, None, 42) == (entry, 42)
    assert not result["rows"]
    assert change(dict(year=1963), None, 42) == (dict(year=1963), 3)
    assert result["rows"] == ["third"]
    with pytest.raises(ValueError, match="cursor"):
        solar.control("site", dict(record, date0=2.0), {})


def test_energy_increment_is_tested_as_written_and_keeps_its_native_units():
    a = np.zeros(2)
    ref = dict(
        clock=np.array([1, 2]),
        skin_energy=np.array([274.0, 274.0]),
        skin_begin=np.array([274.0, 274.0]),
        soilcap_in=np.full(2, 1e5),
        surfheat_incr=a,
        coldcont_incr=a,
        soilflx_in=a,
        snow_mass=a,
        previous_snow=a,
    )
    x = dict(ref, skin_energy=ref["skin_energy"] + 1e-11, snow_mass=np.array([0.0, 0.1]))
    x["surfheat_incr"] = x["soilcap_in"] * (x["skin_energy"] - x["skin_begin"])
    record = thermal.storage_comparison(x, ref)
    assert record["with_snow"] == record["without_snow"] == 1
    assert record["energy_equivalent_W_m2"] < 1e-8
    assert record["peak_residual_J_m2"] == 0
    assert record["exceeding"][-1]["next_flux_in_gap_W_m2"] is None


def test_long_effect_both_engines_use_own_original_and_net_start():
    v = np.ones((18250, 10))
    step = 2 * (np.arange(18250) // 365)
    stock, growth = longterm.stocks(v + step[:, None])
    np.testing.assert_array_equal(stock[-1], [99, 99])
    np.testing.assert_array_equal(growth[1:, :], 2)
    base = dict(table=v, reference=v * 10, dec=[{"column.fast.humrel": np.array(0.3)}] * 50)
    arm = dict(base, table=v + step[:, None] + 0.25, reference=v * 10 + step[:, None] + 0.25)
    score = longterm.effect(base, arm, reference=True)
    assert score["peak_response_error"] == [0, 0] and score["net_response"] == [98, 98]
    arm["table"][-1, 2] += 0.1
    assert longterm.effect(base, arm, reference=True)["peak_response_error"][0] == pytest.approx(0.1)


def test_day_events_distinguish_an_active_node_change_from_a_change_in_count():
    n = 18250

    def make():
        v = np.zeros((n, 10))
        r = np.zeros((n, 11))
        r[:, 3] = 1.0
        a = {
            "days": v,
            "roots": r,
            "ledger.active_roots": np.ones(n, dtype=np.int32),
            "ledger.water_available": np.ones(n, dtype=np.int32),
            "ledger.heat_min": np.full(n, 282.0),
            "carbon.growth_water": np.zeros(n),
        }
        return dict(table=v, daily=a, dec=[{"column.fast.humrel": np.asarray(0.2)}] * 50)

    control, test = make(), make()
    test["daily"]["roots"][365, [3, 7]] = [0.0, 1.0]
    test["daily"]["ledger.water_available"][365] = 0
    test["table"][0, 0] = 30.0
    test["table"][366, 0] = 0.1
    z = contrast.feedback(control, test, begin=365)
    assert z["gates"]["active_mask"]["first"] == [1962, 1]
    assert z["gates"]["active_count"]["n"] == 0
    assert z["gates"]["active_mask"]["alternative"]["positive_root_nodes_at_midnight"] == [8]
    assert z["gates"]["water_intervals"]["first"] == [1962, 1]
    assert z["gates"]["gpp_zero"]["first"] == [1962, 2]
    assert z["scales"]["gpp"]["peak"] == 0.1
    assert z["yearly_gate_differences"]["gpp_zero"][:2] == [1, 1]
    assert z["full_carbon_difference"]["gpp"] == pytest.approx(30.1)
    test["daily"]["ledger.active_roots"][365] = 0
    with pytest.raises(AssertionError):
        contrast.feedback(control, test)


def test_weather_response_needs_the_identical_independent_native_reference():
    a = np.zeros((365, 10))
    left = dict(table=a, reference=a)
    right = dict(table=a.copy(), reference=a.copy())
    assert contrast.control(right, left)["over"] == 0
    right["reference"][0, 1] = 1e-14
    with pytest.raises(AssertionError):
        contrast.control(right, left)


def test_packet_comparison_marks_pilot_differences_down_to_the_sign_bit():
    a = np.zeros((400, 10))
    left = dict(table=a, daily={"clock": np.arange(400), "days": a})
    right = dict(table=a[:365].copy(), daily={"clock": np.arange(365), "days": a[:365].copy()})
    assert not contrast.compare_prefix(right, left)["differences"]
    right["daily"]["days"][34, 2] = -0.0
    assert contrast.compare_prefix(right, left)["differences"] == {"days": 0.0}
    with pytest.raises(ValueError, match="comparison length"):
        contrast.compare_prefix(left, right)


def test_event_view_preserves_observed_zero_and_has_no_fill_or_extrapolation():
    k = np.arange(5, 10)
    clock = np.array([6, 8])
    assert viewer.series(k, clock, None) == [None] * 5
    assert viewer.series(k, clock, np.array([0, 1])) == [None, 0.0, None, 1.0, None]
    with pytest.raises(ValueError, match="display schema"):
        viewer.series(k, clock, np.array([np.nan, 1]))


def test_event_view_weather_effects_use_the_same_natural_year():
    rows = [
        dict(arm=k, year=y, AGB=y + v, BGB=y - v, GPP=1, NPP=2, zero_GPP=0)
        for k, v in (("repeat", 7), ("cross", -1), ("natural", 3))
        for y in range(1961, 2011)
    ]
    assert viewer.growth(rows[:100]) is None
    page = viewer.growth(rows[::-1])
    assert page["rows"][0][2:] == [[4] * 50, [-4] * 50]
    assert page["rows"][1][2:] == [[-4] * 50, [4] * 50]


def test_short_overlap_cannot_erase_legacy_rejections_or_imply_release():
    pair = dict(
        site="case",
        days=dict(first=1, last=1, max_abs=[0] * 10, zero_gpp_errors=0),
        steps=dict(first=3, last=4, n=2, values=4, over=0, largest="x", fields={"x": dict(scaled=0)}),
        water=dict(soil=0, uptake=0),
        closure=dict(energy=0),
        window_scope=dict(compact_days=5),
        overlap_only=True,
        original_rejections=["legacy"],
        paired_values_ok=True,
        platform="two platforms",
    )
    record = dict(
        pair=pair,
        controls=dict(blocks=[1], cuts=[]),
        original_forcing=[dict(reason="snowfall", clock=2)],
        original_soil_intervals=[[1, 48]],
        observed_checks=False,
        checks=dict(carbon=True, water=True, liquid=True, carry=True, energy_stages=True, unchanged=False),
    )
    x = review.row("case", record)
    assert x["independent_values"] and x["overlap_only"] and x["legacy_year_rejections"] == 1
    assert x["legacy_forcing"] == "snowfall@2" and x["legacy_cold_days"] == 1
    assert not x["old_column_bitwise"] and not x["observed_checks"] and not x["release"]


def test_new_root_node_supply_is_neither_its_weight_nor_the_total_supply():
    r, h, u = access_check.R, access_check.H, access_check.U
    old = {r: np.eye(11)[6], h: 0.0}
    fresh = {r: np.eye(11)[6] * 0.5 + np.eye(11)[7] * 0.5, h: 0.4, u: np.eye(11)[6] * 0.1 + np.eye(11)[7] * 0.3}
    observed = access_check.gained(old, fresh)
    assert observed["added"] == "8" and observed["added_US"] == 0.3 and observed["share"] == pytest.approx(0.75)
    inactive = access_check.gained(old, {**fresh, h: 0.0, u: np.zeros(11)})
    assert inactive["added"] == "8" and inactive["share"] is None
    with pytest.raises(ValueError, match="inactive"):
        access_check.gained(old, {**fresh, u: np.eye(11)[5] * 0.4})
    with pytest.raises(ValueError, match="US / HUMREL"):
        access_check.gained(old, {**fresh, h: 0.8})


def test_annual_root_read_preserves_solved_liquid_and_rejects_wrong_clock_and_suppression():
    wet = np.full((2, 11), 0.0651)
    wet[:, 1:4] = 0.25
    dz = np.r_[0.0, np.ones(10)]
    prior = np.zeros_like(wet)
    prior[0, 7] = 1.0
    prior[1, 1:] = 0.1
    control, _ = layer_check.factors(wet, dz, prior, 3)
    x = dict(clock=np.array([17520, 17521]), liquid=wet, roots_in=prior, humrel=np.zeros(2), **control)
    baseline = wet.copy()
    read = access_check.reread(x, dz, 3, 1)
    assert read["fixed_previous_mask"] == read["incoming"] == 0
    assert read["exit"] > 0 and read["eligible"] == read["eligible_before"] == read["outlet"]
    np.testing.assert_array_equal(wet, baseline)
    with pytest.raises(ValueError, match="first call"):
        access_check.reread(x, dz, 3, 0)
    with pytest.raises(ValueError, match="unobserved gate"):
        access_check.reread(dict(x, exit_humrel=np.zeros(2)), dz, 3, 1)


def test_dry_layers_keep_positive_weights_without_supplying_water():
    m = np.full((3, 11), 0.0651)
    roots = np.zeros_like(m)
    roots[:, 4:6] = 0.5
    x = dict(
        clock=np.arange(3, 6),
        mc=m,
        liquid=m.copy(),
        roots_in=roots,
        roots=roots.copy(),
        us=0 * m,
        humrel=np.array([0.1, 0.0, 0.0]),
        exit_humrel=np.zeros(3),
    )
    grid = NS(dnh=np.ones(11))
    z = effects.water_access(x, grid, 3)
    assert z["ok"] and z["no_outgoing_supply"] == [[3, 5]] and z["no_incoming_supply"] == [[4, 5]]
    assert z["no_access"][0]["last_positive_weights"] == [5, 6]
    assert z["no_access"][0]["max_rooted_minus_wilt_mm"] == pytest.approx(-0.6)
    x["roots"][1, 4] = 0
    x["exit_humrel"][2] = 0.1
    z = effects.water_access(x, grid, 3)
    assert not z["ok"] and z["root_mask_mismatch"] == [[4, 4]] and z["unsupported_supply"] == [[5, 5]]


def test_response_comparison_freezes_the_whole_weather_history_and_other_parameters():
    runs = {}
    for key in ("natural", "cross", "repeat", "plus", "sun-natural", "sun-cross", "sun-plus"):
        tag = key.removeprefix("sun-")
        n = 1 if key == "cross" else (2 if key in ("repeat", "sun-cross") else 0)
        weather = [dict(year=y, original_sha="same", half=int(y < 1961 + n)) for y in range(1961, 2011)]
        jan = [dict(year=y, co2=300) for y in range(1961, 2011)]
        p = 55.0 * (1.1 if tag == "plus" else 1.0)
        config = dict(
            name=tag, weather=weather, intervention=bool(n), parameters=[p, 2, 3, 4], executed={"VCMAX25": p}, arjv=1
        )
        runs[key] = NS(meta=dict(arm=key, input=config, january=jan))
    assert contrast.verify_history(runs)["repeat"]["matching_years"] == 48
    runs["repeat"].meta["input"]["weather"][-1]["half"] = 1
    with pytest.raises(ValueError, match="unexpected weather years"):
        contrast.verify_history(runs)
    runs["natural"].meta["january"][12]["co2"] += 1
    with pytest.raises(ValueError, match="CO2"):
        contrast.verify_history(runs)
    runs["natural"].meta["january"][12]["co2"] -= 1
    runs["cross"].meta["input"]["arjv"] += 1
    with pytest.raises(ValueError, match="parameters"):
        contrast.verify_history(runs)


def test_native_restart_decodes_every_dynamic_leaf_and_fails_closed():
    template = dict(total=np.zeros(11), liquid=np.zeros(11), clock=np.int64(48))
    end = dict(total=np.arange(11.0), liquid=np.arange(11.0) - 1e-12, clock=np.int64(17520))
    raw = chain.native_capture.freeze(end)
    packet = chain.unpack(template, raw)
    for k, v in end.items():
        chain.equal(packet[k], v, "restart")
    with pytest.raises(ValueError, match="wrong restart keys"):
        chain.unpack(template, dict(raw, extra=raw["leaf0"]))
    with pytest.raises(ValueError, match="wrong restart layout"):
        chain.unpack(template, dict(raw, leaf0=raw["leaf0"][:-1]))
    with pytest.raises(ValueError, match="wrong restart layout"):
        chain.unpack(template, dict(raw, leaf1=raw["leaf1"].astype("i2")))


def test_native_prefix_uses_only_the_six_day_intervention():
    weather = [dict(year=y, snow=0, half=str(y)) for y in range(1961, 2011)]
    old = dict(
        site="249.0-113.0", name="cross", intervention=True, effective=dict(arjv=2.66270949721), weather=weather[:2]
    )
    now = dict(old, executed=old["effective"], weather=weather)
    chain.parent_inputs(old, now)
    for modified in (
        dict(name="repeat"),
        dict(site="249.0-115.0"),
        dict(executed=dict(arjv=3.0)),
        dict(weather=weather[:-1]),
        dict(weather=[dict(weather[0], half="different"), *weather[1:]]),
        dict(weather=[*weather[:-1], dict(weather[-1], snow=0.0001)]),
    ):
        with pytest.raises(ValueError, match="changed parent conditions"):
            chain.parent_inputs(old, dict(now, **modified))


def test_native_overlap_requires_day_one_and_two_full_blocks_before_continuing(tmp_path):
    parent = {"1962": dict(annual=dict(actual="a"), plain=dict(digests=["b", "c"]))}
    info = dict(first="a", digests=["b", "c"])
    old = np.zeros((422, 10))
    values = [old[365], old[366:394], old[394:]]
    for bad in (dict(info, first="b"), dict(info, digests=["b", "d"])):
        with pytest.raises(ValueError, match="prefix states"):
            chain.overlap({}, bad, values, parent, old, tmp_path)
    with pytest.raises(ValueError, match="prefix days"):
        chain.overlap({}, info, values, parent, -old, tmp_path)
    log = {}
    chain.overlap(log, info, values, parent, old, tmp_path)
    assert log["ctrl_exact"] and log["overlap"]["end"] == 422 * 48
    with pytest.raises(FileExistsError):
        chain.overlap({}, info, values, parent, old, tmp_path)


def test_native_long_score_keeps_endpoint_flux_and_zero_gates_separate():
    raw = np.zeros((730, 10))
    raw[0, 7] = 1.0
    raw[:, 6] = 1.0
    raw[:, 2:4] = (0.4, 0.6)
    assert paired.summary(raw, raw)["daily_ok"]
    altered = raw.copy()
    altered[729, 0] = 1e-12
    result = paired.summary(raw, altered)
    assert not result["daily_ok"] and result["score"]["zero_gpp_errors"] == 1
    assert result["score"]["over"] == 0 and result["full_budget"]["all_ok"]
    altered[651, 6] += 1.1e-8
    result = paired.summary(raw, altered)
    assert result["by_field"]["biomass"]["first"] == 652
    assert not result["compact_budget"]["all_ok"]
    with pytest.raises(ValueError, match="annual overlap"):
        paired.summary(raw, altered[1:])
    with pytest.raises(ValueError, match="annual overlap"):
        paired.summary(raw[:-1], altered[:-1])


def test_winter_contrast_uses_each_weather_control_and_never_counts_initial_stock_as_growth():
    raw = np.zeros((1095, 10))
    raw[:, 2:4] = (10.0, 5.0)
    cold = raw[:730].copy()
    cold[364:, 2:4] += (2, 1)
    cold[365:, 2:4] += (-3, -4)
    cold[365, 0] += 1
    full = dict(reference=raw, table=raw + 1)
    paired_cold = dict(reference=cold, table=cold + 1)
    findings = paired.effects(paired_cold, full)
    assert not any(findings["daily_error_peak"]) and not any(findings["annual_sign_changes"])
    assert findings["full"]["response"]["terminal"] == [-1.0, -3.0]
    assert findings["full"]["response"]["net"] == [-3.0, -4.0]
    assert findings["full"]["events"]["different_zero_gpp"]["first"] == dict(year=1962, doy=1)
    assert not findings["compact"]["events"]["different_zero_gpp"]["days"]
    rows = list(paired.yearly(full, paired_cold, 1962))
    assert rows[0]["full_cold_AGB_increment"] == "" and rows[1]["full_cold_AGB_increment"] == -3.0
    assert rows[1]["compact_response_BGB"] == -3.0 and rows[1]["response_error_BGB"] == 0.0
    with pytest.raises(ValueError, match="unmatched years"):
        paired.responses(cold, raw)


def test_layer_integration_reaches_the_next_node_even_when_ice_and_positive_roots_are_disjoint():
    dz = np.ones(11)
    total = np.full((4, 11), 0.09)
    liquid = total.copy()
    liquid[[0, 3], 3] -= 0.01
    roots = np.zeros_like(total)
    roots[:, 4:6] = 0.5
    delta = effects.integrated(total - liquid, dz)
    np.testing.assert_allclose(delta[0, 2:5], [0.00125, 0.0075, 0.00125])
    np.testing.assert_allclose(delta.sum(1), [0.01, 0, 0, 0.01])
    y, _ = layer_check.factors(liquid, dz, roots, 3)
    supply = np.vstack((y["us"][3], y["us"][:-1]))
    tr = np.arange(1.0, 5.0)
    x = dict(
        **y,
        clock=np.arange(17519, 17523),
        roots_in=roots,
        mc=total,
        liquid=liquid,
        us_in=supply,
        humrel=supply.sum(1),
        transpir=tr,
        gpp=tr,
        rootsink=layer_check.split(supply, tr),
    )
    z = layer_check.audit(x, dz, 3)
    assert z["ice_steps"] == z["zero_control"] == 2
    a, b = z["episodes"]
    assert a["nodes"] == "4" and a["integrated_layers"] == "3,4,5"
    assert a["actual_uptake_layers"] == "5,6" and a["uptake_indexed_on_icy_node_mm"] == 0
    assert a["uptake_in_ice_adjacent_layer_mm"] > 0 and a["next_sink_clock"] == 17520
    assert a["total_H"] == pytest.approx(a["direct_H"] + a["weight_H"])
    assert a["thaw_steps_observed"] == 2 and a["thawed_uptake_mm"] == pytest.approx(5.0)
    assert b["thaw_steps_observed"] == 0 and b["thawed_uptake_mm"] is None
    assert not b["next_demand_steps"] and b["max_next_sink_change_mm"] is None
    x["exit_humrel"][-1] = 0.0
    with pytest.raises(ValueError, match="unexplained root or supply"):
        layer_check.audit(x, dz, 3)


def test_pool_response_keeps_fruit_and_reserve_out_of_biomass_but_in_live_carbon():
    def pair(amount):
        values = np.arange(1.0, 13.0)
        values[5:8] += amount
        table = np.zeros((365, 10))
        table[-1, [2, 3, 6]] = [0.02 * (1 + 2 + 4 + 9 + 10 + 11 + 12), 0.02 * (3 + 5 + 6 + amount), 78 + 3 * amount]
        return dict(
            reference=table,
            table=table.copy(),
            native_dec=[values],
            dec=[{"column.plant.carbon": np.r_[values, np.ones(9)]}],
        )

    a, b = pair(0.0), pair(-2.0)
    r, details = paired.compartments(a, b)
    assert len(details) == 12 and r["pool_response_error_peak_gC_m2"] == 0
    assert details[5]["pool"] == "ROOT" and details[5]["component"] == "BGB"
    assert details[5]["full_contribution_Mg_ha"] == pytest.approx(-0.04)
    assert details[6]["compact_response_gC_m2"] == -2.0 and details[7]["compact_contribution_Mg_ha"] == ""
    b["table"][-1, 6] -= 1.0
    with pytest.raises(ValueError, match="incorrect biomass"):
        paired.compartments(a, b)


def test_first_six_hours_start_at_fourth_sample_of_new_year_not_old_december():
    day = np.array([291.0, 292.0, 283.0, 279.0])
    steps = np.arange(280.0, 292.0)
    x = radiation.new_year(day, steps, 277.0)
    assert x["change"] == 3 and x["start_minus_previous"] == 2 and x["interpolated_increment"] == 1
    with pytest.raises(AssertionError):
        radiation.new_year(day, 277 + (291 - 277) * (np.arange(1, 13) / 12.0), 277.0)


def test_vmax_read_uses_post_migration_cohorts_and_preserves_plateau_and_floor():
    stock = np.zeros(21)
    stock[13:17] = [1, 365, 547.5, 800]
    stock[17:] = 0.25
    expected = (0.3 + 0.7 / (730 * 0.03) + 1 + 0.65 + 0.3) * 50 / 4
    assert leaf_check.canopy(stock[13:17], stock[17:], 50) == pytest.approx(expected)
    roots = np.arange(11, dtype=float) / 55
    state = {
        leaf_check.STOCK: stock,
        "column.plant.vcmax": expected,
        "column.plant.lai": 0.0,
        "column.clock": 48,
        "column.fast.humrel": 1.0,
        "altmax": np.ones((1, 2)),
        leaf_check.WATER + "us": roots,
        leaf_check.WATER + "roots": roots,
    }
    assert leaf_check.inspect(state, 50)["branch"] == "0123"
    assert not any(leaf_check.local(stock, stock, 50).values())
    before, b = stock.copy(), stock.copy()
    b[14] += 100
    b[17], b[20] = 0.5, 0.0
    changes = leaf_check.local(stock, b, 50)
    assert changes["age12_only"] == changes["ages_only"] < 0
    assert changes["fractions_after_ages"] > 0
    np.testing.assert_array_equal(before, stock)
    state["column.plant.vcmax"] = 0
    with pytest.raises(ValueError, match="wrong canopy"):
        leaf_check.inspect(state, 50)
    with pytest.raises(ValueError, match="endpoint coverage"):
        leaf_check.compare("x", {}, {}, 50)


def test_cross_host_readback_cannot_accept_changed_total_or_changed_year():
    days = np.zeros((18250, 10))
    days[:, 0] = days[:, 4] = 0.5
    year = chain.hybrid_run.audit(days[:365], 0.0)
    log = dict(
        years={str(y): {"audit": year} for y in range(1961, 2011)},
        runtime={"runtime": {"packages": {"numpy": "2.2.6"}}},
        audit=chain.hybrid_run.audit(days, 0.0),
    )
    a = paired.transferred(days, log)
    assert a["annual_exact"] == 50 and a["blocked_exact"] and a["one_call_exact"]
    old = log["audit"]["sums"]["GPP"]
    log["audit"]["sums"]["GPP"] = np.nextafter(old, np.inf)
    with pytest.raises(ValueError, match="blocked native readback"):
        paired.transferred(days, log)
    log["audit"]["sums"]["GPP"] = old
    days[364, [0, 4]] -= 0.25
    days[365, [0, 4]] += 0.25
    assert chain.hybrid_run.audit(days, 0.0) == log["audit"]
    with pytest.raises(ValueError, match="annual native readback"):
        paired.transferred(days, log)


def test_long_growth_uses_1995_endpoint_and_annual_differences_do_not_include_build_up():
    baseline = np.zeros((18250, 10))
    d = baseline.copy()
    d[359:, [2, 3, 6]] = [0.5, 0.5, 50.0]
    d[359, 1] = 50.0
    d[35 * 365 :, [2, 3, 6]] = [1.5, 0.5, 100.0]
    d[35 * 365, 1] = 50.0
    g = paired.growth(baseline, d)
    assert g["15"]["last_from"] == 1995 and g["15"]["effect_last"] == [1.0, 0.0]
    assert g["49"]["effect_last"] == [1.0, 0.0] and g["5"]["intervals"] == 45
    assert g["1"]["signs_changed"] == [1, 0]
    timeline = paired.periods(d)
    assert sum(v["days"] for v in timeline.values()) == 18250
    assert timeline["before"]["live_change"] == 0 and timeline["six_days"]["live_change"] == 50.0
    assert timeline["1996_2008"]["AGB_change"] == 1.0
    assert timeline["2010"]["AGB_change"] == 0 and timeline["2010"]["AGB_end"] == 1.5
    assert not any(z["live_residual"] for z in timeline.values())
    with pytest.raises(ValueError, match="50-year"):
        paired.growth(baseline, d[:-1])


def test_late_record_can_distinguish_equal_root_counts_and_equal_light_with_different_layers():
    def columns(layer):
        data = np.ones((18250, 10))
        roots = np.zeros((18250, 11))
        roots[:, layer] = 1.0
        daily = {"days": data, "roots": roots}
        for key in (
            "ledger.water_available",
            "ledger.active_roots",
            "ledger.heat_min",
            "carbon.growth_water",
            "carbon.limit_w",
            "carbon.limit_n",
        ):
            daily[key] = np.ones(len(data))
        end = {
            "column.plant.lai": 0.2,
            "column.plant.vcmax": 50.0,
            "column.fast.soil.soil.roots": roots[0],
            "column.fast.soil.soil.us": roots[0] / 2,
            "column.fast.humrel": 0.5,
            "active.altmax": np.ones((1, 2)),
        }
        dec = [{**end, "column.clock": j * 17520} for j in range(1, 51)]
        dawn = {"column.clock": 48 + 17520 * np.arange(50), "column.fast.humrel": np.ones(50)}
        return dict(daily=daily, table=data, reference=data, dec=dec, dawn=dawn)

    rows = list(paired.late_windows(columns(10), columns(9)))
    assert len(rows) == 12 and sum(r["compact_gpp"] for r in rows) == 6 * 365
    assert rows[4]["year"] == 2009 and rows[4]["last"] == 181
    assert rows[6]["first"] == 182 and rows[6]["compact_root_mask_disagrees_days"] == 184
    assert rows[6]["compact_count_disagrees_days"] == 0
    assert rows[6]["compact_last_exit_nodes"] == "11" and rows[7]["compact_last_exit_nodes"] == "10"
    assert rows[7]["compact_days_same_nodes_as_first"] == 184
    assert rows[7]["compact_previous_dec_humrel"] == 0.5 and rows[7]["compact_jan1_exit_humrel"] == 1.0
    early = columns(10)
    early["dawn"]["column.clock"] -= 1
    with pytest.raises(ValueError, match="January endpoint"):
        list(paired.late_windows(early, columns(9)))


def test_layer_check_keeps_root_memory_without_inventing_water_or_top_uptake():
    incoming = np.ones((1, 11)) / 11.0
    liquid = np.full_like(incoming, 0.0651)
    y, _ = layer_check.factors(liquid, np.ones(11), incoming, 3)
    np.testing.assert_array_equal(y["roots"], incoming)
    assert not y["us"].any() and y["exit_humrel"][0] == 0
    z, _ = layer_check.factors(liquid * 2, np.ones(11), incoming, 3)
    assert z["roots"][0, 0] == 0.0
    np.testing.assert_allclose(z["roots"][0, 1:], 0.1)
    with pytest.raises(ValueError, match="mineral"):
        layer_check.factors(liquid, np.ones(11), incoming, 0)


def test_snow_clamp_preserves_the_previous_solver_temperature_in_the_heat_increment():
    x = dict(
        clock=np.array([48, 49, 50]),
        skin_energy=np.array([274.15, 273.15, 272.15]),
        surface=np.array([273.15, 273.15, 272.15]),
        skin_begin=np.array([273.15, 274.15, 273.15]),
        skin_in=np.array([273.15, 273.15, 273.15]),
        soilcap_in=np.full(3, 3600.0),
        soilflx_in=np.zeros(3),
        netrad=np.array([2.0, 0.0, -2.0]),
        latent_flux=np.zeros(3),
        sensible=np.zeros(3),
        surfheat_incr=np.array([3600.0, -3600.0, -3600.0]),
        coldcont_incr=np.zeros(3),
    )
    _, a = snow_check.references(x)
    assert a["affected"] == [[49, 49]] and a["apparent_gap_W_m2"] == 2.0
    assert a["unexplained_W_m2"] == 0 and not a["total_enthalpy_qualified"]
    x["skin_begin"][1] = 273.15
    with pytest.raises(ValueError, match="thermal state"):
        snow_check.references(x)


def test_profile_control_keeps_both_thermal_slots_and_propagates_boundary_downward():
    offsets = np.zeros((31, 2))
    offsets[0, 1] = 2.0
    weights = np.full((31, 2), 0.5)
    a = snow_check.soil_profile(offsets, weights, 2.0, 0.75, 276.0)
    b = snow_check.soil_profile(offsets, weights, 2.0, 0.75, 272.0)
    np.testing.assert_array_equal(a[0], [209.0, 209.0])
    np.testing.assert_array_equal(a[1], [104.5, 106.5])
    np.testing.assert_array_equal((a - b)[:, 1], 3.0 * 0.5 ** np.arange(32))


def test_phase_control_refuses_other_stations_and_cannot_gain_snow_or_active_state():
    with pytest.raises(ValueError, match="bounded historical control"):
        column.run("natural", None, None, None, {}, None, legacy=True, warm_replay=True)
    with pytest.raises(ValueError, match="bounded historical control"):
        column.run("warm", None, None, None, {}, None, legacy=False, warm_replay=True)
    with pytest.raises(ValueError, match="warm control"):
        column.historical_warm(None, None, None, dict(input=dict(site="249.0-113.0")))


def test_thermal_phase_endpoints_have_latent_capacity_even_at_zero_thermal_ice():
    temp = np.full((2, 32), 273.15)
    temp[0, :4] = [np.nextafter(272.15, 0), 272.15, 274.15, np.nextafter(274.15, 300)]
    ice, latent = phase_check.heat(temp, np.full_like(temp, 0.2))
    np.testing.assert_array_equal(ice[0, :4], [1, 1, 0, 0])
    np.testing.assert_allclose(latent[0, :4], [0, 33360000, 33360000, 0])
    assert np.all(ice[1] == 0.5) and np.all(latent[1, :11] > 0) and not latent[:, 11:].any()


def test_frozen_depth_and_saturation_use_different_layers_and_normalizers():
    dh = np.arange(1.0, 12.0)
    water = np.full((2, 11), 0.205)
    water[1, -1] = 0.41
    temp = np.full_like(water, 275.0)
    temp[:, 0] = 271.0
    corrected, raw, mean, saturation, linear = phase_check.corrected(temp, water, dh, 3)
    np.testing.assert_array_equal(raw[:, 0], 1)
    assert not raw[:, 1:].any() and not linear.any()
    np.testing.assert_allclose(mean, 1 / 66)
    np.testing.assert_allclose(saturation, 0.5)
    np.testing.assert_allclose(corrected[:, 0], 1 / (66 * 4))
    temp[:, 0] = 273.15
    water[:, 0] = [0.065, 0.065 + 1e-8]
    _, raw, _, _, linear = phase_check.corrected(temp, water, dh, 3)
    np.testing.assert_array_equal(linear[:, 0], [True, False])
    assert raw[0, 0] == 0.5 and raw[1, 0] == 0
    with pytest.raises(ValueError, match="scope"):
        phase_check.corrected(temp, water, dh, 2)


def test_old_thermal_profile_supplies_water_on_full_pft_and_only_to_its_own_depth():
    ptn = np.full((1, 1, 32, 2), 999.0)
    ptn[0, 0, :, 1] = np.arange(32.0) + 270.0
    znh = np.arange(11.0) / 5.0
    znt = np.arange(32.0) / 5.0
    znt[0] = 0.05
    znt[10] = 1.95
    t = phase_check.inlet_temperature(ptn, znh, znt)
    np.testing.assert_allclose(t[0, [0, 1, 10]], [270.5, 271.5, 280.0])
    with pytest.raises(ValueError, match="inverted"):
        phase_check.inlet_temperature(ptn, znh[::-1], znt)


def test_warm_heat_reports_both_original_and_new_exceedances_in_native_units():
    k = np.arange(18788, 18794)
    base = np.array([0.0, 0.0, 0.0, 100.0, 0.0, 100.0])
    old = base + np.array([0.0, 1.1e-8, 0.0, 2.4e-8, 0.0, 1.9e-8])
    new = base + np.array([0.0, 0.0, 0.0, 2.5e-8, -1.1e-8, 0.0])
    z, rows = warm_check.flux(k, *[dict(soilflx=a) for a in (base, old, new)])
    assert z["shared"] == [18791] and z["new_only"] == [18792] and z["old_only"] == [18789]
    assert z["over_current"] == z["over_legacy"] == 2
    assert [r["k"] for r in rows] == [18789, 18791, 18792]
    assert rows[1]["tolerance"] == 2e-8
    assert rows[1]["new_minus_old"] == new[3] - old[3]
    assert rows[2]["new_over"] and not rows[2]["old_over"]
    (z,) = warm_check.common_view(k[1:], dict(clock=k, moisture=np.ones((6, 11))))
    assert z["mc"].shape == (5, 11)
    with pytest.raises(AssertionError):
        warm_check.common_view(k, dict(clock=np.delete(k, 2)))


def test_daily_snow_distinguishes_midnight_from_step_mean_and_incoming_exchange():
    x = {
        key: np.zeros(48)
        for key in ("precip_snow", "snow_mass", "transpir", "gpp", "wet", "vbeta1", "melt", "temp_air", "humrel")
    }
    x.update(
        clock=np.arange(97, 145), snowdz=np.zeros((48, 3)), density=np.full((48, 3), 100.0), rootsink=np.zeros((48, 11))
    )
    x["precip_snow"][7] = 0.5
    x["snow_mass"][7:9] = 0.5
    x["snowdz"][7:9, 0] = 0.005
    x["melt"][9] = 0.5
    x["previous_snow"] = np.roll(x["snow_mass"], 1)
    x["previous_snowdz"] = np.roll(x["snowdz"], 1, axis=0)
    x["gpp"][[7, 9]] = [2.0, 1.0]
    (row,) = surface_check.daily_snow(x, np.array([3.0]))
    assert row["day"] == 3 and row["midnight_mass_mm"] == 0
    assert row["source_mean_mass_mm"] == 1 / 48
    assert row["snowfall_mm"] == 0.5 and row["snowfall_source_mean_mm_per_step"] == 0.5 / 48
    assert row["GPP_with_incoming_snow_gC_m2"] == 1 and row["positive_gpp_zero_uptake_steps"] == 1
    edge = list(surface_check.observed_melt(x))[3]
    assert edge["clock"] == 106 and edge["qair_minus_qsatt"] is None
    with pytest.raises(ValueError, match="GPP phase"):
        surface_check.daily_snow(x, np.array([1.0]))
    with pytest.raises(ValueError, match="partial day"):
        surface_check.daily_snow(dict(x, clock=x["clock"] + 1), np.array([3.0]))
    with pytest.raises(AssertionError):
        surface_check.daily_snow(dict(x, previous_snow=x["snow_mass"]), np.array([3.0]))
    with pytest.raises(ValueError, match="layer mass"):
        surface_check.daily_snow(dict(x, density=x["density"] * 0.5), np.array([3.0]))
