"""Small process contracts only, no site simulation or compilation of a scan."""

from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

from jax_orchidee.driver.domain import PaperPointForcingCache
from research.compact_physics import activity, snow
from research.compact_physics.winter import column, compare, forcing, midday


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
