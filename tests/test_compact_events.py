"""Controls for local matched drought clocks. Synthetic inputs cannot be site evidence."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics.atlas import contrast, dry_native, inlet, replicate, sensor
from research.monthly_coarse_graining import compact_prepare as cp


def test_warm_interventions_guard_both_ends_of_every_actual_interval():
    x = dict(
        thermal_ptn=np.full((3, 32, 2), 275.0),
        temperature=np.array([275.0]),
        bare_temperature=np.array([275.0]),
        frozen=np.zeros(3),
        snow=np.zeros(3),
    )
    inlet.warm(x)
    for k in ("thermal_ptn", "temperature", "bare_temperature", "frozen", "snow"):
        v = np.array([1e-20 if k in ("frozen", "snow") else 274.15])
        with pytest.raises(ValueError, match="warm phase only"):
            inlet.warm({**x, k: v})


def test_first_and_last_clock_determine_the_declared_control():
    field = dry_native.registered
    site = "247.0-113.0"
    assert field(site, 1964, 59905, 60480) == dry_native.WINDOWS[site, 1964]
    assert field(site, 1964, 53761, 60480) == dry_native.PREFIX[site, 1964]
    for values in ((site, 1964, 59904, 60480), (site, 1964, 59905, 60479), ("273.0-101.0", 1964, 59905, 60480)):
        with pytest.raises(ValueError):
            field(*values)


def test_observe_live_compiled_day_or_the_first_interval():
    compiled = NS(height=1)
    assert inlet.controls({"compiled_diffuco_day_inputs": compiled, "diffuco_day_static_cache": NS()}) is compiled
    cache = NS(
        control_salinity=NS(payload=dict(control_salinity=9)),
        control_inundation=NS(payload=dict(control_inudate=10)),
        slowproc_derivvar_payload=dict(assim_param=2, temp_growth=3, height=4, qsintmax=5),
    )
    first = inlet.controls({"diffuco_day_static_cache": cache})
    assert (first.height, first.assim_param, first.control_salinity, first.control_inudate) == (4, 2, 9, 10)


def test_wet_day_activity_and_signed_ledger_are_separate():
    x = np.array([0.0, 1e-12, -1e-12, 0.0, 1e-5])
    y = np.array([1e-12, 0.0, 1e-12, -1e-12, 1e-5])
    times = np.arange(170, 175)
    a = dict(gpp=x, exit_humrel=np.array([1e-8, 0.0, 1.0, 1.0, 1.0]))
    b = dict(gpp=y, exit_humrel=np.array([np.nextafter(1e-8, 1.0), 0.0, 1.0, 1.0, 1.0]))
    r = replicate.compare(a, b, times)
    assert r["gpp"]["gate"] == dict(steps=3, first=170)
    assert r["gpp"]["zero"] == dict(steps=3, first=170)
    assert r["gpp"]["above"]["steps"] == 0
    assert r["exit_humrel"]["gate"] == dict(steps=1, first=170)


def test_diagnose_layer_support_at_source_clock_not_as_a_count_of_layers():
    t = np.arange(170, 173)
    a = np.zeros((3, 11))
    b = a.copy()
    b[1, 3:7] = 1e-20
    r = replicate.compare(dict(roots=a), dict(roots=b), t)
    assert r["roots"]["gate"] == dict(steps=1, first=171)
    assert r["roots"]["above"]["first"] is None


def test_entrance_clock_and_real_mcr_flag():
    x = np.zeros((3, 11))
    s = np.zeros(3)
    e = np.array([1e-9, 1e-8, 2e-8])
    handoff = dict(
        old_mc=x,
        moisture=x,
        old_liquid=x,
        liquid=x,
        old_roots=x,
        roots=x,
        old_us=x,
        us=x,
        humrel=s,
        exit_humrel=s,
        qsurf=s,
        exit_qsurf=s,
        frozen=x,
        snow=s,
        under=e > 1e-8,
        excess=e,
    )
    replicate.carry_checks(handoff)
    with pytest.raises(AssertionError):
        replicate.carry_checks(dict(handoff, under=e >= 1e-8))
    with pytest.raises(AssertionError):
        replicate.carry_checks(dict(handoff, old_us=x + 1e-22))
    _, flag, uncertain = sensor.shortage(np.array([0.057, 0.057 - 1e-8 * 2 / 4000, 0.056]), 2)
    assert flag[-1] and not flag[0] and uncertain[1]


def test_measured_swaps_do_not_propagate_or_rebuild_driver():
    def scene(offset):
        soil = cp.Soil(offset + 1, offset + 2, offset + 3)
        water = cp.w.WaterState(soil, offset + 4, offset + 5, offset + 6)
        fast = cp.Fast(water, offset + 7, offset + 8, offset + 9, offset + 10, offset + 11, offset + 12)
        return (offset + 13, offset + 14, fast, offset + 15, offset + 16)

    a, b = scene(0), scene(100)
    for key in ("profile", "roots", "supply", "ae", "limit"):
        u = replicate.replace_water(a, b, key)
        assert u[:2] == a[:2] and u[4] == a[4] and u[2][1:6] == a[2][1:6]
        assert u[2].soil.store == a[2].soil.store
        assert u[2].soil.limit == (105 if key == "limit" else 5)
        assert (u[2].soil.soil.mc, u[3]) == ((101, 115) if key == "profile" else (1, 15))
        assert u[2].soil.soil.roots == (102 if key == "roots" else 2)
        assert (u[2].soil.soil.us, u[2].humrel) == ((103, 112) if key == "supply" else (3, 12))
        assert u[2].soil.ae == (106 if key == "ae" else 6)
        assert replicate.replace_water(a, a, key) == a
    with pytest.raises(ValueError):
        replicate.replace_water(a, b, "temperature")
    assert a == scene(0) and b == scene(100)


def test_column_storage_and_root_support_have_different_units():
    dz = np.r_[0.0, np.full(10, 200.0)]
    weights = np.r_[100.0, np.full(9, 200.0), 100.0]
    mc = np.full((2, 11), 0.057)
    mc[0] -= 1e-6
    mc[1, 0] += 0.005
    smw = np.broadcast_to(weights * 0.057, mc.shape)
    layers = smw.copy()
    layers[0] -= weights * 1e-6
    layers[1, 0] += 0.375
    layers[1, 1] += 0.125
    roots = np.zeros_like(mc)
    roots[:, 1] = 1
    us = np.zeros_like(mc)
    us[1, 1] = 0.125 / (0.8 * 0.014 * 200)
    x = dict(
        old_mc=mc,
        pre_under=mc,
        moisture=mc,
        smw=smw,
        sm=layers,
        old_roots=roots,
        roots=roots,
        under=np.array([True, False]),
        humrel=np.zeros(2),
        transpir=np.zeros(2),
        old_us=np.zeros_like(mc),
        us=us,
        sink=np.zeros_like(mc),
    )
    row, audit = contrast.budget(x, dz)
    np.testing.assert_allclose(row["old_shortage"], [0.002, -0.5])
    np.testing.assert_allclose(row["normalization"], us[:, 1])
    assert audit["retained"] == 1 and audit["supply"] < 1e-15
    assert audit["withdrawal"] == audit["redistributed_mm"] == 0
    with pytest.raises(AssertionError):
        contrast.budget(dict(x, roots=np.zeros_like(mc)), dz)


def test_plant_activation_uses_strict_lower_bounds():
    site = NS(exchange=NS(parameters=dict(tphoto_min=5.0, tphoto_max=50.0)))
    air = NS(swdown=np.array([1.0, 1.0, 1.0, 0.0, 1.0]))
    x = dict(
        plant_lai=np.array([0.01, 1.0, 1.0, 1.0, 1.0]),
        plant_veget=np.ones(5),
        humrel=np.array([0.5, 1e-8, 0.5, 0.5, 0.5]),
        plant_temp_growth=np.array([20.0, 20.0, 5.0, 20.0, 20.0]),
    )
    np.testing.assert_array_equal(replicate.active(site, air, x), [False] * 4 + [True])
