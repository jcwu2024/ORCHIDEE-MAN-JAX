"""Small controls only. No annual simulation or XLA compilation."""

from pathlib import Path

import numpy as np
import pytest

from research.compact_physics.renewal import events
from research.compact_physics.source_water import contract, ledger


def deck(**kwargs):
    flags = dict(contract.SWITCHES, **contract.FLAGS, NUMLAYERS=10, LIQLAYERS=10, PREF_SOIL_VEG__00014=4)
    flags.update(kwargs)
    return "".join(f"{k} = {v}\n" for k, v in flags.items()).encode()


@pytest.mark.parametrize("name", tuple(contract.SWITCHES))
def test_source_contract_refuses_mismatched_or_missing_switch(name):
    data = deck()
    assert contract.PaperWater(data, source=True).source
    with pytest.raises(ValueError):
        contract.PaperWater(data + data, source=True)
    with pytest.raises(ValueError):
        contract.PaperWater(deck(**{name: not contract.SWITCHES[name]}), source=True)
    with pytest.raises(ValueError):
        contract.PaperWater(
            b"\n".join(r for r in data.splitlines() if not r.startswith((name + " = ").encode())), source=True
        )


def test_residual_is_not_a_bypass():
    warning = contract.PaperWater(deck(), source=True)
    strict = contract.PaperWater(deck(), source=False)
    x = np.array([-0.007, -1e-8, 1e-9, 1e-8, np.nan, np.inf, -np.inf])
    np.testing.assert_array_equal(contract.residual(x), [False, False, True, False, False, False, False])
    np.testing.assert_array_equal(contract.residual(x, strict), contract.residual(x))
    np.testing.assert_array_equal(contract.residual(x, warning), [True] * 4 + [False] * 3)
    with pytest.raises(ValueError):
        contract.residual(x, True)
    with pytest.raises(ValueError):
        contract.PaperWater(deck(), source="False")


@pytest.mark.parametrize(
    "flags",
    [
        dict(NUMLAYERS=9),
        dict(LIQLAYERS=11),
        dict(OK_LAIDEV__00014=True),
        dict(PREF_SOIL_VEG__00014=6),
        dict(PEAT_HYDRO=False),
        dict(OK_PEAT=True),
    ],
)
def test_incompatible_paper_run(flags):
    with pytest.raises(ValueError):
        contract.PaperWater(deck(**flags), source=True)


def test_infiltration_stop_has_own_source_epsilon_and_finite_inputs():
    x = np.array([0.0, 0.5])
    lo = np.array([-1.0e-8, -1.0e-8])
    hi = x + 1.0e-8
    assert contract.infiltration_ok(lo, x, np) and contract.infiltration_ok(hi, x, np)
    for a in (np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf), [np.nan, 0], [0, np.inf]):
        assert not contract.infiltration_ok(np.asarray(a), x, np)
    assert not contract.infiltration_ok(x, np.array([0, np.inf]), np)


def test_triangular_backward_error():
    z = np.array([0.0, 0.0, 0.0])
    m = np.array([-1.0, -1.0, -1.0])
    x = np.array([1.0, 2.0, 3.0])
    # The unused e[0], g[-1] must not wrap around into the matrix.
    assert contract.defect(m, m * -2, m, z + [0.0, 0.0, 4.0], x, np) == 0
    assert contract.defect(m, m * -2, m, z, x, np) == 4
    assert np.isnan(contract.defect(m, m * -2, m, z, x * np.nan, np))


def test_shell_worker_paths_exist():
    home = Path(contract.__file__).parent
    assert (home / "run.sh").is_file()


def test_count_steps_without_adding_soil_snow_and_total_together():
    raw = {k: np.zeros((1, 48)) for k in contract.CHANNELS}
    raw["soil_balance"][0, 3] = 1e-8
    raw["snow_balance"][0, 4] = -2e-6
    raw["combined_balance"] = raw["soil_balance"] + raw["snow_balance"]
    bits = np.zeros((1, 48), np.uint32)
    for key, flag in zip(contract.CHANNELS, ledger.WARNING_BITS, strict=True):
        bits[abs(raw[key]) >= 1e-8] |= 1 << events.BITS.index(flag)
    report = ledger.describe_all(raw, bits, 481)
    assert not report["strict"] and report["first"] == 484 and report["warnings"] == 2
    assert report["combined_balance"]["peak_k"] == 485
    assert report["combined_balance"]["absolute"] == 2e-6 + 1e-8
    assert report["combined_balance"]["signed"] == 1e-8 - 2e-6
    with pytest.raises(AssertionError):
        ledger.describe_all(raw, bits * 0)
    for flag in ("bad_state", "bad_energy", "bad_evap", "bad_canopy"):
        with pytest.raises(ValueError):
            ledger.describe_all(raw, bits | (1 << events.BITS.index(flag)))
    raw["soil_balance"][0, 3] = np.nan
    with pytest.raises(ValueError):
        ledger.describe_all(raw, bits)


def test_finite_added_soil_diagnostic_does_not_hide_another_failure():
    from types import SimpleNamespace

    q = SimpleNamespace(clock=0, plant=SimpleNamespace(carbon=np.zeros(12)))
    z = SimpleNamespace(clock=48, plant=q.plant)
    fields = {
        "clock": np.array([48]),
        "obs": np.zeros((1, 6)),
        "carbon.live_carbon": np.zeros(1),
        "carbon.valid": np.ones(1, bool),
    }
    for key in (
        "carbon.death",
        "carbon.turnover",
        "ledger.energy",
        "ledger.evaporation",
        "ledger.canopy",
        "ledger.heat_min",
    ):
        fields[key] = np.zeros(1)
    fields["ledger.soil"] = np.array([0.007])
    assert ledger.physical(fields, q, z)["closure"]["soil"] == 0.007
    for key in ("carbon.turnover", "ledger.energy", "ledger.canopy", "ledger.evaporation"):
        with pytest.raises(ValueError):
            ledger.physical({**fields, key: np.array([1e-7])}, q, z)
    with pytest.raises(ValueError):
        ledger.physical({**fields, "ledger.soil": np.array([np.inf])}, q, z)


def test_source_infiltration_record_requires_every_half_hour_even_without_an_event():
    from research.compact_physics.source_water import guard, review

    x = np.zeros((365, 48))
    row = guard.bounds(x, x)
    assert review.check_bounds([1961], {"1961": row})["steps"] == 17520
    with pytest.raises(ValueError):
        review.check_bounds([1961, 1962], {"1961": row})
    with pytest.raises(ValueError):
        guard.bounds(x[:-1], x[:-1])
    for key, value in (("steps", 17519), ("min_flux", np.nan), ("max_over", 2e-8), ("min_total", -2e-8)):
        with pytest.raises(ValueError):
            review.check_bounds([1961], {"1961": {**row, key: value}})
    a = x.copy()
    a[-1, -1] = 1e-4
    with pytest.raises(ValueError):
        guard.bounds(a, x)


def test_local_replay_detects_a_different_branch_or_incomplete_solution():
    from research.compact_physics.source_water import review

    z = dict(
        delta=0.02,
        before=0.01,
        after=0,
        implicit=-0.01,
        dense_implicit=-0.01,
        compact=0.01,
        full=0.01,
        fortran=0.01,
        full_bin=0,
        fortran_bin=0,
    )
    assert review.same_branch(z, False)
    for key in ("implicit", "after", "full_bin", "fortran_bin"):
        assert not review.same_branch(dict(z, **{key: 1}), False)
    with pytest.raises(ValueError):
        review.same_branch(dict(z, full=np.inf), False)
    q = dict(
        tiny=True,
        before=1e-6,
        after=0,
        melt=0,
        source_melt=0,
        compact=-1e-6,
        fortran=-1e-6,
        full_changed=0,
        full_repeat=0,
    )
    assert review.same_branch(q, True)
    assert not review.same_branch(dict(q, melt=1e-6), True)


def test_minimum_macro_grid_preserves_last_spacing_and_checks_units():
    from research.compact_physics.source_water import profile_check

    z = [9.77517107e-4 * 2 * (2**i - 1) for i in range(11)]
    cfg = dict(znh_m=[*z[:-1], 2.0], dz_mm=np.diff(z, prepend=0.0) * 1000)
    w = profile_check.grid(cfg)
    assert w.sum() > 2000 and w.sum() / w[0] == 2046
    with pytest.raises(AssertionError):
        profile_check.grid(dict(cfg, dz_mm=np.diff(cfg["znh_m"], prepend=0.0) * 1000))


def test_compare_bins_requires_integers_and_keeps_a_changed_bin_discrete():
    from research.compact_physics.source_water import thermal

    x = np.ones((2, 11), np.int32)
    y = x.astype(np.int64)
    note = {}
    assert thermal.compare_native({"bin": x}, {"bin": y}, note)["passed"]
    assert note == {"full_bin_dtype": "int32", "one_step_bin_dtype": "int64"}
    y[1, 1] = 2
    assert thermal.compare_native({"bin": x}, {"bin": y}, {})["discrete"] == 1
    assert x.dtype == np.int32 and x[1, 1] == 1
    for bad in (x.astype(float), x * 0, x * 51):
        with pytest.raises(ValueError):
            thermal.compare_native({"bin": bad}, {"bin": y}, {})


def test_swapping_the_evaporation_limit_cannot_replace_the_numerical_limit():
    from research.compact_physics.source_water import thermal_read

    row = {"limit": 1e-8}
    thermal_read.add_transfer(row, "limit", -1e-7)
    assert row == {"limit": 1e-8, "swap_limit": -1e-7}
    with pytest.raises(ValueError):
        thermal_read.add_transfer(row, "limit", 0.0)


def test_snow_is_in_inputs_but_omitted_from_old_atmosphere_encoder():
    from research.compact_physics.source_water import snow_input

    met = np.zeros((1, 2, 13))
    met[0, 0, 7] = 1e-5
    met[0, 1, 8] = 2e-5
    co2 = np.full((1, 2), 320.0)
    unchanged = met.copy()
    encoded = snow_input.view(met, co2)
    flags = snow_input.sensitivity(met, co2, encoded)
    assert flags["rain_removed_changed_steps"] == 1 and flags["snow_removed_changes"] == 0
    np.testing.assert_array_equal(met, unchanged)
    encoded[0, 1, 7] = 2.0
    with pytest.raises(AssertionError):
        snow_input.sensitivity(met, co2, encoded)


def test_storage_requires_coincident_ice_fraction_and_liquid_deficit():
    from research.compact_physics.source_water import context

    dz = np.r_[0.0, np.full(10, 2.0)]
    mc = np.full((2, 11), 0.5)
    liq = mc.copy()
    liq[:, 0] -= 0.125
    f = np.zeros_like(mc)
    f[0, 1] = 0.5
    f[1, 0] = 0.5
    np.testing.assert_array_equal(context.phase(mc, liq, f, dz), [0.0, 0.125])
    with pytest.raises(ValueError):
        context.phase(mc, liq, f + 1, dz)


def test_thermal_differences_are_routed_once_in_the_measured_recurrence():
    from research.compact_physics.source_water import context

    def col(a, b, x):
        t = a.copy()
        t[:, 0] += b[:, 0] * x
        t[:, 1] += b[:, 1] * t[:, 0]
        return a, b, t, x, 0

    f = col(np.array([[1.0, 2.0]]), np.array([[0.5, 0.25]]), np.array([4.0]))
    c = col(np.array([[2.0, 3.0]]), np.array([[0.25, 0.125]]), np.array([6.0]))
    top, coeff, res = context.decompose(f, c)
    np.testing.assert_array_equal(top, [[1.0, 0.25]])
    np.testing.assert_array_equal(coeff + top, c[2] - f[2])
    np.testing.assert_array_equal(res, 0)
    for value in context.decompose(f, f):
        np.testing.assert_array_equal(value, 0)


def test_bottom_line_uses_the_inlet_bin_even_when_the_solution_moves_out():
    from research.compact_physics.source_water import bottom

    # A drop to a different segment by itself does not imply a negative flux.
    z = bottom.geometry(0, 1, 0.981, 0.978, 48.0, -48.0 * 0.979, 50)
    assert z["crossed"] and z["solved_location"] == 49 and z["inlet_bin"] == 50
    assert z["implicit_mm"] == pytest.approx(-0.001)
    same = bottom.geometry(0, 1, 0.981, 0.9795, 48.0, -48.0 * 0.979, 50)
    assert same["solved_location"] == 49 and not same["crossed"] and same["implicit_mm"] > 0
    assert bottom.geometry(0, 1, 1, 1, 1, 0, 50)["solved_location"] == 50
    with pytest.raises(ValueError):
        bottom.geometry(0, 1, 0.981, 0.978, 1, 0, 49)
    with pytest.raises(ValueError):
        bottom.geometry(0, 1, 0.981, np.nan, 1, 0, 50)


def test_historical_stocks_use_december_and_annual_driver_catalog():
    from research.compact_physics.source_water import historical

    ref = np.arange(50.0)
    actual = ref.copy()
    actual[[0, 34, -1]] += [2, 3, 7]
    row = historical.compare("case", "AGB", actual, ref)
    assert row["d_1961"] == 5 and row["d_1995"] == 4
    assert row["peak_growth"] == 7 and row["year_growth"] == 2010
    with pytest.raises(ValueError):
        historical.compare("case", "BGB", actual[:-1], ref)
    years = range(1961, 2011)
    inputs = [dict(year=y, original_sha=str(y), co2=300 + i) for i, y in enumerate(years)]
    catalog = {str(y): dict(sha=str(y), co2=300 + i) for i, y in enumerate(years)}
    historical.check_catalog(inputs, catalog)
    for wrong in (inputs[:-1], inputs[::-1], [*inputs[:-1], dict(inputs[-1], original_sha="other")]):
        with pytest.raises(ValueError):
            historical.check_catalog(wrong, catalog)
