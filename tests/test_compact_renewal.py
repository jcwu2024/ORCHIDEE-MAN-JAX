"""Light structural tests. No station model execution."""

from dataclasses import replace

import pytest

from research.compact_physics.winter import chain


def test_native_journal_binds_exact_posix_path_on_any_reader(tmp_path, monkeypatch):
    from pathlib import PureWindowsPath

    prefix = replace(chain.REPEAT, folder=PureWindowsPath(chain.REPEAT.folder.as_posix()))
    monkeypatch.setattr(chain, "REPEAT", prefix)
    raw = b'{"year":1961}\n{"year":1962}\n'
    (tmp_path / "years.jsonl").write_bytes(raw)
    source = dict(receipt=prefix.receipt, code=prefix.code, folder=prefix.folder.as_posix())
    log = dict(
        journal=chain.sha(raw),
        ctrl_exact=True,
        prefix=source,
        input=dict(name=prefix.name),
        complete_50=False,
        through=1962,
        years={"1961": {}},
    )
    # The minimal journal is intentionally incomplete once the header is verified.
    with pytest.raises(ValueError, match="handoff"):
        chain.verified_days(tmp_path, log, prefix)
    for wrong in (str(prefix.folder), prefix.folder.as_posix() + "/", chain.CROSS.folder.as_posix()):
        with pytest.raises(ValueError, match="journal"):
            chain.verified_days(tmp_path, dict(log, prefix=dict(source, folder=wrong)), prefix)


def test_repeat_never_accepts_cross_despite_same_december():
    weather = [dict(year=y, snow=0, half=str(y)) for y in range(1961, 2011)]
    old = dict(site="249.0-113.0", name="repeat", intervention=True, effective=dict(vcmax=55.9375), weather=weather[:2])
    now = dict(old, executed=old["effective"], weather=weather)
    chain.parent_inputs(old, now, chain.REPEAT)
    chain.parent_inputs(old, dict(now, weather=weather[:2]), chain.REPEAT, years=2)
    for prefix in (chain.CROSS, replace(chain.REPEAT, receipt=chain.CROSS.receipt)):
        with pytest.raises(ValueError, match="changed parent"):
            chain.parent_inputs(old, now, prefix)
    for modified in [
        dict(old, name="cross"),
        dict(old, weather=[weather[0], dict(weather[1], half="different")]),
    ]:
        with pytest.raises(ValueError, match="changed parent"):
            chain.parent_inputs(modified, now, chain.REPEAT)
    with pytest.raises(ValueError, match="changed parent"):
        chain.parent_inputs(old, dict(now, weather=weather[:2]), chain.REPEAT)


@pytest.mark.parametrize("leaf", [1.04e-8, 1e-8, 8.0e-9, 1.0e-160, 1.0e-290, 0.0])
def test_stock_not_area_selects_turnover_and_negative_credit(leaf):
    import jax.numpy as jnp
    import numpy as np

    from research.compact_physics import decline

    stocks = np.array([leaf, 5.0, 6.0, 24.0, 23.0, 2.0, 0.4, 0.0, 1.0, 1.0, 1.0, 1.0])
    fractions = np.array([0.1, 0.2, 0.3, 0.4]) if leaf > 0 else np.zeros(4)
    ages = np.array([2.0, 378.0, 801.0, 2000.0])
    state = jnp.asarray(np.r_[stocks, 10.0, ages, fractions])
    demand = np.zeros(12)
    demand[1] = 0.002
    new, budget, vcmax = decline.inactive_day(state, jnp.asarray(demand), jnp.asarray(51.0), jnp.asarray(40.0))
    assert bool(decline.occupied(new))
    assert bool(new[0] > 0) == bool(leaf > 0)
    assert bool(vcmax > 0) == bool(leaf > 0)
    assert new[3] > 0 and new[4] > 0
    assert new[7] > 0 and abs(budget.credit[7] - 0.00200001) < 1e-15
    assert abs(budget.npp - 1e-8) < 1e-15
    assert abs(new[:12].sum() - stocks.sum() - budget.npp + budget.dead.sum() + budget.turnover.sum()) < 1e-12
    # Source loop, sequentially reducing leaf, root and fruit with the old cohort fractions.
    expected = stocks.copy()
    expected[7] = 1e-8
    expected -= expected / (40 * 365)
    for age, fraction in zip(ages, fractions, strict=True):
        if age > 365:
            indices = [0, 5, 6]
            expected[indices] -= expected[indices] * fraction * min(0.99, 1 / (730 * (730 / age) ** 4))
    expected[6] -= expected[6] / 90
    np.testing.assert_allclose(np.asarray(new)[[0, 5, 6]], expected[[0, 5, 6]], rtol=1e-13, atol=0.0)
    np.testing.assert_array_equal((np.asarray(budget.turnover) > 0), np.isin(np.arange(12), [0, 5, 6] if leaf else [6]))


def test_no_emergency_seed_at_zero_leaf_and_no_forced_zero_of_a_signed_step():
    import jax.numpy as jnp

    from research.compact_physics import decline
    from research.monthly_coarse_graining import compact_carbon as c

    live = jnp.zeros(21).at[3].set(25.0).at[4].set(15.0).at[5].set(0.4)
    state = c.CompactCarbonState(
        live, 0.7, jnp.full(11, 289.0), jnp.full(11, 0.8), 287.0, 0.0, 0.0, 13.85, 3.0, 0.0, True
    )
    forcing = c.CompactCarbonForcing(
        jnp.zeros(48), jnp.full(48, 290.0), jnp.ones(48), jnp.full((48, 11), 289.0), jnp.full((48, 11), 0.85)
    )
    geo = c.CarbonGeometry(jnp.ones(11) / 11, jnp.ones(11) / 11)
    param = jnp.array([52.0, 0.03, 0.21, 40.0])
    out, diag = decline.depletion(state, forcing, param, geo)
    assert diag.valid and out.carbon[0] == 0 and out.vcmax == 0 and out.veget == 0 and out.carbon[3] > 0
    for val in (1e-8, -1e-8):
        _, d = decline.depletion(state, forcing._replace(gpp=forcing.gpp.at[0].set(val)), param, geo)
        assert not d.valid
    no_tree = live.at[3].set(0.0)
    assert not decline.occupied(no_tree)


def test_compile_contract_for_both_lai_arms_without_lowering():
    import jax
    import jax.numpy as jnp

    from research.compact_physics import decline
    from research.monthly_coarse_graining import compact_carbon as c

    f = jnp.ones
    plant = c.CompactCarbonState(f(21), f(()), f(11), f(11), *(f(()) for _ in range(6)), jnp.asarray(False))
    forcing = c.CompactCarbonForcing(f(48), f(48), f(48), f((48, 11)), f((48, 11)))
    geo = c.CarbonGeometry(f(11) / 11, f(11) / 11)
    new, diag = jax.eval_shape(decline.carbon_step, plant, forcing, f(4), geo)
    assert new.carbon.shape == (21,) and diag.valid.shape == () and diag.valid.dtype == jnp.bool_


def test_annual_restart_requires_layers_heat_and_grid_match():
    from types import SimpleNamespace as N

    import jax.numpy as jnp

    from research.compact_physics import activity, snow

    base = snow.hy.explicitsnow_initialize_zero_state(kjpindex=1)
    site = N(snow={k: getattr(base, k) for k in snow.LAYERS} | dict(optics={}))
    pack = snow.origin(site, N(fast=N(soil=N(ae=0.0))))
    a = jnp.array([270.0])
    pack = pack._replace(snowdz=jnp.array([[0.003, 0.002, 0.001]]), snow=jnp.array([0.3]), gtemp=a)
    surface = snow.cv.condveg_frac_snow(
        snow=pack.snow, snow_nobio=pack.snow_nobio, snowrho=pack.snowrho, snowdz=pack.snowdz, ok_explicitsnow=True
    )
    thermal = N(
        ptn=jnp.full((1, 32, 2), 270.0),
        cgrnd_snow=jnp.zeros((1, 3)),
        dgrnd_snow=jnp.zeros((1, 3)),
        lambda_snow=a,
        soilcap=a,
        soilflx=a,
    )
    fast = N(surface=surface, thermal=thermal, ground_temperature=273.15)
    assert activity.winter_inlet(pack, fast)
    for altered in (
        pack._replace(snow=pack.snow + 0.01),
        pack._replace(gtemp=a + 1),
        pack._replace(snowliq=-pack.snowdz),
    ):
        assert not activity.winter_inlet(altered, fast)
    fast.ground_temperature = 273.16
    assert not activity.winter_inlet(pack, fast)


def test_campaign_disjoint_controls_and_cumulative_limit(tmp_path):
    from research.compact_physics.renewal import cohort, schedule

    probes = set(cohort.order("probes"))
    panel = set(cohort.order("panel"))
    assert len(probes) == 15 and len(panel) == 86 and not probes & panel
    assert len([key for key in probes if cohort.roster()[key]["group"] != "control"]) == 9
    assert set(cohort.roster()) == probes | panel
    assert set(cohort.WITNESSES) <= probes
    assert not {k for k in probes if cohort.roster()[k]["role"] != "train"}
    code = "a" * 40
    ticket = schedule.tickets("panel-01", code, evidence="1" * 64, used=8400 + 43200)
    assert schedule.validate(ticket)["maximum_core_seconds"] == 115200
    with pytest.raises(ValueError):
        schedule.validate(dict(ticket, release=True))
    with pytest.raises(ValueError):
        schedule.tickets("panel-01", code, evidence="1" * 64, used=100801)
    with pytest.raises(ValueError):
        schedule.tickets("panel-01", code, subset=[cohort.PLUS], evidence="1" * 64, workers=1)
    with pytest.raises(ValueError):
        schedule.tickets("panel-01", code, evidence=None)
    assert schedule.claim(tmp_path / "case") and not schedule.claim(tmp_path / "case")


def test_half_hour_failure_order_and_unknown_check_are_distinct():
    from types import SimpleNamespace as N

    import numpy as np

    from research.compact_physics.renewal import annual, events

    assert len(events.BITS) == len(set(events.BITS)) <= 32
    bits = np.zeros((2, 48), np.uint32)
    bits[0, 9] = (1 << events.BITS.index("bad_soil")) | (1 << events.BITS.index("bad_combined"))
    days = N(clock=np.array([17568, 17616]), carbon=N(valid=np.array([True, False]), balance=np.zeros(2)))
    msg = annual.diagnose("combined", (days, {}, dict(bits=bits), dict(step=np.array([10, 1]))), None)
    assert msg["reason"] == "bad_soil" and msg["k"] == 17530 and msg["step"] == 10 and msg["year"] == 1962
    days.carbon.valid[1] = True
    bits.fill(0)
    msg = annual.diagnose("unlocalized", (days, {}, dict(bits=bits), {}), None)
    assert msg["k"] is None and msg["lo"] == 17521 and msg["hi"] == 17616


def test_failed_packet_retains_failure_and_rejects_overwrite(tmp_path):
    import numpy as np

    from research.compact_physics.renewal import records

    log = dict(files={}, status="physical_exit", key="sample", code="test", scope="pilot", release=False)
    a = np.array([1.0, -0.0])
    archive = records.save(tmp_path, log, "cut", dict(first=a))
    assert archive["first"].tobytes() == a.tobytes()
    token = records.seal(tmp_path, log)
    actual, pin = records.read(tmp_path, "test", "sample", "pilot")
    assert token == pin and actual == log and not actual["release"]
    with pytest.raises(FileExistsError):
        records.seal(tmp_path, log)
    with pytest.raises(ValueError):
        records.read(tmp_path, "other", "sample", "pilot")
    with (tmp_path / "cut.npz").open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError):
        records.read(tmp_path, "test", "sample", "pilot")


def test_recorded_empty_cohort_does_not_remove_positive_stock():
    import jax.numpy as jnp
    import numpy as np

    from research.compact_physics import decline

    leaf = 2.9696399095032525e-308  # 231.0-115.0, archived native end of 1975
    a = jnp.zeros(21).at[0].set(leaf).at[3].set(20.0)
    assert decline.occupied(a, no_area=True) and float(a[0]) == leaf
    assert not decline.occupied(a)
    assert not decline.occupied(a.at[0].set(1e-80), no_area=True)
    assert not decline.occupied(a.at[17].set(0.85), no_area=True)
    assert not decline.occupied(a.at[0].set(np.finfo(float).tiny / decline.SLA * 2), no_area=True)


def test_089_only_relocates_nine_raw_vectors_and_preserves_december_january_edges():
    from dataclasses import make_dataclass

    import numpy as np

    from research.compact_physics.winter import column, forcing

    names = forcing.source.RAW
    sample = make_dataclass("Raw", [*names, "height"])

    def year(offset):
        return sample(*[np.arange(1460).reshape(-1, 1, 1) + offset + i for i in range(9)], height=offset)

    dec, jan = year(1), year(2800)
    first = forcing.snow_boundary(dec, jan, 1961)
    second = forcing.snow_boundary(jan, jan, 1962)
    moved = forcing.snow_boundary(dec, jan, 1961, repeat_d11=True)
    repeated = forcing.snow_boundary(jan, jan, 1962, repeat_d11=True)
    for k in names:
        a, b = getattr(first, k), getattr(second, k)
        src = getattr(jan, k)
        np.testing.assert_array_equal(a[:-24], getattr(dec, k)[:-24])
        np.testing.assert_array_equal(b[20:], src[20:])
        np.testing.assert_array_equal(np.concatenate([a[-24:], b[:20]]), src[16:60])
        np.testing.assert_array_equal(getattr(moved, k)[:-24], getattr(dec, k)[:-24])
        np.testing.assert_array_equal(getattr(moved, k)[-24:], src[20:44])
        np.testing.assert_array_equal(getattr(moved, k)[-4:], getattr(repeated, k)[:4])
        np.testing.assert_array_equal(getattr(repeated, k), b)
        assert not np.shares_memory(a, getattr(dec, k)) and not np.shares_memory(b, src)
    assert first.height == 1 and second.height == 2800
    assert column.WINDOWS["shift089"] == (421, 17233, 19104)
    assert forcing.POINTS["shift089"] == "089.0-119.0"
    with pytest.raises(ValueError, match="wet storm"):
        forcing.snow_boundary(dec, replace(jan, Snowf=jan.Snowf * 0), 1961)
    with pytest.raises(ValueError, match="two-year"):
        forcing.snow_boundary(dec, jan, 1963)


def test_only_the_claimed_training_site_gets_one_sided_vcmax_change():
    import numpy as np

    from research.compact_physics.renewal import cohort

    for name, site, base, lo, hi in (
        ("141", cohort.WARM, 65.811563, 59.23040670000001, 72.39271930000001),
        ("249", cohort.NATURAL, 55.9375, 50.34375, 61.53125000000001),
    ):
        src = np.array([base, 0.011, 0.35, 5.0])
        record = dict(isolation="train", site=site)
        for arm, v in ((site + "-vc090", lo), (site + "-vc110", hi), (site, base)):
            values = cohort.parameters(arm, src, record)
            np.testing.assert_array_equal(values, [v, 0.011, 0.35, 5.0])
            assert src[0] == base and arm.startswith(name)
            if v != base:
                with pytest.raises(ValueError, match="parameter baseline"):
                    cohort.parameters(arm, src, dict(record, isolation="dev"))


def test_observed_ice_is_not_an_auxiliary_fraction_or_a_prior_zero():
    import numpy as np

    from research.compact_physics.renewal import events, evidence

    bits = np.zeros(48, dtype=np.uint32)

    def put(field, times):
        bits[times] |= np.uint32(1 << events.BITS.index(field))

    put("actual_ice", [3, 4, 9, 10, 47])
    put("hydro_fraction", [2, 3, 10, 47])
    put("no_ice_supply", [4, 9])
    put("supply_out", [5, 9, 12])
    put("supply_in", [6, 10, 13])
    put("uptake", [6, 13])
    put("solid_input", [1, 2])
    put("layer", [1])
    put("in_snow", [2])
    result = evidence.episodes(dict(bits=bits.reshape(1, 48), clock=np.array([48])))
    assert result["aux_only"] == 1 and result["gap_only"] == 2
    assert result["concurrent"]["steps"] == 3
    assert result["concurrent_supply_block"]["steps"] == 0
    assert result["after_joint"]["with_block_then_uptake"] == 0
    assert result["supply_block"]["steps"] == 1
    assert result["after"]["with_block_then_uptake"] == 1
    assert result["after"]["intervals"] == 2
    event = result["after"]["examples"][0]
    assert event["last_ice"] == 5 and event["uptake"] == 7
    assert result["solid_input"]["steps"] == 2 and result["layer"]["steps"] == 1
    put("bad_energy", [28])
    with pytest.raises(ValueError, match="failed step"):
        evidence.episodes(dict(bits=bits, clock=[48]))


def test_scoring_uses_endpoints_and_counts_one_true_zero():
    import numpy as np

    from research.compact_physics.renewal import alignment, evidence

    x = np.zeros((18250, 10))
    y = x.copy()
    y[364::365, 2] = np.arange(50)
    y[364::365, 3] = np.arange(50)[::-1]
    response = alignment.response(x, y)
    assert response["AGB"]["net15"] == 15 and response["BGB"]["net15"] == -15
    assert response["AGB"]["net49"] == 49 and response["BGB"]["net49"] == -49
    stocks = np.zeros((3, 21))
    stocks[:, 0] = [1.1e-8, 5.0e-9, 0.0]
    stocks[:, 3] = 21.0
    days = x[:3].copy()
    days[:, 6] = stocks[:, :12].sum(1)
    z = evidence.pool_log(dict(carbon=stocks, days=days, vegetation=np.array([1.0, 1.0e-12, 0.0])))
    assert z["first_tiny"] == 2 and z["first_zero"] == 3 and z["tiny_days"] == 1
    assert z["zero_days"] == 1 and z["end_stems"][2] == 21.0


def test_decline_window_selection_uses_measured_leaf_stock_not_area_or_status():
    import numpy as np

    from research.compact_physics.renewal import continuation

    x = np.ones(4 * 365)
    assert continuation.select(x) == {}
    x[730:] = 1e-10
    assert continuation.select(x) == {1963: ["tiny"]}
    x[1095:] = 0
    assert continuation.select(x) == {1963: ["tiny"], 1964: ["absent"]}
    x[850:] = 0
    assert continuation.select(x) == {1963: ["tiny", "absent"]}
    assert continuation.select(x[:730], pilot=True) == {1962: ["readback"]}
    x[-1] = -1
    with pytest.raises(ValueError, match="leaf series"):
        continuation.select(x)


def test_supervision_projection_never_fills_missing_snow_canopy_or_uses_outlet_as_inlet():
    import numpy as np

    from research.compact_physics.renewal import qualification

    trace = dict(clock=np.arange(49, 97), gpp=np.zeros(48), growth=np.ones(48))
    for k in ("humrel", "qsurf"):
        trace[k] = np.arange(48, dtype=float)
        trace["exit_" + k] = trace[k] + 1
    for k in ("shumdiag", "stempdiag", "roots", "moisture"):
        trace[k] = np.arange(48 * 11, dtype=float).reshape(48, 11)
    daily = np.zeros((2, 10))
    fields, sl = qualification.select_targets(trace, daily)
    assert sl == slice(1, 2)
    assert len(fields) == 10 and "lai" not in fields
    np.testing.assert_array_equal(fields["roots"][0], trace["roots"][-1])
    assert fields["next_humrel"][0] == 48 and fields["humrel"][0, 0] == 0
    for k in qualification.native_targets.DAWN:
        trace[k] = np.ones(48)
    fields, _ = qualification.select_targets(trace, daily)
    assert len(fields) == 15
    late = dict(trace, clock=trace["clock"] + 7 * 17520 - 48)
    targets, sl = qualification.select_targets(late, daily[:1], start_day=7 * 365)
    assert sl == slice(0, 1)
    for k in targets:
        np.testing.assert_array_equal(targets[k], fields[k])
    with pytest.raises(ValueError, match="unaligned"):
        qualification.select_targets(late, daily[:1], start_day=7 * 365 + 1)
    trace["lai"][-1] = 0.8
    with pytest.raises(AssertionError):
        qualification.select_targets(trace, daily)
    trace["lai"][-1] = 1.0
    trace["exit_humrel"][21] = 0.0
    with pytest.raises(AssertionError):
        qualification.select_targets(trace, daily)


def test_native_extensions_reject_changed_scope_and_overallocation():
    from research.compact_physics.renewal import confirm

    cap = 216000 - 4 * 8400
    assert confirm.COST == 33600
    for key in ("cold", "previous", "shift089", "proof"):
        assert confirm.verify_roles("window-test-01", key, 0, 216000)
    for rank, work in enumerate(confirm.WORK):
        for key in work:
            assert not confirm.verify_roles("window-01", key, rank, cap)
            with pytest.raises(ValueError, match="research scope"):
                confirm.verify_roles("window-01", key, (rank + 1) % 4, cap)
            with pytest.raises(ValueError, match="ceiling"):
                confirm.verify_roles("window-01", key, rank, cap + 1)
            with pytest.raises(ValueError, match="preflight"):
                confirm.verify_roles("window-test-01", key, 0, 0)
    with pytest.raises(ValueError, match="research scope"):
        confirm.verify_roles("window-01", "previous", 0, 0)
    assert confirm.request("previous") == confirm.request("late") == ("leaf221", True, 13)


def test_independent_reader_checks_the_original_half_hour_clock_and_exit(tmp_path):
    import numpy as np

    from research.compact_physics.renewal import confirm, records

    n = 29
    stamp = np.arange(1, 48 * n + 1) + 7 * 17520
    table = np.zeros((n, 10))
    targets = {k: np.zeros(confirm.native_targets.shape(k, n)) for k in confirm.cache.TARGETS}
    meta = {
        "input": {"site": "221.0-107.0", "intervention": False},
        "test_only": True,
        "ctrl_exact": False,
        "1968": {"watch": {"daily": records.sha(table.tobytes())}},
    }
    values = dict(
        targets,
        clock=stamp,
        days=table,
        gpp=np.zeros(n * 48),
        step_mc=np.zeros((n * 48, 11)),
        step_roots=np.zeros((n * 48, 11)),
        exit_humrel=np.zeros(n * 48),
        exit_qsurf=np.zeros(n * 48),
    )
    for label in ("valid", "clock", "outlet"):
        folder = tmp_path / label
        folder.mkdir()
        m = dict(meta, files={})
        entries = {k: v.copy() for k, v in values.items()}
        if label == "clock":
            entries["clock"] -= 48
        elif label == "outlet":
            entries["exit_humrel"][23] = 1
        records.save(folder, m, "native-1968", entries)
        if label == "valid":
            confirm.read_windows(folder, m, "previous")
        else:
            with pytest.raises(AssertionError):
                confirm.read_windows(folder, m, "previous")


def test_supervision_does_not_relabel_a_partial_day_as_midnight():
    import numpy as np

    from research.compact_physics.renewal import qualification

    with pytest.raises(ValueError, match="unaligned"):
        qualification.select_targets(dict(clock=np.arange(2, 50)), np.zeros((2, 10)))


def test_surface_flux_pair_retains_historic_steps_independently_of_cold_day():
    import numpy as np

    from research.compact_physics.renewal.qualification import heat_detail

    trace = dict(clock=np.arange(1, 35041), soilflx=np.zeros(35040))
    data = dict(soilflx=np.zeros(35040))
    data["soilflx"][[0, 18790, 18791]] = 2e-8
    observed = heat_detail(trace, data)
    assert observed["over"] == 3 and observed["after_establishment"] == 2
    assert [v["k"] for v in observed["original_pair"] if v["over"]] == [18791, 18792]


def test_research_biomass_and_process_budgets_are_separate_from_strict_equivalence():
    import numpy as np

    from research.compact_physics.renewal import alignment as a

    rows = [
        dict(year=year, role=k, scaled=2.0, **{"err_" + n: 1e-9 for n in a.paired.KEPT})
        for year in range(1961, 2011)
        for k in ("first", "last")
    ]
    with pytest.raises(ValueError, match="coverage"):
        a.use_view(rows[:-1])
    x = np.zeros((18250, 10))
    y = x.copy()
    y[-1, 2] = 2.0e-7
    pair = dict(daily=a.audit.ten(x, y), annual=a.use_view(rows))
    budget = a.eco_handoff.budget(x, y, pair)
    assert not pair["daily"]["passed"] and budget["biomass"] and budget["processes"]
    rows[0]["err_column.fast.qsurf"] = 2.0e-7
    budget = a.eco_handoff.budget(x, y, dict(pair, annual=a.use_view(rows)))
    assert budget["biomass"] and not budget["processes"]


def test_source_order_top_layer_diagnostic_is_confined_to_cold_no_throughflow():
    import numpy as np

    from research.compact_physics.renewal import switch

    row = {
        k: np.array([[v]])
        for k, v in dict(
            snowliq=4.486355957131025e-7, snowtemp=272.7326345312762, snowrho=119.7416382, snowdz=0.00157787
        ).items()
    }
    result = switch.refreeze_layer(row, 0)
    assert result["liquid_limited"] and abs(result["raw"]) < 1e-18 and result["top"] >= 0
    for key, val in (("snowtemp", 273.2), ("snowliq", -1e-7), ("snowliq", 1e-4), ("snowdz", 0.0)):
        with pytest.raises(ValueError):
            switch.refreeze_layer({**row, key: np.array([[val]])}, 0)


def test_scientific_onset_includes_all_fields_and_separates_point_and_series():
    import numpy as np

    from research.compact_physics.renewal import judge

    d = np.ones((18250, 10))
    p = np.ones((50, 4))

    def evaluate():
        score = judge.oracle.original_score(judge.oracle.year_means(d), p)
        return judge.deviations(d, p, score)

    assert evaluate()["first"] is None
    d[365:730, [1, 2]] += 0.002
    result = evaluate()
    assert result["first"] == 1962 and result["first_fields"] == "AGB,NPP"
    assert not result["series_fields"] and not result["last15"]
    d[-365:, 3] += 0.04
    result = evaluate()
    assert result["n_years"] == 2 and result["last15"] == 1 and result["worst_year"] == 2010
    assert result["series_fields"] == result["worst_field"] == "BGB"


def test_gap_does_not_imply_hydrological_ice_in_a_warm_soil():
    import numpy as np

    from research.compact_physics.renewal import evidence

    total = np.full((2, 11), 0.12432160626307869)
    mcr = 0.057
    liquid = np.minimum(total, mcr + (total - mcr))
    frozen = np.zeros_like(liquid)
    before = liquid.copy()
    check = evidence.phase_check(total, liquid, frozen, mcr)
    assert check["raw"] == 2 and check["different"] == 22
    assert check["live_equals_null"] and not check["corroborated"]
    np.testing.assert_array_equal(before, liquid)
    frozen[1, 3] = 0.2
    liquid[1, 7] -= 0.0002
    check = evidence.phase_check(total, liquid, frozen, mcr)
    assert check["same_layer"] == 1 and not check["corroborated"] and check["not_explained"] == 1
    frozen[1, 7] = 0.03
    check = evidence.phase_check(total, liquid, frozen, mcr)
    assert check["corroborated"] == 1 and not check["not_explained"]


def test_natural_window_distinguishes_ice_thaw_uptake_and_a_second_freeze():
    import numpy as np

    from research.compact_physics.renewal import natural

    n = 6
    x = {
        k: np.zeros(n)
        for k in (
            "precip_snow",
            "melt",
            "vevapsno",
            "soil_balance",
            "combined_balance",
            "energy_balance",
            "snow_balance",
            "gpp",
        )
    }
    x.update(
        clock=np.arange(17521, 17521 + n),
        mc=np.full((n, 11), 0.22),
        entering=np.zeros((n, 11)),
        previous_mc=np.full((n, 11), 0.22),
        previous_liquid=np.full((n, 11), 0.22),
        area=np.ones(n),
        rootsink=np.zeros((n, 11)),
        snowdz=np.zeros((n, 3)),
        exit_humrel=np.ones(n),
        total_h=np.ones(n),
    )
    for field in ("roots", "roots_in", "total_roots", "us", "total_us"):
        x[field] = np.ones((n, 11))
    x["entering"][[0, 4], 0] = 0.1
    x["liquid"] = 0.02 + (1 - x["entering"]) * (x["mc"] - 0.02)
    x["previous_liquid"][0, 0] = 0.2
    x["rootsink"][[2, 5], 0] = 0.1
    x["exit_humrel"][0] = 0
    x["gpp"][1] = 1.0
    cfg = dict(mcr=0.02, dz_mm=[0.0] + [2.0] * 10)
    s = natural.thaw(x, cfg)
    assert s["step1_co_located"] and s["ice_steps"] == 2 and s["frozen_cutoff"] == 1
    assert s["first_clear"] == 17522 and s["next_not_clear"] == 17525
    assert s["positive_after"] == 17523 and s["clear_mm"] == 0.1 and s["total_mm"] == 0.2
    x["rootsink"][2] = 0
    assert natural.thaw(x, cfg)["positive_after"] is None
    x["entering"][0] = 0
    assert not natural.thaw(x, cfg)["step1_co_located"]


def test_gone_reads_depth_and_preserves_the_failed_water_balance():
    import numpy as np

    from research.compact_physics.renewal.snow_loss import gone_read

    row = dict(
        in_snowrho=np.full(3, 160.0),
        in_snowdz=np.array([1e-8, 0.0, 0.0]),
        out_snowrho=np.full(3, 160.0),
        out_snowdz=np.zeros(3),
        out_snowmelt=0.0,
        snow_balance=-1.6e-6,
    )
    result = gone_read(row)
    assert result["tiny"] and result["source_melt"] == 0.0
    assert result["source_residual"] == result["local"]
    assert abs(result["local"]) > 1e-8 and abs(result["unexplained"]) < 1e-20
    assert row["in_snowdz"][0] == 1e-8
    for depth in (0.0, np.nextafter(1e-8, np.inf)):
        assert not gone_read(dict(row, in_snowdz=np.array([depth, 0, 0])))["tiny"]


def test_archive_binds_all_state_bits_and_excludes_the_rejected_year():
    import numpy as np

    from research.compact_physics.renewal.judge import checkpoint_audit

    stub = {str(i): np.array([0.0, 1.0]) for i in range(70)}
    first = {"day." + k: v[0] for k, v in stub.items()}
    copies = {"cut-1961": {k: v[0] for k, v in stub.items()}, "last-safe": {k: v[1] for k, v in stub.items()}}
    row = dict(
        status="physical_exit",
        files=copies,
        through=1962,
        validated_days=730,
        restarts={"1961": dict(bits_different=0, passed=True)},
        calls=[
            dict(kernel="events-tables-365", clock=k, wall_s=1.0, cpu_s=0.9) for k in (48, 17520, 35040, 35040, 52560)
        ],
        exit=dict(k=35045, lo=35041, hi=52560, year=1963, day=1, step=5, clock=35045),
    )

    def audit():
        return checkpoint_audit(row, stub, stub, first, copies.__getitem__)

    z = audit()
    assert z["through"] == 1962 and z["safe"] and z["cuts"] == 1
    assert {k: v["calls"] for k, v in z["times"].items()} == dict(main=2, restart=1, start=1, rejected=1)
    copies["cut-1961"]["69"] = -0.0
    with pytest.raises(ValueError, match="differs from December"):
        audit()
    copies["cut-1961"]["69"] = 0.0
    row["exit"]["step"] = 6
    with pytest.raises(ValueError, match="failed clock"):
        audit()
    row["exit"]["step"] = 5
    row["calls"].pop()
    with pytest.raises(ValueError, match="clock sequence"):
        audit()


def test_returned_prefix_preserves_phase_and_exposes_missing_input_channel():
    from types import SimpleNamespace

    import numpy as np

    from research.compact_physics.renewal.qualification import exchanged

    met = np.arange(2 * 48 * 13, dtype=float).reshape(2, 48, 13)
    met[0, 0, 7] = 0.0
    z = dict(
        clock=np.array([48, 96]),
        obs=np.zeros((2, 6)),
        moisture=np.zeros((2, 11)),
        roots=np.zeros((2, 11)),
        lai=np.zeros(2),
        veget=np.zeros(2),
        vcmax=np.zeros(2),
        temp_growth=np.full(2, 25.0),
        inundation=np.zeros(2),
    )
    target = {}
    for k in ("humrel", "qsurf"):
        z[k] = np.arange(96).reshape(2, 48)
        z["next_" + k] = np.array([48, 96])
        target[k] = z[k] + 1
    for k in ("growth", "shumdiag", "stempdiag"):
        z[k] = target[k] = np.zeros((2, 48))
    d = SimpleNamespace(met=met, new_year=np.zeros(2), end_clock=z["clock"], air=SimpleNamespace(ccanopy=met[..., 0]))
    weather = np.concatenate((met[..., :8], met[..., 9:], met[..., :1]), axis=-1)
    weather[..., 7] = np.log1p(met[..., 7] * 1800.0)
    sample = SimpleNamespace(
        target=SimpleNamespace(**target),
        moisture=z["moisture"],
        roots=z["roots"],
        plant=np.zeros((2, 8)),
        weather=weather,
    )
    case = SimpleNamespace(case=SimpleNamespace(days=d), sample=sample, obs=z["obs"])
    side = dict(precip_rain=met[..., 7] * 1800, precip_snow=met[..., 8] * 1800)
    report = exchanged(case, z, side)
    assert report["raw_snow_steps"] == 96 and not report["network_snow_channel"]
    assert report["snow_only_steps"] == 1 and report["snow_only_mm"] == side["precip_snow"][0, 0]
    weather[0, 0, 7] = np.log1p(side["precip_snow"][0, 0])
    with pytest.raises(AssertionError):
        exchanged(case, z, side)
    weather[0, 0, 7] = 0.0
    sample.target.humrel[0, -1] += 1
    with pytest.raises(AssertionError):
        exchanged(case, z, side)
    sample.target.humrel[0, -1] -= 1
    weather[..., 8] = met[..., 8]
    with pytest.raises(AssertionError):
        exchanged(case, z, side)


def test_recovery_does_not_authorize_a_teacher_or_mix_pilot_with_native():
    from research.compact_physics.renewal import decision

    key = "319.0-057.0"
    row = dict(key=key, role="train", program="complete", paper_ok="True", paired="", receipt="X")
    assert decision.forward(row) == "paper_only"
    assert decision.forward(dict(row, program="short")) == "unfinished"
    assert decision.forward(dict(row, program="physical_exit", new_reason="bad_snow")) == "isolate_balance"
    assert decision.forward(dict(row, paired="True", paper_ok="False")) == "paper_departure"
    assert decision.forward(dict(row, paired="False", d7_same_input="True")) == "paper_and_d7_only"
    label = dict(teacher=False, receipt="X", returned_cache=dict(samples=901550), switch_exact=True, prefix_exact=True)
    cases = dict(checks={"cold": dict(pilot=True, site=key)}, jobs={"snow319": "42"})
    sample = decision.cold(row, label, cases, None)
    assert sample["d10_cache"] and not sample["continuous_reference"] and sample["supervision_ok"] is None
    assert not sample["teacher"]
    native = dict(
        pilot=False,
        site=key,
        late=False,
        ctrl_exact=True,
        compact="X",
        resumed=dict(clock=17520),
        key="snow319",
        receipt="native",
    )
    fields = dict(fields=15, samples=450775, beyond=0)
    y = dict(
        observer=True,
        days=dict(days=365, over_days=0, zero_mismatch=0),
        supervision=fields,
        signs=dict(roots=0),
        process=dict(
            n=17520,
            values=17520,
            over=1,
            fields={"soilflx": dict(over=1)},
            heat_clocks=[61],
            events={"root_active": 0, "snow_layer": 1},
        ),
    )
    cases["checks"]["snow319"] = dict(native, coverage={"1961": y, "1962": dict(y)})
    r = decision.cold(row, label, cases, None)
    assert r["supervision_ok"] and r["process_over"] == 2 and not r["teacher"]
    assert r["process_events"] == 2 and r["differing_events"] == "snow_layer"
    assert r["native_job"] == "42" and r["same_input_15"] and r["process_fields"] == "soilflx"
    fields["samples"] -= 1
    with pytest.raises(ValueError, match="full supervision"):
        decision.cold(row, label, cases, None)


def test_endpoint_response_is_a_change_from_each_own_nominal_not_a_gradient():
    import numpy as np

    from research.compact_physics.renewal import alignment, cohort, decision

    p = {k: None for k in ("initial", "materials", "weather", "effective", "date0", "deck", "salinity", "tide", "arjv")}
    p.update(site=cohort.NATURAL, parameters=[10.0, 1.0, 0.1, 12.0])
    key = cohort.PLUS
    a = np.zeros((18250, 10))
    base = dict(input=p, native=a + 10, compact=a + 1)
    a[-1, 2:4] = [-2, 3]
    arm = dict(input=dict(p, parameters=[11.0, 1.0, 0.1, 12.0]), native=a + 10, compact=2 * a + 1)
    pair = dict(platform="Windows", first_day_driver_years=1, paired=False)
    source = [dict(key=k, **pair) for k in (key, cohort.NATURAL)]
    x, y = decision.responses({key: alignment.parameter_effect(key, base, arm)}, source)
    assert x["native_terminal_delta"] == -2 and x["compact_terminal_delta"] == -4
    assert y["native_net15_delta"] == 3 and y["net15_delta_error"] == 3
    assert not x["gradient"] and not y["arm_paired"] and x["base_driver_years_different"] == 1


def test_foliage_zero_and_micro_stock_differ_even_with_the_same_inactive_canopy():
    import numpy as np

    from research.compact_physics.renewal.alignment import leaf_comparison

    carbon = np.zeros((3, 21))
    carbon[:, 0] = [0, 4.0e-308, 1e-8]
    carbon[2, 17] = 1.0
    view = {"column.plant." + k: np.zeros(3) for k in ("lai", "veget", "vcmax")}
    view["column.plant.carbon"] = carbon
    other = {k: v.copy() for k, v in view.items()}
    other["column.plant.carbon"][1, 0] = 0
    result = leaf_comparison(view, other)
    assert result["tiny"] == dict(native=1, compact=0, mismatch_years=[1962])
    assert result["empty"] == dict(native=1, compact=2, mismatch_years=[1962])
    assert result["stock_without_cohorts"]["mismatch_years"] == [1962]
    assert result["inactive"] == dict(native=3, compact=3, mismatch_years=[])
    assert not result["no_area"]["mismatch_years"]


def test_descriptive_drainage_difference_never_substitutes_a_native_reference():
    from research.compact_physics.renewal.decision import failures

    row = dict(key="other", role="test", through=1963)
    v = dict(
        soil_balance=1e-3,
        bottom_a=1.0,
        bottom_b=-0.1,
        bottom_in=0.12,
        bottom_after=0.052,
        bottom_bin=3,
        implicit=-1e-3,
        corrected=0.0,
        drainage=0.0,
        last_sink=0.03,
    )
    record = {"exit": dict(reason="bad_soil", terms=v, k=52561)}
    z = failures(row, record, {})
    assert z["soil"] == 1e-3 and z["residual_after_accounting_mm"] == 0
    assert z["after"] < z["zero"] < z["before"] and z["reason"] == "bad_soil"
    assert "old_fortran_fixed_matrix" not in z and "old_full_fixed_matrix" not in z
    assert v["drainage"] == 0.0 and v["soil_balance"] == 1e-3


def test_first_ten_column_difference_keeps_a_subthreshold_sign_flip():
    import numpy as np

    from research.compact_physics.renewal.alignment import earliest

    native = np.zeros((366, 10))
    history = dict(
        days=native.copy(), carbon=np.ones((366, 21)), vegetation=np.full(366, 0.5), uncut=np.zeros(366, bool)
    )
    assert earliest(native, history) is None
    native[365, 0] = 5e-9
    event = earliest(native, history)
    assert event["end"] == 17568 and event["year"] == 1962 and event["day"] == 1
    assert event["sign_changed"] and not event["flux_or_stock_over"]
    history["days"][364, 1] = -1.1e-8
    assert earliest(native, history)["end"] == 17520


def test_whole_station_recovery_never_retries_a_physical_rejection(tmp_path, capsys):
    from research.compact_physics.renewal.recover import room

    states = {"one": "complete", "two": "short", "three": "physical_exit"}
    for name in states:
        (tmp_path / name).mkdir()
        (tmp_path / name / "receipt").touch()

    def check():
        return room(tmp_path, [*states, "four"], {}, lambda _, k: states[k])

    assert check() == ["two", "four"]
    states["two"] = "error"
    assert check() == ["four"]
    assert "isolated two" in capsys.readouterr().out
    states["two"] = "short"
    (tmp_path / "four").mkdir()
    (tmp_path / "four" / "run.json").touch()
    assert check() == ["two"]
    assert "isolated four" in capsys.readouterr().out
    states["two"] = "unknown"
    with pytest.raises(ValueError, match="unrecognized"):
        check()


def test_window_recovery_only_fills_a_missing_whole_case(tmp_path):
    from research.compact_physics.renewal import confirm_read, recover

    for folder, case in (("window-01", "snow319"), ("window-02", "snow329")):
        path = tmp_path / folder / case
        path.mkdir(parents=True)
        (path / "receipt").touch()
    a = confirm_read.completed(tmp_path, "1", "2")
    assert a["snow319"][1] == "1" and a["snow329"][1] == "2" and len(a) == 2
    (tmp_path / "window-02/snow319").mkdir()
    (tmp_path / "window-02/snow319/receipt").touch()
    with pytest.raises(ValueError, match="repeated"):
        confirm_read.completed(tmp_path, "1", "2")
    assert recover.windows(["snow319"], 1, 8400, 207600)["maximum_core_seconds"] == 8400
    for keys, n, d in ((["snow319"], 1, 207601), (["unknown"], 1, 0), (["snow319", "snow319"], 2, 0), (["late"], 2, 0)):
        with pytest.raises(ValueError):
            recover.windows(keys, n, 8400, d)


def test_185_same_clock_and_failure_replay_keeps_three_distinct_positional_systems():
    from research.compact_physics.renewal import drain

    for year, day, step, k in drain.WINDOWS:
        assert ((year - 1961) * 365 + day - 1) * 48 + step == k
    systems = []
    for i in (1, 2, 3):
        item = {name: [i] * 11 for name in ("e", "f", "g", "rhs", "liquid", "sink")}
        item.update(mask=1, free=1, top=i, k=0.0, a=2.0, b=-1.0)
        systems.append(item)
    lines = drain.scalar_inputs([0.1] * 11, systems).splitlines()
    assert len(lines) == 7
    assert [float(line.split()[2]) for line in lines[2::2]] == [1, 2, 3]
    with pytest.raises(ValueError):
        drain.scalar_inputs([0.1] * 11, systems[:2])
    entry = dict(systems[0], tri=[0.25] * 11, used=0.6, mcr=0.1, bin=2, dt=1 / 48)
    result = drain.describe(entry)
    assert result["after"] < result["zero"] < result["before"]
    assert result["implied"] == -0.5 / 48 and result["sink_sum"] == 11


def test_cold_timing_excludes_other_modes_and_the_two_standalone_decline_windows():
    from research.compact_physics.renewal.decision import prefix_time

    def call(k, mode="witness"):
        return dict(kernel=mode + "-tables-365", clock=k, wall_s=2.0, cpu_s=1.5)

    rows = [call(48), call(48, "plain"), call(17520), call(35040), call(140160), call(227760)]
    assert prefix_time(rows, "witness") == dict(witness_wall_s=6.0, witness_cpu_s=4.5)
    with pytest.raises(ValueError, match="cold calls"):
        prefix_time(rows + [call(35040)], "witness")
    with pytest.raises(ValueError, match="cold calls"):
        prefix_time(rows, "plain")


def test_cycle_readout_separates_shortwave_hash_and_label_equality():
    from research.compact_physics.renewal import cohort, decision

    row = dict(key=cohort.WARM, role="train", receipt="p")
    label = dict(
        teacher=False,
        receipt="p",
        returned_cache=dict(samples=901550),
        switch_exact=True,
        prefix_exact=True,
        independent=dict(
            reference=dict(platform="Windows"),
            supervision=dict(fields=15, samples=901550, beyond=0),
            process=dict(n=35040, values=70080, over=0, fields={}, events={}),
        ),
        days_vs_native=dict(over_days=0, zero_mismatch=0),
    )
    scores = dict(first_weather_differences={"1962": ["swdown"], "1963": ["swdown"]})
    report = decision.cold(row, label, {}, scores)
    assert report["driver_first_day_mismatches"] == 1 and report["driver_details"] == "1962/swdown"
    assert report["supervision_ok"] and not report["teacher"]
    assert not report["same_input_15"]
    absent = decision.cold(row, label, {"checks": {}}, scores, linux=True)
    assert not absent["continuous_reference"] and absent["supervision_ok"] is None


def test_missing_linux_control_ticket_cannot_duplicate_a_measured_case_or_reset_budget(monkeypatch):
    from research.compact_physics.renewal import onsite

    spec = onsite.ticket("f" * 64)
    assert set(spec["inputs"]) == {"warm", "natural"}
    assert spec["before"] == 149436 and spec["maximum"] == 16800
    assert not spec["release"] and spec["before"] + spec["maximum"] <= 216000
    with pytest.raises(ValueError):
        onsite.ticket("incomplete")
    monkeypatch.setitem(onsite.windows.SOURCES, "warm", onsite.ORIGINS["warm"])
    with pytest.raises(ValueError, match="already"):
        onsite.ticket("f" * 64)


def test_control_record_requires_binding_exact_restart_read_and_matching_job(tmp_path):
    from research.compact_physics.renewal import confirm_read, onsite, records

    directory = tmp_path / "warm"
    directory.mkdir()
    m = dict(
        job="95",
        charged_or_reserved_before=onsite.BEFORE,
        input=dict(site="141.0-075.0"),
        january=[1, 2],
        compact_trial=onsite.ORIGINS["warm"][1],
    )
    proof = dict(**onsite.ticket("3" * 64), checks=dict(warm=onsite.binding(m)), receipt="2" * 64)
    pin = records.write(directory / "run.json", records.encode(m))
    (directory / "receipt").write_text(pin)
    log = tmp_path / "warm.log"
    line = f"control complete warm {pin} {proof['receipt']}\n"
    log.write_text(line)
    assert confirm_read.control_record(tmp_path, "95", "warm", proof) == pin
    for job, token, output in (
        ("95", proof, line + line),
        ("94", proof, line),
        ("95", dict(proof, checks={"warm": "d" * 64}), line),
        ("95", proof, "finished\n"),
    ):
        log.write_text(output)
        with pytest.raises(ValueError, match="control completion"):
            confirm_read.control_record(tmp_path, job, "warm", token)


def test_separate_paper_means_from_endpoints_and_isolate_prefixes():
    from research.compact_physics.renewal import decision

    row = dict(program="physical_exit", paper_ok="")
    assert not decision.endpoint_summary(row, {})
    with pytest.raises(ValueError, match="prefix"):
        decision.endpoint_summary(row, {"paper": {}})
    row.update(
        program="complete",
        annual_pass="197",
        paper_ok="False",
        paper_first="1971",
        paper_first_fields="GPP",
        paper_series_fields="NPP",
        paper_n_years="2",
        paper_last15="0",
    )
    for name in ("AGB", "BGB"):
        row.update({name: "25", "delta15_" + name: "2", "net49_" + name: "21", "paper_" + name + "_gap": "0.5"})
    score = dict(
        passed=False,
        annual_by_field=[50, 50, 49, 48],
        peak_signed=[-0.001, 0.002, 0.1, 0.1],
        year=[2008, 1965, 1971, 1973],
    )
    data = decision.endpoint_summary(row, {"paper": score})
    assert data["annual_over_fields"] == "GPP,NPP" and not data["annual_biomass_over"]
    assert data["AGB_peak_mean_gap"] == -0.001 and data["AGB_dec2010_gap"] == "0.5"
    assert data["BGB_net15"] == "2" and data["BGB_net49"] == "21"
    score["annual_by_field"] = [49, 50, 49, 49]
    assert decision.endpoint_summary(row, {"paper": score})["annual_biomass_over"]


def test_disconnected_decline_years_require_own_calendar_and_stock_signatures():
    import numpy as np

    from research.compact_physics.renewal import confirm_read, records

    states = {"column.clock": np.arange(1, 14) * 17520}

    def tick(i):
        return records.tree_signature({k: v[i] for k, v in states.items()})

    segment = {"clock": 48 * np.arange(1, 366), **{str(i): None for i in range(53)}}
    entry = dict(year=1968, initial=tick(6), final=tick(7), zero_seed=True)
    with pytest.raises(ValueError, match="decline year"):
        confirm_read.decline_readback(1973, segment, states, entry, None)
    for change in (dict(initial=tick(11)), dict(final=tick(12)), dict(zero_seed=False)):
        with pytest.raises(ValueError, match="decline boundaries"):
            confirm_read.decline_readback(1968, segment, states, dict(entry, **change), None)
    with pytest.raises(AssertionError):
        confirm_read.decline_readback(1968, segment, states, entry, None)


def test_supervision_failures_can_follow_subthreshold_nodal_water_without_changing_the_gate():
    import numpy as np

    from research.compact_physics.renewal import departures as d

    dz = np.arange(11, dtype=np.float64)
    p = dict(mcw_mineral=0.057, mcf_mineral=0.071, mcs_mineral=0.41)
    cfg = dict(materials=p, dz_mm=dz.tolist())
    liq = np.full((2, 11), 0.064)
    trial = liq.copy()
    trial[1, 0] += 1.0e-9
    np.testing.assert_allclose(d.layers(liq, dz), np.tile((dz + np.r_[dz[1:], 0]) * 0.032, (2, 1)))
    a, b = (d.wetness(x, dz, p) for x in (liq, trial))
    np.testing.assert_allclose(a, 0.5)
    assert not d.failures(liq, trial).any()
    z = dict(liquid=liq, clock=np.array([48, 49]))
    summary, rows = d.profile_trace("shumdiag", z, a, dict(liquid=trial), b, cfg)
    assert [(row["level"], row["k"]) for row in rows] == [(1, 49)]
    assert summary["interior_cells"] == 1 and summary["changed_failure_mask"] == 0
    assert summary["unbounded_slope"] == pytest.approx(1 / 0.014)
    assert summary["unbounded_gap_error"] < 1e-14
    b[1, :] = 0
    ambiguous, rows = d.profile_trace("shumdiag", z, a, dict(liquid=trial), b, cfg)
    assert ambiguous["unknown_cells"] == 11 and all(r["reread_compact"] is None for r in rows)


def test_temperature_read_checks_actual_layer_and_source_phase():
    import numpy as np

    from research.compact_physics.renewal import departures as d

    x = np.full((2, 32), 300.0)
    y = x.copy()
    y[0, 10] += 1e-7
    y[1, 11] += 1e-7
    raw = dict(clock=np.array([17520, 17521]), temperature=x)
    cfg = dict(materials={}, dz_mm=[])
    info, rows = d.profile_trace("stempdiag", raw, x[:, :11], dict(temperature=y), y[:, :11], cfg)
    assert len(rows) == 1 and (rows[0]["level"], rows[0]["k"]) == (11, 17520)
    assert info["compact_read_error"] == 0
    other, _ = d.profile_trace("stempdiag", raw, x[:, :11], dict(temperature=y), y[::-1, :11], cfg)
    assert other["changed_failure_mask"] and other["compact_reread_over"]
