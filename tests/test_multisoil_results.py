import pytest

from research.monthly_coarse_graining import multisoil_dossier as ds
from research.monthly_coarse_graining import multisoil_results as results
from research.monthly_coarse_graining import multisoil_roster as roster


def summaries():
    return [
        dict(
            site=s,
            paired="fail" if i == 0 else "pass",
            daily10="pass",
            states="fail" if i == 0 else "pass",
            d2_values=30372884 if i == 3 else "",
            jvp28="pass",
            jvp364="untested",
            fd367="fail",
        )
        for i, s in enumerate(ds.SITES)
    ]


def test_population_evidence_excludes_every_nonpilot_site_and_preserves_old_results():
    proposal = roster.load_roster()
    table = results.admission(proposal, summaries())
    assert len(table) == 669
    assert sum(r["d5_compact5_50"] == "pass" for r in table) == 6
    assert sum(r["d5_paired_base50"] == "pass" for r in table) == 5
    assert sum(r["d5_daily10_base50"] == "pass" for r in table) == 6
    assert sum(r["d5_state_base50"] == "pass" for r in table) == 5
    assert sum(r["historical_full50"] == "pass" for r in table) == 78
    assert sum(r["historical_base"] == "pass" for r in table) == 84
    for row, old in zip(table, proposal, strict=True):
        assert row["site"] == old["site"] and row["candidate_split"] == old["candidate_split"]
        if old["site"] not in ds.SITES:
            assert all(row["d5_" + k] == "untested" for k in results.CODES)
    with pytest.raises(ValueError):
        results.admission(proposal, summaries()[:-1])
    with pytest.raises(ValueError):
        results.admission(proposal, summaries() + summaries()[:1])
    next(r for r in proposal if r["site"] in ds.SITES)["block_roles"] = "reserved"
    with pytest.raises(ValueError):
        results.admission(proposal, summaries())


def test_configuration_and_cold_origin_are_both_required():
    ds.links({"input_report": "a", "labels": "b"}, {"input": "a", "labels": "b"}, "input_report", "labels")
    with pytest.raises(ValueError):
        ds.links({"inputs": "a", "labels": "c"}, {"input": "a", "labels": "b"}, "inputs", "labels")
    weather = dict(
        initial_clock=0,
        paper={"restart": {"restart": "NONE"}},
        materials={"porosity": 0.43, "mcs_mineral": 0.43},
        years=[dict(year=y, days=365, first=i * 17520 + 1, last=(i + 1) * 17520) for i, y in enumerate(ds.YEARS)],
    )
    ds.clock(weather)
    weather["years"][35]["first"] += 1
    with pytest.raises(ValueError):
        ds.clock(weather)
    weather["years"][35]["first"] -= 1
    weather["paper"]["restart"]["restart"] = "1962.nc"
    with pytest.raises(ValueError):
        ds.clock(weather)


def test_signed_yearly_differences_and_a_failure_without_a_daily_mismatch():
    state = dict(beyond=0, worst="x", max_scaled=0.0, absolute={"x": 0.0}, failed={})
    record = dict(
        pin="test",
        native=[1, 2],
        compact=[1, 1.75],
        biomass_delta=[0, -0.25],
        gpp_npp_native=[100, 98],
        gpp_npp_compact=[120, 108],
        january=state,
        state={**state, "beyond": 1, "max_scaled": 1.01, "absolute": {"x": 1.01e-8}, "failed": {"x": {}}},
        passed=False,
        daily=dict(
            days=365,
            by_field={str(k): 0.0 for k in range(10)},
            passed=True,
            first_failed_day=None,
            over_days=0,
            zero_mismatch=0,
        ),
    )
    row = results.annual_record(ds.SITES[0], 2000, record)
    assert row["delta_BGB"] == -0.25 and row["delta_GPP"] == 20
    assert row["year_gate"] == "fail" and row["first_daily_miss"] is None
    assert row["dec31_missed_fields"] == "x" and row["dec31_worst_abs"] == 1.01e-8
    assert row["jan1_missed_fields"] == ""
    record["passed"] = True
    with pytest.raises(ValueError):
        results.annual_record(ds.SITES[0], 2000, record)


def test_incomplete_trajectory_never_qualifies():
    with pytest.raises(ValueError):
        results.compare_years(ds.SITES[0], {"full": False}, {}, {})
    with pytest.raises(ValueError):
        results.compare_years(
            ds.SITES[0], {"full": True, "through": 2010, "annual": {}}, {"last_clock": 876000, "years": {}}, {}
        )


def test_only_compact_perturbations_have_an_observed_effect_in_this_pilot():
    base = [[1, 2]] * 50
    changed = [[10, 10]] * 35 + [[2, 1]] * 15
    record = dict(arms={"base": dict(endpoint=base), "arm": dict(endpoint=changed)})
    annual = [dict(delta_AGB=-2, delta_BGB=0.125)] * 50
    rows = [dict(arm="base"), dict(arm="arm")]
    results.effect_sizes(rows, record, annual)
    assert rows[0]["AGB_compact_shift_2010"] == 0
    assert rows[1]["BGB_compact_shift_2010"] == -1
    assert rows[1]["AGB_compact_shift_ma_1996_2010"] == 1
    assert rows[1]["AGB_base_gap_ma_1996_2010"] == 2
    assert rows[1]["AGB_base_gap_2010"] == -2


def test_all_fifty_annual_response_rows_use_the_compact_reference_only():
    def arm(stock, slope):
        return {"endpoint": [[stock, j] for j in range(50)], "annual_carbon": [[2, 3, 4, j * slope] for j in range(50)]}

    data = dict(arms={"base": arm(2, 1), "other": arm(1, 2)})
    rows = results.response_rows(ds.SITES[0], data)
    assert len(rows) == 100 and rows[0]["year"] == 1961 and rows[-1]["year"] == 2010
    assert rows[49]["AGB_vs_compact_base"] == 0 and rows[-1]["AGB_vs_compact_base"] == -1
    assert rows[-1]["resp_growth_vs_compact_base"] == 49
    assert not any("native" in k for k in rows[-1])
    data["arms"]["other"]["endpoint"][0][0] = float("nan")
    with pytest.raises(ValueError, match="response arm"):
        results.response_rows(ds.SITES[0], data)
