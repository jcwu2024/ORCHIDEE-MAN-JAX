"""B15 original-scope bias and separated development/long8 gates."""

import pytest

from research.monthly_coarse_graining import bridge_expand_summary as summary


def stock_model(agb, bgb, failure=None):
    rows = []
    for backend in summary.BACKENDS:
        for site in summary.assess.long.MAIN:
            ok = (backend, site) != failure
            rows.append(
                dict(
                    site=site,
                    backend=backend,
                    status="ok" if ok else "failed",
                    AGB_error=agb if ok else None,
                    BGB_error=bgb if ok else None,
                )
            )
    return dict(endpoints=rows)


def test_signed_bias_retains_sign_and_uses_matching_two_seed_support():
    tables = {}
    site = summary.assess.long.MAIN[0]
    for seed in summary.SEEDS:
        tables["historical", seed] = stock_model(-2.0, 3.0)
        tables["expand", seed] = stock_model(1.0, 1.0, ("strict", site) if seed == 71 else None)
    rows, stations = summary.signed_bias(tables)
    assert len(rows) == 12 and len(stations) == 96
    row = next(
        r for r in rows if (r["backend"], r["channel"], r["aggregation"]) == ("strict", "AGB", "two_seed_site_mean")
    )
    assert row["expected"] == 8 and row["n"] == 7
    assert row["before_bias"] == -2.0 and row["after_bias"] == 1.0 and row["bias_change"] == 3.0
    example = next(
        r
        for r in stations
        if (r["backend"], r["channel"], r["aggregation"], r["site"]) == ("strict", "AGB", "two_seed_site_mean", site)
    )
    assert (
        example["status"] == "reference_only" and example["before_seed_count"] == 2 and example["after_seed_count"] == 1
    )
    assert example["before"] == -2.0 and example["after"] is None
    row = next(
        r for r in rows if (r["backend"], r["channel"], r["aggregation"]) == ("signed", "BGB", "two_seed_site_mean")
    )
    assert row["n"] == 8 and row["bias_change"] == -2.0


def test_empty_common_stock_bias_is_not_imputed():
    header = dict(
        objective="expand",
        reference="historical",
        backend="strict",
        channel="AGB",
        unit="Mg dry matter ha-1",
        aggregation="seed",
        seed=43,
    )
    row, sites = summary.signed_pair(header, {}, {}, ({}, {}))
    assert row["n"] == 0 and row["before_bias"] is None and row["after_bias"] is None
    assert len(sites) == 8 and all(r["status"] == "missing_both" for r in sites)


def gate(seed, backend, development=True, base=True, time=True, endpoints=True):
    return dict(
        objective="expand",
        reference="historical",
        seed=seed,
        backend=backend,
        dev_eligible=development,
        base_move_eligible=base,
        time_eligible=time,
        endpoints_eligible=endpoints,
        full_eligible=development and base and time and endpoints,
    )


def test_development_and_original8_gates_remain_separate():
    gates = [
        gate(43, "strict", base=False),
        gate(43, "signed"),
        gate(71, "strict"),
        gate(71, "signed", endpoints=False),
    ]
    rows, decision = summary.scoped_gates(gates)
    assert decision["scope"] == summary.SCOPE
    assert not decision["development_strict_both_seeds"] and decision["development_signed_both_seeds"]
    assert decision["original8_strict_both_seeds"] and not decision["original8_signed_both_seeds"]
    assert (
        not decision["development_supported"]
        and not decision["original8_supported"]
        and not decision["scope_supported"]
    )
    assert rows[0]["original8_eligible"] and not rows[0]["development_eligible"]
    assert rows[-1]["development_eligible"] and not rows[-1]["original8_eligible"]
    gates[-1]["full_eligible"] = True
    with pytest.raises(ValueError, match="inconsistent"):
        summary.scoped_gates(gates)


def test_all_four_original_scope_gates_never_substitute_a_seed():
    gates = [gate(s, b) for s in summary.SEEDS for b in summary.BACKENDS]
    _, decision = summary.scoped_gates(gates)
    assert decision["scope_supported"]
    with pytest.raises(ValueError, match="grid"):
        summary.scoped_gates(gates[:-1])
    with pytest.raises(ValueError, match="grid"):
        summary.scoped_gates(gates[:-1] + [gates[0]])
