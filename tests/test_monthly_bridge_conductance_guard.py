import pytest

from research.monthly_coarse_graining import bridge_conductance_guard as g


def fixture():
    sites = list(map(str, range(58)))
    rows = []
    for variable in ("h", "dq"):
        for seed in (43, 71):
            for site in sites:
                for mode in ("joint", "old"):
                    value = 0.5 if mode == "joint" and int(site) < 30 else 1.0
                    rows.append(
                        dict(
                            variable=variable,
                            seed=seed,
                            mode=mode,
                            window="late",
                            condition="free",
                            site=site,
                            level=value,
                            response=value,
                        )
                    )
    return rows, sites


def test_recompute_requires_both_seeds_both_metrics_and_majority():
    rows, sites = fixture()
    assert g.eligible(rows, sites) == ["h", "dq"]
    rows[0]["response"] = 1.0
    assert g.eligible(rows, sites) == ["dq"]
    rows[-2]["level"] = 20.0
    assert g.eligible(rows, sites) == []


def test_missing_denominator_and_duplicate():
    rows, sites = fixture()
    assert g.eligible(rows[:-1], sites) == ["h"]
    with pytest.raises(ValueError, match="station"):
        g.eligible(rows + [rows[0]], sites)
    rows[-1]["response"] = "nan"
    with pytest.raises(ValueError, match="station"):
        g.eligible(rows, sites)
