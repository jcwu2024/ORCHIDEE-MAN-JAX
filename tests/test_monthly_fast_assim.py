"""Observation operators, constrained recovery and age grouping without archived inputs."""

import numpy as np
import pytest

from research.monthly_coarse_graining.fast_assim import DAYS, FIELDS, PARAMS, check, kernels, observations, solve
from research.monthly_coarse_graining.fast_deck import patch_deck
from research.monthly_coarse_graining.fast_paper import pooled, records

META = dict(site="A", start=1962, end=1966)


def test_year_boundary_propagates_stock_sensitivity_and_carbon_balance():
    import jax

    state = np.array(
        [
            180,
            200,
            340,
            380,
            720,
            100,
            3,
            0,
            72,
            14,
            105,
            21,
            2.9,
            160,
            330,
            490,
            835,
            0.24,
            0.22,
            0.19,
            0.35,
        ]
    )
    base = np.array([0.24, 15, 0.03, 60])
    drivers = np.tile([4, 22, 24, 0.85, 2.75, 0.75], (730, 1))
    scale = np.array([1.03, 0.96, 1.02, 1.04])
    with jax.enable_x64():
        forward, diff = kernels()

        def predict(q):
            return check(tuple(map(np.asarray, forward(state, base, drivers, q))))

        jac, aux = diff(state, base, drivers, scale)
        y = check(aux)
        np.testing.assert_allclose(y, predict(scale), atol=1e-9, rtol=0)
        step = np.array([0.0, 1e-6, 0.0, 0.0])
        fd = (predict(scale + step) - predict(scale - step)) / 2e-6
        np.testing.assert_allclose(jac[12:, :2, 1], fd[12:, :2], atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(y[:, 2] - y[:, 4] - y[:, 5], y[:, 3], atol=1e-9)


def test_calendar_and_tangent_weights(tmp_path):
    path = tmp_path / "obs.csv"
    path.write_text(
        "year,month,variable,value,sigma\n1962,0,AGB,1,1\n1962,0,BGB_END,2,1\n1963,0,NPP,3,1\n1963,2,GPP,4,2\n",
        encoding="utf8",
    )
    select, target, sigma = observations(path, META)
    y = np.zeros((24, len(FIELDS)))
    y[:12, FIELDS.index("AGB")] = np.arange(12)
    y[:12, FIELDS.index("BGB_END")] = np.arange(12)
    y[12:, FIELDS.index("NPP")] = 5
    y[13, FIELDS.index("GPP")] = 7
    expected = np.array([np.average(np.arange(12), weights=DAYS), 11, 60, 7])
    np.testing.assert_allclose(select(y), expected)
    np.testing.assert_allclose(select(np.stack([y, -y], axis=-1)), np.column_stack([expected, -expected]))
    np.testing.assert_array_equal(target, [1, 2, 3, 4])
    np.testing.assert_array_equal(sigma, [1, 1, 1, 2])


@pytest.mark.parametrize("row", ["B,1962,1,AGB,5,1", "A,1962,1,AGB,5,0", "A,1962,13,AGB,5,1", "A,1962,1,X,5,1"])
def test_invalid_observations(tmp_path, row):
    path = tmp_path / "obs.csv"
    path.write_text("site,year,month,variable,value,sigma\n" + row, encoding="utf8")
    with pytest.raises(ValueError):
        observations(path, META)


def test_solve_one_relative_parameter_with_outlier():
    def response(state, base, inputs, scale):
        j = np.zeros((4, 1, 4))
        j[:, 0, 3] = 1
        return j, (j @ scale, np.zeros(1), np.ones((1, 21)))

    def estimate(last, **kwargs):
        obs = (lambda a: a[:, 0], np.array([1.04, 1.04, 1.04, last]), np.full(4, 0.01))
        return solve(response, (None, np.ones(4), None), obs, [PARAMS[3]], **kwargs)

    theta, info = estimate(1.04)
    assert info["success"] and info["rank"] == 1
    np.testing.assert_allclose(theta, [1, 1, 1, 1.04])
    linear, _ = estimate(0.64)
    robust, _ = estimate(0.64, loss="cauchy", prior=0.1)
    assert linear[3] < 1
    assert robust[3] == pytest.approx(1.04, abs=0.001)
    limited, info = estimate(1.6)
    assert limited[3] == pytest.approx(1.1)
    assert info["boundary"] == [1]


def test_age_bins_keep_both_stocks_in_same_split():
    def row(age, agb, bgb="", site="A"):
        return dict(Igrid=site, age=str(age), AGB=str(agb), BGB=str(bgb))

    data = [row(1, 99), row(2, 20), row(2, 40, 10), row(2.5, 99), row(3, 10), row(4, 90, 5), row(5, 88, site="B")]
    bins = list(records(data, META))
    assert [(r["year"], r["variable"], r["split"]) for r in bins] == [
        (1962, "AGB", "fit"),
        (1962, "BGB", "fit"),
        (1963, "AGB", "fit"),
        (1964, "AGB", "older"),
        (1964, "BGB", "older"),
    ]
    assert (bins[0]["count"], bins[0]["value"], bins[0]["sigma"]) == (2, 30, 6)
    assert bins[1]["sigma"] == 5


def test_deck_preserves_other_pfts_and_rejects_duplicate_keys():
    header = b" ALLOC_MIN__00013 = 0.4\r\n# RESIDENCE_TIME__00014 = 2\r\n"
    body = "".join(f" {name}__00014 = 1.0E-3  \r\n" for name in PARAMS).encode()
    values = dict.fromkeys(PARAMS, 0.25)
    assert patch_deck(header + body, values) == header + body.replace(b"1.0E-3", b"0.25")
    with pytest.raises(ValueError, match="ALLOC_MIN"):
        patch_deck(body + body, values)
    with pytest.raises(ValueError, match="ALLOC_MIN"):
        patch_deck(header, values)


def test_pool_age_bins_before_taking_square_root():
    scores = [dict(split="older", rmse0=2, rmse1=1, chi0=1, chi1=2)]
    ages = [
        dict(site="A", split="older", variable="AGB", baseline=13, posterior=10, value=10, sigma=3),
        dict(site="A", split="older", variable="BGB", baseline=10, posterior=12, value=10, sigma=1),
    ]
    both, agb, bgb = pooled(scores, ages)
    assert both["rmse0"] == pytest.approx(np.sqrt(4.5))
    assert both["sites_lower_rmse"] == 1 and both["sites_lower_chi"] == 0
    assert agb["chi0"] == 1 and bgb["chi1"] == 4
