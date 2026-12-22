"""Synthetic checks for B28's paired gradient and finite-response tables."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_runtime_metrics as metrics

PARAMS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
N = metrics.NOBS
SIGMA = np.linspace(0.5, 2.0, N)
C = np.linspace(0.5, 1.5, N) / (N * SIGMA)


def select(rows, **keys):
    found = [row for row in rows if all(row[k] == v for k, v in keys.items())]
    assert len(found) == 1, keys
    return found[0]


def synthetic(base, jac, curvature=None):
    curvature = np.zeros(N) if curvature is None else curvature
    return dict(
        base=base,
        jac=jac,
        sides={
            (axis, step, sign): base + sign * step * jac[:, axis] + step**2 * curvature
            for axis in range(4)
            for step in metrics.STEPS
            for sign in metrics.SIGNS
        },
    )


def test_complete_tables_use_local_and_physical_references_in_the_declared_units():
    base = np.linspace(1.0, 2.0, N)
    jac = np.outer(np.linspace(2.0, 3.0, N), [1.0, -2.0, 0.0, 4.0])
    data = {
        "physics": synthetic(base, jac),
        "joint20-43": synthetic(base + 0.3, 2 * jac),
        "joint20-71": synthetic(base - 0.1, -jac),
    }
    tables = metrics.tables(data, SIGMA, C, PARAMS)
    assert {key: len(rows) for key, rows in tables.items()} == dict(
        comparisons=50, finite_changes=48, stock_changes=192, annual_responses=2304
    )
    for rows in tables.values():
        assert all(row["status"] == "ok" and row["n_paired"] == row["n_expected"] for row in rows)
        assert all(type(v) in (int, float, str, bool, type(None)) for row in rows for v in row.values())
    comparisons = tables["comparisons"]
    local = select(comparisons, kind="local_ad_fd", model="joint20-43", axis=0, step=1e-6)
    assert local["absolute_l2"] < 1e-7
    assert local["model_projection"] == pytest.approx(C @ (2.0 * jac[:, 0]))
    assert local["reference_projection"] == pytest.approx(local["model_projection"])
    cross = select(comparisons, kind="physical_fd", model="joint20-43", axis=1, step=1e-2)
    expected = np.linalg.norm(jac[:, 1] / SIGMA)
    assert cross["reference"] == "physics" and cross["parameter"] == PARAMS[1]
    assert cross["norm_reference"] == pytest.approx(expected)
    assert cross["norm_model"] == pytest.approx(2 * expected)
    assert cross["absolute_l2"] == pytest.approx(expected)
    assert cross["relative_l2"] == pytest.approx(1.0)
    assert cross["cosine"] == pytest.approx(1.0)
    assert cross["projection_error"] == pytest.approx(C @ jac[:, 1])
    anti = select(comparisons, kind="physical_jvp", model="joint20-71", axis=1)
    assert anti["step"] is None and anti["cosine"] == pytest.approx(-1.0)
    assert anti["relative_l2"] == pytest.approx(2.0)
    baseline = select(comparisons, kind="baseline", model="joint20-43")
    assert baseline["axis"] is baseline["parameter"] is baseline["step"] is None
    assert baseline["absolute_l2"] == pytest.approx(np.linalg.norm(0.3 / SIGMA))
    assert baseline["projection_error"] == pytest.approx(0.3 * C.sum())
    zero = select(comparisons, kind="physical_jvp", model="joint20-43", axis=2)
    assert zero["norm_model"] == zero["norm_reference"] == zero["absolute_l2"] == 0.0
    assert zero["relative_l2"] is zero["cosine"] is None


def test_signed_sides_retain_nonlinear_changes_and_correct_calendar_stock_windows():
    yearly = np.zeros((48, 26))
    yearly[:, 0:2] = [2.0, 3.0]
    yearly[:, 12] = 4.0
    yearly[:, 24] = np.arange(48.0)
    yearly[:, 25] = -2.0
    jac = np.zeros((N, 4))
    jac[:, 0] = yearly.ravel()
    curve = np.zeros((48, 26))
    curve[:, 24] = 5.0
    data = {
        "physics": synthetic(np.zeros(N), jac),
        "joint20-43": synthetic(np.ones(N), 2.0 * jac, curve.ravel()),
        "joint20-71": synthetic(np.zeros(N), -jac),
    }
    tables = metrics.tables(data, SIGMA, C, PARAMS)
    key = dict(model="joint20-43", axis=0, step=0.01)
    pos = select(tables["annual_responses"], **key, sign=1, year=2010)
    neg = select(tables["annual_responses"], **key, sign=-1, year=2010)
    assert pos["GPP_physics"] == pytest.approx(0.01 * (2 * 31 + 3 * 28))
    assert pos["Ra_model"] == pytest.approx(0.02 * (4 * 31))
    assert pos["AGB_model"] == pytest.approx(0.02 * 47 + 0.0001 * 5)
    assert neg["AGB_model"] == pytest.approx(-0.02 * 47 + 0.0001 * 5)
    assert pos["BGB_error"] == pytest.approx(-0.02)
    stock = select(tables["stock_changes"], **key, sign=1, stock="AGB", period="1987-2010_mean")
    assert stock["n_expected"] == stock["n_paired"] == 24
    assert stock["physical_change"] == pytest.approx(0.01 * 35.5)
    assert stock["model_change"] == pytest.approx(0.02 * 35.5 + 0.0001 * 5)
    assert stock["signed_error"] == stock["absolute_error"] == pytest.approx(0.01 * 35.5 + 0.0001 * 5)
    assert stock["direction_match"] is True
    assert stock["mean_absolute_error"] == pytest.approx(stock["absolute_error"])
    assert stock["n_direction_defined"] == stock["n_direction_match"] == 24
    bad = select(tables["stock_changes"], **(key | dict(model="joint20-71")), sign=1, stock="AGB", period="2010_end")
    assert bad["n_paired"] == 1 and bad["direction_match"] is False
    assert bad["n_direction_defined"] == 1 and bad["n_direction_match"] == 0
    zeros = select(
        tables["stock_changes"], model="joint20-43", axis=1, step=0.01, sign=1, stock="BGB", period="2010_end"
    )
    assert zeros["model_direction"] == zeros["physical_direction"] == 0
    assert zeros["direction_match"] is None
    side = select(tables["finite_changes"], **key, sign=1)
    actual_delta = 0.02 * jac[:, 0] + 0.0001 * curve.ravel()
    assert side["model_projection"] == pytest.approx(C @ actual_delta)
    assert side["norm_model"] == pytest.approx(np.linalg.norm(actual_delta / SIGMA))


def test_missing_base_does_not_erase_a_valid_central_difference_or_other_rows():
    base = np.zeros(N)
    jac = np.ones((N, 4))
    physics = synthetic(base, jac)
    physics["base"] = None
    hybrid = synthetic(base, jac)
    hybrid["sides"][0, 1e-6, -1] = None
    hybrid["jac"] = None
    result = metrics.tables({"physics": physics, "joint20-43": hybrid}, SIGMA, C, PARAMS)
    rows = result["comparisons"]
    local = select(rows, kind="local_ad_fd", model="physics", axis=0, step=1e-6)
    assert local["status"] == "ok" and local["n_paired"] == N
    assert local["absolute_l2"] == pytest.approx(0.0)
    cross = select(rows, kind="physical_fd", model="joint20-43", axis=0, step=1e-6)
    assert cross["status"] == "missing_model" and cross["n_model"] == cross["n_paired"] == 0
    assert cross["n_reference"] == N and cross["norm_reference"] == pytest.approx(np.linalg.norm(1 / SIGMA))
    assert cross["absolute_l2"] is cross["relative_l2"] is cross["cosine"] is None
    other = select(rows, kind="physical_fd", model="joint20-43", axis=0, step=1e-2)
    assert other["status"] == "ok"
    absent = select(rows, kind="physical_jvp", model="joint20-71", axis=0)
    assert absent["status"] == "missing_model" and absent["n_reference"] == N
    side = select(result["finite_changes"], model="joint20-43", axis=0, step=1e-6, sign=1)
    assert side["status"] == "missing_reference" and side["n_expected"] == side["n_model"] == N
    assert side["base_available"] and side["side_available"] and side["physical_side_available"]
    assert not side["physical_base_available"]
    stock = select(
        result["stock_changes"], model="joint20-43", axis=0, step=1e-6, sign=1, stock="AGB", period="2010_end"
    )
    assert stock["model_change"] == pytest.approx(1e-6) and stock["physical_change"] is None
    assert stock["direction_match"] is stock["signed_error"] is None


def test_small_nonzero_vectors_retain_direction_and_zero_reference_is_undefined():
    base = np.zeros(N)
    jac = np.zeros((N, 4))
    jac[:, 0] = 1e-200
    other = 2 * jac
    other[:, 1] = 1e-200
    result = metrics.tables({"physics": synthetic(base, jac), "joint20-43": synthetic(base, other)}, SIGMA, C, PARAMS)
    tiny = select(result["comparisons"], kind="physical_jvp", model="joint20-43", axis=0)
    assert tiny["norm_model"] > 0 and tiny["norm_reference"] > 0
    assert tiny["relative_l2"] == pytest.approx(1.0) and tiny["cosine"] == pytest.approx(1.0)
    zero = select(result["comparisons"], kind="physical_jvp", model="joint20-43", axis=1)
    assert zero["norm_reference"] == 0.0 and zero["norm_model"] > 0.0
    assert zero["relative_l2"] is zero["cosine"] is None


def test_stock_mean_error_cannot_hide_opposing_annual_errors():
    physical = np.ones((48, 4))
    candidate = physical.copy()
    candidate[24::2, 2] = 0.0
    candidate[25::2, 2] = 2.0
    stock = select(metrics.stock_rows({}, candidate, physical), stock="AGB", period="1987-2010_mean")
    assert stock["absolute_error"] == 0.0
    assert stock["mean_absolute_error"] == 1.0
    assert stock["direction_match"] is True
    assert stock["n_direction_defined"] == 24 and stock["n_direction_match"] == 12


def test_invalid_inputs_are_errors_rather_than_silent_missing_rows():
    with pytest.raises(ValueError, match="sigma"):
        metrics.tables({}, np.zeros(N), C, PARAMS)
    with pytest.raises(ValueError, match="cotangent"):
        metrics.tables({}, SIGMA, np.zeros(N), PARAMS)
    with pytest.raises(ValueError, match="base"):
        metrics.tables({"physics": {"base": np.zeros(N - 1)}}, SIGMA, C, PARAMS)
    with pytest.raises(ValueError, match="JVP"):
        metrics.tables({"physics": {"jac": np.full((N, 4), np.nan)}}, SIGMA, C, PARAMS)
    with pytest.raises(ValueError, match="perturbation"):
        metrics.tables({"physics": {"sides": {(0, 1e-4, 1): np.zeros(N)}}}, SIGMA, C, PARAMS)
