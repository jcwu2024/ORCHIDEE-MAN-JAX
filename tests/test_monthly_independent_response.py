import numpy as np

from research.monthly_coarse_graining.independent_response import PAIRS, analyze, compare, secants


def test_finite_one_sided_slopes_use_parameter_width_and_common_sigma():
    base = np.array([10.0, 20.0])
    sigma = np.array([2.0, 5.0])
    h = 0.15
    minus = base - h * np.array([2.0, 5.0])
    plus = base + h * np.array([4.0, -5.0])
    result, stats = secants(base, minus, plus, sigma, h)
    np.testing.assert_allclose(result[:, 0], [1.0, 1.0])
    np.testing.assert_allclose(result[:, 1], [2.0, -1.0])
    np.testing.assert_allclose(result[:, 2], [1.5, 0.0], atol=1e-15)
    np.testing.assert_allclose(stats["asymmetry"], np.sqrt(5) / (np.sqrt(2) + np.sqrt(5)))


def synthetic():
    columns = np.eye(78)[:, :4] * np.array([3.0, 2.0, 1.0, 0.1])
    base = np.full(78, 10.0)
    joint = columns[:, 1:] @ (np.array([0.15, 0.10, 0.10]) / PAIRS["slow_joint"][2])
    pairs = dict(zip(PAIRS, (*columns.T, -2.0 * columns[:, 0], joint), strict=True))
    values = dict(base=base)
    for key, v in pairs.items():
        minus, plus, width = PAIRS[key]
        values[minus] = base - width * v
        values[plus] = base + width * v
    return values, columns


def test_four_separate_directions_recover_full_geometry_and_linked_change():
    obs, expected = synthetic()
    report, cols, matrices = analyze(obs, np.ones(78))
    np.testing.assert_allclose(matrices["fixed"], expected, atol=1e-13)
    np.testing.assert_allclose(report["geometry"]["fixed"]["singular"], [3, 2, 1, 0.1])
    np.testing.assert_allclose(report["geometry"]["fixed"]["condition"], 30)
    assert report["geometry"]["fixed"]["rank"] == 4
    assert report["geometry"]["two"]["rank"] == 2
    np.testing.assert_allclose(report["linked_change"]["cosine"], -1)
    np.testing.assert_allclose(report["linked_change"]["norm_ratio"], 2)
    assert report["joint_reconstruction"]["relative_l2"] < 1e-13
    assert all(p["asymmetry"] < 1e-13 for p in report["pairs"].values())


def test_model_bias_cancels_only_in_matched_responses_and_partial_arms_are_retained():
    obs, _ = synthetic()
    partial = {key: obs[key] + 3 for key in ("base", "vc90", "vc110")}
    _, cols, _ = analyze(obs, np.ones(78))
    report, pred_cols, matrices = analyze(partial, np.ones(78))
    assert set(report["pairs"]) == {"vc_fixed"}
    assert matrices == {}
    result = compare(obs, partial, np.ones(78), cols, pred_cols)
    assert result["arms"]["vc90"]["rms_in_sigma"] == 3
    assert result["arms"]["vc90"]["response_rms_in_sigma"] < 1e-14
    np.testing.assert_allclose(result["directions"]["vc_fixed"]["center"]["cosine"], 1)
