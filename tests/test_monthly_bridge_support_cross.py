import jax
import numpy as np

from research.monthly_coarse_graining import bridge_support_cross as c


def test_crosses_entering_support_and_never_carries_crossing():
    reset = np.r_[0.0, 0.5, 0.5, np.zeros(8)]
    t = np.zeros((3, 3, 11))
    n = t.copy()
    t[0, 0, 1] = 0.8
    n[0, 0, 2] = 0.8
    t[0, 1:3, 1:3] = [0.8, 0.4]
    n[0, 1:3, 1:3] = [0.8, 0.4]
    t[1, 1:, 1:3] = [0.8, 0.4]
    n[1, 1:, 1:3] = [0.8, 0.4]
    t[2, :, 1:3] = [0.8, 0.4]
    n[2, :, 1:3] = [0.8, 0.4]
    t_end = np.tile(np.r_[0.0, 1.0, 0.0, np.zeros(8)], (3, 1))
    n_end = np.tile(np.r_[0.0, 0.0, 1.0, np.zeros(8)], (3, 1))
    annual = np.array([True, False, True])
    ends, values = jax.device_get(jax.jit(c.cross)(reset, t_end, n_end, t, n, annual))
    tt, nn, tn, nt, _, _, missing, extra, _ = values
    np.testing.assert_allclose(tt[:2], [[1, 1, 1], [0, 1, 1]], atol=1e-14)
    np.testing.assert_allclose(nn[:2], [[1, 0.5, 0.5], [0, 0.5, 0.5]], atol=1e-14)
    np.testing.assert_allclose(tn, tt, atol=1e-14)
    np.testing.assert_allclose(nt, nn, atol=1e-14)
    assert not missing[0, 0] and missing[0, 1] and extra[0, 1]
    assert missing[1, 0] and extra[1, 0] and not missing[2, 0] and not extra[2, 0]
    np.testing.assert_array_equal(ends[0][:2], t_end[:2])
    np.testing.assert_array_equal(ends[1][:2], n_end[:2])


def test_response_uses_same_cross_arm_base(monkeypatch):
    monkeypatch.setattr(c, "WINDOWS", {"early": slice(0, 1)})
    base = {k: np.array([[v, v]]) for k, v in zip(c.COMBINATIONS, [0.5, 0.1, 0.4, 0.2], strict=True)}
    arm = {k: np.array([[v, v]]) for k, v in zip(c.COMBINATIONS, [0.6, 0.3, 0.5, 0.4], strict=True)}
    light = np.array([[True, False]])
    zeros = np.zeros_like(light)
    rows = c.measures({}, arm, base, light, (zeros, zeros, zeros.astype(float)))
    values = {r["combo"]: r for r in rows if r["metric"] == "response" and r["period"] == "lit"}
    np.testing.assert_allclose([values[k]["mae"] for k in c.COMBINATIONS], [0, 0.1, 0, 0.1], atol=1e-14)
    np.testing.assert_allclose([r["zero_response"] for r in values.values()], 0.1)


def test_support_and_profile_marginals_decompose_station_mae():
    rows = [
        dict(
            mode="old",
            seed=43,
            site="a",
            window="early",
            period="lit",
            metric="response",
            combo=k,
            mae=v,
            zero_response=0.3,
            support_mismatch=0.7,
        )
        for k, v in zip(c.COMBINATIONS, [0, 0.4, 0.1, 0.2], strict=True)
    ]
    result = c.summarize(rows)[0]
    assert result["TN_lower"] == result["NT_lower"] == 1
    assert result["NN_below_zero"] == 0 and result["TN_below_zero"] == 1
    np.testing.assert_allclose(result["root_shapley"] + result["profile_shapley"], 0.4)
    np.testing.assert_allclose(result["interaction"], 0.1)
