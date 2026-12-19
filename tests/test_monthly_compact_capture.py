import numpy as np
import pytest

from research.monthly_coarse_graining.compact_capture import check_previous, wind


def test_observer_tolerance_rejects_zero_and_structural_changes():
    old = {str(i): np.ones((2, 48), dtype=float) for i in range(116)}
    old["1"][1, 0] = 0.0
    old["2"] = old["2"].astype(int)
    frame = {k: v[1].copy() for k, v in old.items()}
    assert check_previous(frame, old, 1) == {}
    frame["1"][1] = np.nextafter(1.0, 2.0)
    assert check_previous(frame, old, 1)["1"]["passed"]
    frame["1"][0] = 1.0e-25
    assert not check_previous(frame, old, 1)["1"]["passed"]
    frame["2"][0] += 1
    with pytest.raises(ValueError):
        check_previous(frame, old, 1)
    del old["2"]
    with pytest.raises(ValueError):
        check_previous(frame, old, 1)


def test_host_wind_uses_previous_driver_roughness():
    raw = dict(
        forcing__u=np.array([1.0, -2.0]),
        forcing__v=np.array([3.0, -0.5]),
        forcing__zlev=np.array([2.0, 2.0]),
        forcing__zlevuv=np.array([10.0, 10.0]),
        exchange__wind_z0=np.array([0.1, 2.6]),
    )
    wind(raw)
    for name in ("u", "v"):
        z = raw["exchange__wind_z0"]
        expected = raw["forcing__" + name] * np.log(2 / z) / np.log(10 / z)
        np.testing.assert_allclose(raw["exchange__" + name], expected, atol=0.0, rtol=2.0e-15)
        np.testing.assert_array_equal(raw["energy__" + name], raw["exchange__" + name][:, None])
