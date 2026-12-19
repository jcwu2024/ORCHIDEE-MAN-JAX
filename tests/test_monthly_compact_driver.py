import numpy as np
import pytest

from research.monthly_coarse_graining.compact_driver import Atmosphere, validate


def example():
    f = {k: np.full((366, 48), 2.0) for k in Atmosphere._fields}
    f["temp_air"] += 298.0
    f.update(
        istp=np.arange(1, 366 * 48 + 1).reshape(366, 48),
        new_year=np.arange(366) % 365 == 0,
        precip_snow=np.zeros((366, 48)),
        salinity=np.ones(1),
        tide_height=np.zeros((1, 584)),
    )
    return f


def test_atmosphere_day_clock_and_encoder_units():
    f = example()
    f["u"][1, 0] = -1.0
    days = validate(f, [365, 1], 0)
    np.testing.assert_array_equal(days.end_clock, 48 * np.arange(1, 367))
    assert days.met.shape == (366, 48, 13)
    assert days.met[1, 0, 1] == 200.0 and days.met[1, 0, 4] == -1.0
    np.testing.assert_array_equal(days.met[0], days.met[365])


@pytest.mark.parametrize(
    "key,value",
    [
        ("istp", 1),
        ("new_year", False),
        ("precip_snow", 1.0e-12),
        ("temp_air", 273.15),
        ("u", np.nan),
        ("pb", 0.0),
        ("precip_rain", -1.0e-12),
        ("tide_height", np.inf),
    ],
)
def test_forcing_integrity(key, value):
    f = example()
    f[key][-1] = value
    with pytest.raises((ValueError, AssertionError)):
        validate(f, [365, 1], 0)
