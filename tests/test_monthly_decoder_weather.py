import numpy as np
import pytest

from research.monthly_coarse_graining.decoder_weather import COLUMNS, weather


def _frames(start=1, days=2):
    step = np.arange(days * 48).reshape(days, 48)
    return dict(
        istp=start + step,
        t2m=280.0 + step,
        pb=1000.0 - step,
        qair=0.01 + step / 10000,
        v=1.0 + step,
        u=-3.0 - step,
        swdown=10.0 * step,
        lwdown=300.0 + step,
        rain=0.02 * step,
        precip_snow=0.03 * step,
    )


def test_weather_column_order_and_units():
    f = _frames()
    result = weather(f)
    assert result.shape == (2, 48, 13)
    assert result.dtype == np.float64
    assert COLUMNS[:9] == ("Tair", "PSurf", "Qair", "Wind_E", "Wind_N", "SWdown", "LWdown", "Rainf", "Snowf")
    expected = [
        f["t2m"],
        f["pb"] * 100,
        f["qair"],
        f["v"],
        f["u"],
        f["swdown"],
        f["lwdown"],
        f["rain"] / 1800,
        f["precip_snow"] / 1800,
    ]
    np.testing.assert_array_equal(result[..., :9], np.stack(expected, axis=-1))


def test_weather_source_clock_phase_and_year_wrap():
    # The last day of a noleap year followed by January 1.
    f = _frames(start=364 * 48 + 1)
    result = weather(f)
    np.testing.assert_array_equal(result[0, :, 9:11], result[1, :, 9:11])
    hour_angle = np.pi / 48  # UTC 00:15 midpoint of first interval
    np.testing.assert_allclose(result[0, 0, 9:11], [np.sin(hour_angle), np.cos(hour_angle)])
    np.testing.assert_allclose(result[0, -1, 9:11], [-np.sin(hour_angle), np.cos(hour_angle)])
    angle = -2 * np.pi / 365
    np.testing.assert_allclose(result[0, :, 11:13], np.tile([np.sin(angle), np.cos(angle)], (48, 1)))
    np.testing.assert_array_equal(result[1, :, 11:13], np.tile([0.0, 1.0], (48, 1)))
    after = weather(_frames(start=90 * 48 + 1, days=1))
    expected = 2 * np.pi * 90 / 365
    np.testing.assert_allclose(after[0, 0, 11:], [np.sin(expected), np.cos(expected)])


def test_weather_prefix_independence():
    f = _frames()
    original = weather(f)
    for key in f:
        if key != "istp":
            f[key][0, 13:] += 27.0
            f[key][1] += 100.0
    f["transpir"] = np.full((2, 48), np.nan)
    f["wspeed"] = np.full((2, 48), np.nan)
    f["liquid"] = np.full((2, 48, 11), np.nan)
    np.testing.assert_array_equal(weather(f)[0, :13], original[0, :13])
    np.testing.assert_array_equal(weather({k: v[:1] for k, v in f.items()}), weather(f)[:1])


@pytest.mark.parametrize("bad_clock", ["missing", "duplicate", "misaligned", "fractional", "empty", "one_dimensional"])
def test_weather_rejects_invalid_clock(bad_clock):
    f = _frames()
    if bad_clock == "missing":
        f["istp"][1] += 1
    elif bad_clock == "duplicate":
        f["istp"][1, 0] = f["istp"][0, -1]
    elif bad_clock == "misaligned":
        f["istp"] += 1
    elif bad_clock == "fractional":
        f["istp"] = f["istp"] + 0.1
    elif bad_clock == "empty":
        f["istp"] = f["istp"][:0]
    else:
        f["istp"] = f["istp"].ravel()
    with pytest.raises(ValueError, match="istp"):
        weather(f)


def test_weather_rejects_invalid_field():
    f = _frames()
    f["v"] = f["v"][:, :, None]
    with pytest.raises(ValueError, match="v must be finite with shape"):
        weather(f)
    f = _frames()
    f["qair"][0, 0] = np.nan
    with pytest.raises(ValueError, match="qair must be finite with shape"):
        weather(f)


@pytest.mark.parametrize(
    "site,year,n_days",
    [("109.0-103.0", 2002, 101), ("359.0-071.0", 1963, 7)],
)
def test_weather_original_forcing(site, year, n_days):
    """Compare all archived effective atmospheric fields to the native driver.

    Enable with ORCHIDEE_DECODER_WEATHER_DATA_ROOT pointing at the physical
    project root containing data/forcing, reference/OUT and outputs/research.
    """
    import os
    from pathlib import Path

    root = os.environ.get("ORCHIDEE_DECODER_WEATHER_DATA_ROOT")
    if root is None:
        pytest.skip("Set ORCHIDEE_DECODER_WEATHER_DATA_ROOT to verify the external forcing and Teacher records")
    root = Path(root)

    from netCDF4 import Dataset

    from jax_orchidee.driver.domain import PaperPointForcingCache, _forcing_model_step_from_cached_point
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    reference = resolve_paper_landpoint_reference(root, site)
    with Dataset(reference.driver_start) as ds:
        lon = float(ds["nav_lon"][0, 0])
        lat = float(ds["nav_lat"][0, 0])
    with Dataset(root / "data/forcing" / f"cruncep_twodeg_{year}.nc") as ds:
        locations = np.argwhere((ds["nav_lon"][:] == lon) & (ds["nav_lat"][:] == lat))
        assert locations.shape == (1, 2)
        j, i = locations[0]
        fields = {key: np.asarray(ds[key][:, j, i], dtype=np.float64).reshape(-1, 1, 1) for key in COLUMNS[:9]}
        cache = PaperPointForcingCache(
            **fields,
            Areas=np.asarray(ds["Areas"][j, i]).reshape(1, 1),
            contfrac=np.asarray(ds["contfrac"][j, i]).reshape(1, 1),
            Height_Lev1=float(ds["Height_Lev1"][:]),
            Height_Levuv=float(ds["Height_Levuv"][:]),
        )

    path = root / "outputs/research/monthly_coarse_graining/stages_20261218" / f"{site[:3]}-boundary" / "stages.npz"
    with np.load(path, allow_pickle=False) as f:
        observed = weather(f)
    assert observed.shape == (n_days, 48, 13)

    def step(t):
        forcing = _forcing_model_step_from_cached_point(
            cache,
            model_tstep=t,
            split=12,
            nb_spread=6,
            lon=np.array([[lon]]),
            lat=np.array([[lat]]),
            netrad_cons=False,
        )
        return [getattr(forcing, key).item() for key in COLUMNS[:9]]

    expected = np.array([step(t) for t in range(n_days * 48)]).reshape(n_days, 48, 9)
    np.testing.assert_array_equal(observed[..., :9], expected)
