from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_soil_archive as archive


def test_sitewise_read_only_files_and_tamper(monkeypatch, tmp_path):
    monkeypatch.setattr(archive, "SCHEMA", {"weather": (2, 3, 48, 13), "initial_mc": (2, 11)})
    archive.initialize_files(tmp_path)
    for s in range(2):
        archive.store(
            tmp_path,
            s,
            dict(weather=np.full((3, 48, 13), float(s)), initial_mc=np.full(11, 0.1 + s)),
        )
    r = dict(files=archive.fingerprint(tmp_path))
    values = archive.arrays(tmp_path, r)
    for s in range(2):
        np.testing.assert_array_equal(values["weather"][s], s)
        np.testing.assert_array_equal(values["initial_mc"][s], 0.1 + s)
    for value in values.values():
        assert isinstance(value, np.memmap) and not value.flags.writeable
        with pytest.raises(ValueError):
            value[0] = 0
        archive.close_mapping(value)
    archive.store(tmp_path, 0, {"initial_mc": np.zeros(11)})
    with pytest.raises(ValueError, match="archive changed"):
        archive.arrays(tmp_path, r)


def test_independent_weather_scale_excludes_future(monkeypatch, tmp_path):
    monkeypatch.setattr(archive, "SCHEMA", {"weather": (2, 3, 48, 13)})
    monkeypatch.setattr(archive, "TRAIN_DAYS", 2)
    archive.initialize_files(tmp_path)
    rng = np.random.default_rng(19)
    x = rng.normal(size=(2, 3, 48, 13))
    x[:, 2] = 1e6
    for s in range(2):
        archive.store(tmp_path, s, {"weather": x[s]})
    center, divisor = archive.archive_moments(tmp_path)
    np.testing.assert_allclose(center, x[:, :2].mean(axis=(0, 1, 2)), atol=1e-12, rtol=0)
    np.testing.assert_allclose(divisor, np.maximum(archive.FLOOR, x[:, :2].std(axis=(0, 1, 2))), atol=1e-12, rtol=0)


def test_water_bounds_and_root_mass():
    archive.bounded("mc", np.array([0, 0.001, 0.41]), 0.41)
    with pytest.raises(ValueError):
        archive.bounded("mc", np.array([0.5]), 0.41)
    valid = np.array([[0.0, 1.0], [0.0, 1.0]])
    archive.root_check("roots", valid)
    with pytest.raises(AssertionError):
        archive.root_check("roots", np.array([[0.0, 0.5]]))


def test_static_texture_one_element_array(monkeypatch):
    monkeypatch.setattr(archive, "DAYS", 2)
    monkeypatch.setattr(archive.daily_boundary, "atmosphere", lambda days: np.zeros((2, 48, 13)))
    roots = np.array([0.0, 1.0] + [0.0] * 9)
    state = SimpleNamespace(
        clock=archive.CLOCK,
        fast=SimpleNamespace(soil=SimpleNamespace(soil=SimpleNamespace(mc=np.full(11, 0.1))), humrel=np.float64(0.2)),
    )
    site = SimpleNamespace(heat=SimpleNamespace(njsc=np.array([2])), initial_roots=roots)
    days = SimpleNamespace(
        end_clock=archive.CLOCK + 48 * np.arange(1, 3),
        new_year=np.array([True, False]),
        air=SimpleNamespace(swdown=np.zeros((2, 48))),
    )
    payload = archive.site_fields(SimpleNamespace(state=state, site=site, days=days))
    np.testing.assert_array_equal(payload["reset"], roots)


def test_arm_step_end_and_annual_root_support(monkeypatch):
    n = 4
    monkeypatch.setattr(archive, "DAYS", n)
    start_roots = np.array([0.0, 0.5, 0.5] + [0.0] * 8)
    only_one = np.array([0.0, 1.0] + [0.0] * 9)
    day = np.array([True, False, True, False])
    clock = archive.CLOCK + np.arange(1, n + 1) * 48
    weather = np.zeros((n, 48, 13))
    days = SimpleNamespace(new_year=day, end_clock=clock, air=SimpleNamespace(qair=np.zeros((n, 48))))
    plant = SimpleNamespace(lai=1.0, veget=1.0, vcmax=60.0, temp_growth=25.0)
    state = SimpleNamespace(
        plant=plant,
        fast=SimpleNamespace(
            humrel=np.float64(0.25),
            qsurf=np.float64(0.0),
            soil=SimpleNamespace(soil=SimpleNamespace(roots=start_roots)),
        ),
    )
    case = SimpleNamespace(days=days, state=state)
    h = np.arange(n * 48, dtype=np.float64).reshape(n, 48) / (n * 48)
    previous = np.r_[0.25, h.ravel()[:-1]].reshape(n, 48)
    z = dict(
        clock=clock,
        humrel=previous,
        next_humrel=h[:, -1],
        qsurf=np.zeros((n, 48)),
        next_qsurf=np.zeros(n),
        growth=np.zeros((n, 48)),
        shumdiag=np.zeros((n, 48, 11)),
        stempdiag=np.full((n, 48, 11), 295.0),
        obs=np.zeros((n, 6)),
        carbon=np.zeros((n, 21)),
        gpp=np.zeros((n, 48)),
        active=np.zeros((n, 48), dtype=bool),
        gsmean=np.zeros((n, 48)),
        temp_sol=np.full((n, 48), 295.0),
        moisture=np.full((n, 11), 0.07),
        roots=np.stack([only_one, only_one, start_roots, only_one]),
        **{name: np.full(n, value) for name, value in vars(plant).items()},
        **{
            "carbon.valid": np.ones(n, dtype=bool),
            "carbon.balance": np.zeros(n),
            "carbon.live_carbon": np.zeros(n),
            **{"ledger." + name: np.zeros(n) for name in ("soil", "canopy", "evaporation", "energy")},
        },
    )
    sample = SimpleNamespace(
        plant=np.column_stack((np.zeros((n, 7)), day.astype(np.float64))),
        weather=weather,
        qair=days.air.qair,
        target=SimpleNamespace(humrel=h, growth=z["growth"], shumdiag=z["shumdiag"]),
        moisture=z["moisture"],
        roots=z["roots"],
    )
    common = dict(weather=weather, initial_h=np.float64(0.25), reset=start_roots)
    payload, _ = archive.arm_fields(case, z, sample, common)
    np.testing.assert_array_equal(payload["h"], h)
    sample.target.humrel = previous
    with pytest.raises(AssertionError):
        archive.arm_fields(case, z, sample, common)
    sample.target.humrel = h
    z["roots"][1] = start_roots
    with pytest.raises(ValueError, match="root support"):
        archive.arm_fields(case, z, sample, common)
