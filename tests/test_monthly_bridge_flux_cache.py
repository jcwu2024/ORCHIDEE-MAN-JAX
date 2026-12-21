import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_flux_archive as parent
from research.monthly_coarse_graining import bridge_flux_cache as cache


def synthetic_arm():
    roots = np.array([0.0, 1.0] + [0.0] * 9)
    reset = np.array([0.0, 0.5, 0.5] + [0.0] * 8)
    initial_us = roots * 0.5
    annual = np.array([True, False, True])
    profile = np.full((3, 48, 11), 0.4)
    profile[0, :, 1] = 0.0  # First year selects only the deeper layer.
    profile[1, -1] = 0.0  # No uptake at the beginning of the second year.
    mc = np.full_like(profile, 0.2)
    day_roots = np.array([reset, reset, reset])
    day_roots[:2, 1:3] = [0.0, 1.0]
    t = np.zeros((3, 48))
    t[0, 0] = -0.25
    t[1, 0] = 0.4
    t[2, 0] = 0.5
    t[2, 1] = -0.125
    flux = parent.reconstruct(np.ones(11), mc[0, 0], initial_us, roots, reset, mc, profile, day_roots, annual, t)
    # The expected day-end us and step-entry h are known analytically.
    us = np.zeros((3, 11))
    us[0, 2] = 0.5
    us[2, 1:3] = 0.25
    h = np.full_like(t, 0.5)
    h[2, 0] = 0.0
    source = dict(us=us, humrel=h, transpir=t)
    return flux, initial_us, source, annual


def test_daily_entering_us_preserves_restart_and_previous_step_at_new_year():
    flux, initial, source, annual = synthetic_arm()
    result, checks = cache.labels(flux, initial, source, annual)
    assert checks["passed"]
    np.testing.assert_array_equal(result["us"][0], initial)
    np.testing.assert_array_equal(result["us"][1:], source["us"][:-1])
    np.testing.assert_array_equal(result["us"][2], 0.0)
    np.testing.assert_array_equal(result["u"][2, 0], 0.0)
    assert result["u"][0, 0, 1] == -0.25
    assert result["u"][1, 0, 2] == 0.4
    assert result["u"][2, 1, 1] == result["u"][2, 1, 2] == -0.0625
    np.testing.assert_array_equal(flux.us[2, 0, 1:3], [0.25, 0.25])


def test_signed_transpir_gate_and_daily_us_fail_if_source_changes():
    flux, initial, source, annual = synthetic_arm()
    target = dict(**source)
    target["transpir"] = source["transpir"].copy()
    target["transpir"][0, 0] = 0.25
    _, checks = cache.labels(flux, initial, target, annual)
    assert not checks["passed"] and checks["u_total"] == 0.5 and checks["u_layer"] == 0.5
    target = dict(**source)
    target["humrel"] = source["humrel"].copy()
    target["humrel"][2, 0] = np.nextafter(cache.GATE, np.inf)
    _, checks = cache.labels(flux, initial, target, annual)
    assert not checks["passed"] and checks["gate"] == 1 and checks["day_gate"] == 1
    target = dict(**source)
    target["us"] = source["us"].copy()
    target["us"][0, 1:3] = [0.5, 0.0]
    _, checks = cache.labels(flux, initial, target, annual)
    assert not checks["passed"] and checks["us_enter_support"] == 2 and checks["u_day"] == 0.4


def test_cache_shape_readback_and_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "BASE", parent.BASE)
    monkeypatch.setattr(cache, "SCHEMA", dict(u=(1, 2, 3, 48, 11), us=(1, 2, 3, 11)))
    folder = tmp_path / cache.BASE / "labels"
    folder.mkdir(parents=True)
    cache.initialize_files(folder)
    flux, initial, z, annual = synthetic_arm()
    values, _ = cache.labels(flux, initial, z, annual)
    cache.store(folder, (0, 1), values)
    alternate = {"u": values["u"] * 0.5, "us": values["us"] * 0.5}
    cache.store(folder, (0, 0), alternate)
    record = dict(files=cache.fingerprint(folder))
    opened = cache.arrays(tmp_path, record)
    try:
        for key, value in opened.items():
            assert isinstance(value, np.memmap) and not value.flags.writeable and value.dtype == np.float64
            np.testing.assert_array_equal(value[0, 0], alternate[key])
            np.testing.assert_array_equal(value[0, 1], values[key])
    finally:
        for a in opened.values():
            cache.soil.close_mapping(a)
    broken = dict(**values)
    broken["us"] = values["us"].astype(np.float32)
    with pytest.raises(ValueError, match="precision"):
        cache.store(folder, (0, 0), broken)
    # The second array still has identical name, shape, dtype and size after tampering.
    data = np.load(folder / "us.npy", mmap_mode="r+", allow_pickle=False)
    data[0, 0, 0, 1] = 0.125
    data.flush()
    cache.soil.close_mapping(data)
    with pytest.raises(ValueError, match="fingerprint"):
        cache.arrays(tmp_path, record)


def receipt(arm):
    return dict(
        parent=dict(
            site="site1",
            arm=arm,
            **dict.fromkeys((*cache.PARENT_CONTINUOUS, *cache.archive.SWITCHES), 0),
            passed=True,
        ),
        labels=dict(**dict.fromkeys((*cache.CONTINUOUS, *cache.SWITCHES), 0), passed=True),
        readback_exact=True,
    )


def test_parent_receipt_and_roster_are_required(tmp_path, monkeypatch):
    monkeypatch.setattr(cache.archive, "sealed", lambda _: (dict(pilot=False), "wrong"))
    with pytest.raises(ValueError, match="registered complete B14a"):
        cache.parent(tmp_path)
    monkeypatch.setattr(cache.archive, "sealed", lambda _: (dict(pilot=True), cache.PARENT))
    with pytest.raises(ValueError, match="registered complete B14a"):
        cache.parent(tmp_path)
    monkeypatch.setattr(cache.archive, "sealed", lambda _: (dict(pilot=False), cache.PARENT))
    assert cache.parent(tmp_path)[1] == cache.PARENT
    monkeypatch.setattr(cache, "ARMS", ("base", "vc90"))

    rows = {"site1/base": receipt("base"), "site1/vc90": receipt("vc90")}
    assert cache.matches_roster(rows, ["site1"])
    rows["site1/base"]["parent"]["daily_n"] = 2e-8
    assert not cache.matches_roster(rows, ["site1"])
    rows["site1/base"]["parent"]["daily_n"] = 0.0
    rows["site1/vc90"]["readback_exact"] = False
    assert not cache.matches_roster(rows, ["site1"])
    assert not cache.matches_roster({"site1/base": rows["site1/base"]}, ["site1"])


def test_complete_cache_receipt_round_trip_and_failure_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "N_SITES", 1)
    monkeypatch.setattr(cache, "ARMS", ("base",))
    monkeypatch.setattr(cache, "DAYS", 3)
    monkeypatch.setattr(cache, "SCHEMA", dict(u=(1, 1, 3, 48, 11), us=(1, 1, 3, 11)))
    upstream = dict(pilot=False, sites=["site1"], arms=["base"], runtime={"x64": True}, sources={"nodes": "example"})
    monkeypatch.setattr(cache.archive, "sealed", lambda _: (upstream, cache.PARENT))
    folder = tmp_path / cache.BASE / "labels"
    folder.mkdir(parents=True)
    cache.initialize_files(folder)
    flux, initial, source, annual = synthetic_arm()
    values, _ = cache.labels(flux, initial, source, annual)
    cache.store(folder, (0, 0), values)
    record = dict(
        format=1,
        source=cache.scripts(cache.SOURCES),
        protocol=cache.PROTOCOL,
        archive=cache.PARENT,
        sources=upstream["sources"],
        runtime=upstream["runtime"],
        sites=upstream["sites"],
        arms=["base"],
        physics=cache.soil.trace.replay.PHYSICS,
        environment=cache.ENV,
        cpu=23,
        affinity=[23],
        entries=1,
        half_hours=3 * 48,
        receipts={"site1/base": receipt("base")},
        files=cache.fingerprint(folder),
    )
    cache.write(folder / "run.json", record)
    digest = cache.sha(folder / "run.json")
    cache.write(folder / "complete.json", dict(run=digest, arms=1, files=2))
    actual, actual_digest = cache.sealed(tmp_path)
    assert actual == record and actual_digest == digest
    cache.write(folder / "failure.json", {"reason": "synthetic failure"})
    with pytest.raises(ValueError, match="labels seal"):
        cache.sealed(tmp_path)
