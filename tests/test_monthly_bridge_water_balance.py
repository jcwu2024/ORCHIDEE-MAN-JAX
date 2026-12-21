import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_water_balance as b


def test_effective_outflow_includes_both_storage_pools_and_signed_evaporation():
    initial_mc = np.full(11, 0.25)
    thickness = np.full(11, 8.0)
    mc = np.stack((initial_mc.copy(), initial_mc.copy()))
    mc[0, 0] = 0.375  # First soil delta +1 mm.
    mc[1, 0] = 0.75  # Second soil delta +3 mm.
    rain = np.array([10.0, 0.0])
    store = np.array([3.0, 1.0])  # From 1 mm at restart, then a release of 2 mm.
    wet, bare, transp = np.zeros((3, 2, 48))
    wet[:, 0] = [2.0, -1.0]
    bare[:, 1] = [1.0, -1.0]
    transp[:, 2] = [2.0, 1.0]
    ru, dr = np.array([0.5, 0.0]), np.array([1.5, 0.0])
    capacity = np.array([4.0, 4.0])
    rows = b.daily_rows(1.0, initial_mc, thickness, rain, store, mc, wet, bare, transp, ru, dr, capacity)
    f = b.fields_of(rows)
    np.testing.assert_array_equal(f["soil_start"], [22.0, 23.0])
    np.testing.assert_array_equal(f["soil_end"], [23.0, 26.0])
    np.testing.assert_array_equal(f["store_start"], [1.0, 3.0])
    np.testing.assert_array_equal(f["effective_ground"], [6.0, 3.0])
    np.testing.assert_array_equal(f["effective_outflow"], [2.0, 0.0])
    np.testing.assert_array_equal(f["residual"], 0.0)
    # Changing the independently supplied drainage changes the residual only.
    changed = b.fields_of(
        b.daily_rows(1.0, initial_mc, thickness, rain, store, mc, wet, bare, transp, ru, dr + 0.25, capacity)
    )
    np.testing.assert_array_equal(changed["effective_outflow"], f["effective_outflow"])
    np.testing.assert_array_equal(changed["residual"], [0.25, 0.25])


def test_counts_preserve_roundoff_and_material_violations_separately():
    x = np.array([-1e-12, -1e-4, 0.0, 1.0, 1.000000000001, 1.0001])
    c = b.counts(x, upper=1.0)
    assert (c["below"], c["below_tol"], c["above"], c["above_tol"], c["zero"]) == (2, 1, 2, 1, 1)
    d = b.distribution(x)
    assert d["negative"] == 2 and d["negative_tol"] == 1 and d["zero"] == 1


def test_negative_restart_store_is_carried_without_truncation():
    mc = np.full((1, 11), 0.25)
    zero_day = np.zeros(1)
    zero_step = np.zeros((1, 48))
    data = b.fields_of(
        b.daily_rows(
            -0.03125,
            mc[0],
            np.full(11, 8.0),
            zero_day,
            np.array([-0.03125]),
            mc,
            zero_step,
            zero_step,
            zero_step,
            zero_day,
            zero_day,
            np.ones(1),
        )
    )
    np.testing.assert_array_equal(data["store_start"], [-0.03125])
    np.testing.assert_array_equal(data["store_end"], [-0.03125])
    np.testing.assert_array_equal(data["effective_outflow"], 0.0)
    np.testing.assert_array_equal(data["residual"], 0.0)


def test_sealed_array_reader_rejects_modified_files_and_returns_readonly(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "SCHEMA", {"rain": (2, 3), "daily": (2, 2, 3, len(b.FIELDS))})
    for name, shape in b.SCHEMA.items():
        np.save(tmp_path / f"{name}.npy", np.zeros(shape, dtype=np.float64), allow_pickle=False)
    receipt = dict(files=b.files(tmp_path))
    opened = b.arrays(tmp_path, receipt)
    try:
        assert not any(a.flags.writeable for a in opened.values())
    finally:
        for a in opened.values():
            b.archive.close_mapping(a)
    np.save(tmp_path / "rain.npy", np.ones((2, 3), dtype=np.float64), allow_pickle=False)
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        b.arrays(tmp_path, receipt)
