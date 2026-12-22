"""Synthetic, training-only shape and archive round-trip checks for the B15 package."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_package as pack
from research.monthly_coarse_graining import compact_driver, compact_package, daily_boundary, daily_joint


def inputs(years, arm_index=0):
    """Use the real argument tree types without a physical case or generated reference data."""
    classes = compact_package.classes()

    def static(prefix):
        cls = classes[prefix]
        values = {}
        for k in cls._fields:
            key = prefix + "." + k
            if key in classes:
                values[k] = static(key)
            elif key == "site.exchange.parameters":
                values[k] = {"lai_light": static(key + ".lai_light"), "p": np.array(1.0)}
            elif key in ("site.snow", "site.aeration"):
                values[k] = {"allowed": np.array(True)}
            elif key == "site.tide":
                values[k] = np.zeros((1, 584))
            elif key == "column.clock":
                values[k] = np.array(pack.CLOCK)
            else:
                values[k] = np.array(1.0)
        return cls(**values)

    n = 365 * years

    def array(shape, value=0.0):
        return np.broadcast_to(np.array(value, dtype=np.float64), shape)

    air = compact_driver.Atmosphere(*(array((n, 48), 1.0) for _ in pack.Atmosphere._fields))
    days = compact_driver.Days(air, array((n, 48, 13)), np.arange(n) % 365 == 0, pack.CLOCK + 48 * np.arange(1, n + 1))
    end = daily_boundary.Fields(
        array((n, 48)), array((n, 48)), array((n, 48)), array((n, 48, 11)), array((n, 48, 11), arm_index)
    )
    target = daily_joint.Target(array((n, 6), arm_index), end, array((n, 11)), array((n, 11)))
    return static("site"), static("column"), np.full(4, 1.0 + arm_index), days, target


def test_shared_and_arm_archives_rebuild_exactly(tmp_path):
    data = SimpleNamespace(coupled=lambda site, arm, years: inputs(years, pack.ARMS.index(arm)))
    row = pack.site_archives(tmp_path, 0, "synthetic", 6, data)
    assert row["years"] == 6 and tuple(row["arms"]) == pack.ARMS
    first_shared, first_arm = pack.split_fields(pack.training_data.pack(inputs(6)), 6)
    assert row["raw_bytes"] == sum(v.nbytes for v in first_shared.values()) + 5 * sum(
        v.nbytes for v in first_arm.values()
    )
    assert len(list(tmp_path.rglob("*.npz"))) == 6
    shared = pack.read_archive(tmp_path, row["shared"], "cases/00/shared.npz")
    assert all(k.startswith(("site.", "column.", "days.")) for k in shared)
    for arm in ("base", "slow_plus"):
        sample = pack.read_archive(tmp_path, row["arms"][arm], f"cases/00/{arm}.npz")
        assert set(sample) == {
            "params",
            "target.obs",
            "target.end.humrel",
            "target.end.qsurf",
            "target.end.growth",
            "target.end.stempdiag",
            "target.end.shumdiag",
            "target.moisture",
            "target.roots",
        }
        example = pack.training_data.unpack(dict(shared, **sample), 6)
        pack.exact_fields(pack.training_data.pack(inputs(6, pack.ARMS.index(arm))), pack.training_data.pack(example))


def test_windows_and_static_metadata_cannot_contain_future_arrays():
    for years in (6, 24):
        fields = pack.training_data.pack(inputs(years))
        shared, arm = pack.split_fields(fields, years)
        assert len(shared) + len(arm) == len(fields)
        assert shared["site.tide"].shape == (1, 584)
        fields["target.obs"] = np.zeros((365 * (years + 1), 6))
        with pytest.raises(ValueError, match="outside registered window"):
            pack.split_fields(fields, years)
        fields = pack.training_data.pack(inputs(years))
        fields["site.salt"] = np.zeros(365 * years * 2)
        with pytest.raises(ValueError, match="temporal initial field"):
            pack.split_fields(fields, years)
    fields = pack.training_data.pack(inputs(6))
    fields["future.truth"] = np.zeros(1)
    with pytest.raises(ValueError, match="unexpected trainer argument"):
        pack.split_fields(fields, 6)


def test_shared_weather_must_match_every_arm(tmp_path, monkeypatch):
    # Keep this test lightweight: only the first weather/column comparison matters.
    monkeypatch.setattr(pack.training_data, "pack", lambda item: item[0])
    monkeypatch.setattr(pack.training_data, "unpack", lambda fields, years: (fields, None, None, None, None))
    monkeypatch.setattr(
        pack, "split_fields", lambda fields, years: ({"days.met": fields["days.met"]}, {"params": fields["params"]})
    )
    data = SimpleNamespace(
        coupled=lambda site, arm, years: (
            {"days.met": np.array([1.0 if arm == "base" else 2.0]), "params": np.ones(4)},
            None,
            None,
            None,
            None,
        )
    )
    with pytest.raises(ValueError, match="changed numeric field days.met"):
        pack.site_archives(tmp_path, 0, "synthetic", 6, data)


def test_archive_seal_and_signed_zero(tmp_path):
    values = {"a": np.array([-0.0, 0.0, 3.0])}
    receipt = pack.save_archive(tmp_path, "a.npz", values)
    before = pack.verify_file(tmp_path, receipt, "a.npz")
    pack.exact_fields(values, pack.read_archive(tmp_path, receipt, "a.npz", checked_stamp=before))
    with pytest.raises(ValueError, match="changed numeric field"):
        pack.exact_fields(values, {"a": np.array([0.0, 0.0, 3.0])})
    saved = tmp_path / "a.npz"
    with saved.open("r+b") as stream:
        stream.seek(10)
        byte = stream.read(1)
        stream.seek(10)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="archive hash changed"):
        pack.verify_file(tmp_path, receipt, "a.npz")
    with pytest.raises(ValueError, match="archive changed after verification"):
        pack.read_archive(tmp_path, receipt, "a.npz", checked_stamp=before)


def test_expected_b15_schedule_uses_only_frozen_training_windows():
    years = {f"site-{i:02d}": 24 if i < 20 else 6 for i in range(58)}
    tasks = pack.expected_schedule(years)
    assert len(tasks) == 1450 and all(len(keys) == 2 for _, keys in tasks)
    assert sum(years[s] for _, keys in tasks for s, _ in keys) == 35400
    with pytest.raises(ValueError, match="roster"):
        pack.expected_schedule(dict(years, **{"site-21": 24}))
