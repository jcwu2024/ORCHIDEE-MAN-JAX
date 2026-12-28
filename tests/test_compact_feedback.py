"""Small array-only checks for the bounded exchange replay."""

from collections import namedtuple

import numpy as np

from research.compact_physics.supply import feedback as fb


def test_observed_qsurf_is_inlet_and_plant_fields_are_daily():
    x = namedtuple("X", fb.SWAPS)(*[np.float64(0) for _ in fb.SWAPS])
    archive = {
        k: np.arange(365 * 48).reshape(365, 48) + 1 if k in ("humrel", "qsurf") else np.arange(365) + 1
        for k in fb.SWAPS
    }
    a = fb.make_inputs({1032: x}, archive)
    assert a["k1032"] == x
    assert a["k1032_qsurf"] == x._replace(qsurf=1032)
    assert a["k1032_vcmax"] == x._replace(vcmax=22)
    assert a["k1032_combined"].humrel == 1032
    assert a["k1032_combined"].veget == 22


def test_all_sampled_clocks_contain_their_context():
    assert len(set(fb.CLOCKS)) == len(fb.CLOCKS)
    for k in fb.CLOCKS:
        assert sum(0 <= (k - 1) // 48 - i < fb.WINDOW for i in (1, 365)) == 1
    assert {1032, 1033, 1034, 2999, 3529, 20569} <= set(fb.CLOCKS)


def test_bitwise_zero_observation_and_record_reload(tmp_path):
    a = {"value": np.array([0.0, 1.0])}
    pin = fb.save(tmp_path, "unit", a)
    b = fb.pkg.read_npz(tmp_path / "unit.npz", pin)
    assert fb.delta(a, b)["bits_different"] == 0
    b["value"][0] = -0.0
    assert fb.delta(a, b)["bits_different"] == 1
