"""No JAX simulation or teacher files required."""

import unittest

import numpy as np

from . import gradient
from . import metrics as m


class PairTests(unittest.TestCase):
    def test_large_and_invalid(self):
        vec = np.array([3e200, -4e200])
        self.assertAlmostEqual(gradient.describe(vec)["norm"] / 1e200, 5.0)
        np.testing.assert_allclose(gradient.clip(vec), [0.6, -0.8])
        for a in (np.zeros(4), np.array([0.1, -0.2, 1e-296])):
            np.testing.assert_array_equal(gradient.clip(a), a)
        self.assertEqual(gradient.describe([np.inf, np.nan, 1e9])["finite"], 1)
        with self.assertRaises(ValueError):
            gradient.clip([np.inf])
        self.assertAlmostEqual(gradient.compare(vec, vec / 32)["cosine"], 1.0)

    def test_commute(self):
        x = np.arange(162, dtype=float).reshape(54, 3)
        y = x + np.sin(x)
        parts = [m.moments(y[:9], x[:9]), m.moments(y[9:], x[9:])]
        np.testing.assert_allclose(m.summary(parts), m.summary([m.moments(y, x)]), atol=1e-13)
        self.assertTrue(np.isnan(m.summary([m.moments(y[:1], x[:1])])[:, -1]).all())
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            m.moments(y * np.nan, x)

    def test_window(self):
        y = np.zeros((1825, len(m.COLUMNS)))
        y[:, 2:4] = 55 + (np.arange(len(y))[:, None] + 1) / 365
        y[:, 0] = 2
        y[:, m.COLUMNS.index("supply")] = 0.32
        p = y.copy()
        p[:, 2:4] -= 43
        row = m.score(p, y, [12, 12], [55, 55], True)
        np.testing.assert_allclose(row["delta"], 1)
        np.testing.assert_allclose(row["net"], 5)
        np.testing.assert_allclose(row["years"][:, :, 0], 730)
        np.testing.assert_allclose(row["months"][:, 1, 0], 56)
        np.testing.assert_allclose(row["months"][:, :, m.COLUMNS.index("supply")], 0.32)
        np.testing.assert_allclose(row["daily"][:, 2, 4] / 365, 43)
        np.testing.assert_allclose(row["months"][:, -1, 2:4], [[17, 17], [60, 60]])
