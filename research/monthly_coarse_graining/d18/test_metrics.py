"""No JAX simulation or teacher files required."""

import unittest

import numpy as np

from . import metrics as m


class PairTests(unittest.TestCase):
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
