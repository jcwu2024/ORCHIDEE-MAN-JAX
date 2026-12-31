"""Tiny D17 scale checks only. No backend or raw data."""

import unittest

import numpy as np

from . import loss_stats as ls


class LossScales(unittest.TestCase):
    def test_scale_order(self):
        self.assertEqual(tuple(b - a for a, b in ls.SLICES), (6, 11, 4, 2, 2))
        self.assertEqual(len(ls.ITEMS), 25)
        ratio = np.ones(25)
        ratio[:3] = [0, 0.001, 0.02]
        b, weak = ls.select_sd(ratio * ls.FIXED)
        self.assertEqual(weak.sum(), 2)
        np.testing.assert_array_equal(b[:2], ls.FIXED[:2])
        self.assertAlmostEqual(b[2], ls.FIXED[2] * 0.02)

    def test_stocks(self):
        initial = ls.biomass(np.ones(21))
        np.testing.assert_allclose(initial, [0.14, 0.06])
        pairs = np.arange(22, dtype=float).reshape(11, 2) + 9
        first = ls.years(pairs[0], pairs[1:6])
        second = ls.years(pairs[5], pairs[6:])
        np.testing.assert_array_equal(np.vstack((first, second))[:, 2:], 2)
        np.testing.assert_array_equal(np.vstack((first, second))[:, :2], pairs[1:])

    def test_join(self):
        keys = [("a", 1961), ("a", 1966)]
        stock = np.arange(22, dtype=float).reshape(11, 2)
        origin = stock[[0, 5]].copy()
        annual = np.stack([ls.years(o, s) for o, s in zip(origin, stock[1:].reshape(2, 5, 2), strict=True)])
        moments = np.zeros((2, 25, 6))
        moments[:, :, 0] = [ls.expected(row[2]) for row in ls.ITEMS]
        moments[:, 0, 1] = [2, 4]
        moments[:, 0, 2] = moments[:, 0, 0] * 4
        moments[:, -4:, 1] = annual.mean(1)
        moments[:, -4:, 2] = 5 * annual.var(1)
        draws = np.zeros((2, 21, ls.SAMPLE))
        info = ls.summarize(keys, moments, draws, origin, annual)
        self.assertEqual(info["joins"], 1)
        self.assertAlmostEqual(info["items"][0]["sd"], np.sqrt(5))
        self.assertEqual(info["items"][-2]["n"], 10)
        self.assertEqual(info["items"][-1]["sd"], 0)
        self.assertEqual(info["items"][9]["n"], 2 * 1825 * 48 * 11)
        with self.assertRaises(ValueError):
            ls.summarize(keys[::-1], moments, draws, origin, annual)


if __name__ == "__main__":
    unittest.main()
