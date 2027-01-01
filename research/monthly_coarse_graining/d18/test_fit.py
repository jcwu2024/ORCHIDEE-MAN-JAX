"""Pure algebra/scheduling checks, no JAX computation or teacher access."""

import unittest
from copy import deepcopy

import numpy as np

from ..d17 import c_config, split
from . import fit_plan as fp


class FitPlanTest(unittest.TestCase):
    def test_epochs(self):
        orders = []
        for e in range(1, 4):
            blocks = fp.order(e)
            self.assertEqual([len(x) for x in blocks], [32] * 160 + [23] * 10)
            sequence = [s for b in blocks[::10] for s, _ in b]
            self.assertEqual(len(sequence), 535)
            self.assertSetEqual(set(sequence), set(split.groups()["train"]))
            for i, b in enumerate(blocks):
                self.assertEqual(b, [(s, 1961 + i % 10 * 5) for s, _ in blocks[i // 10 * 10]])
            orders.append(sequence)
        self.assertEqual(len(set(map(tuple, orders))), 3)
        with self.assertRaises(ValueError):
            fp.order(4)

    def test_two_origins(self):
        # Identical growth with a persistent stock offset. Discarded middle lane
        # cannot substitute for the surviving station on either side.
        prior = dict(
            updated=[["x", 1961], ["y", 1961], ["z", 1961]],
            prediction=[[[9, 4]], [[30, 7]], [[11, 3]]],
            reference=[[[5, 1]], [[3, 2]], [[7, 0]]],
        )
        x = np.arange(20).reshape(2, 5, 2) + 2.0
        y = x - np.array([4.0, 3.0])
        z = np.array([4.0, 3.0]) / [c_config.SCALE[a] for a in ("AGB", "BGB")]
        stock = float(np.mean(np.sqrt(1 + z * z) - 1))
        row = dict(
            updated=[["x", 1966], ["z", 1966]],
            prediction=x.tolist(),
            reference=y.tolist(),
            model_start=[[9, 4], [11, 3]],
            teacher_start=[[5, 1], [7, 0]],
            components=[[0, 0, 0, stock, 0]] * 2,
        )
        fp.verify_start(row, prior)
        for key in ("model_start", "teacher_start"):
            other = deepcopy(row)
            other[key].reverse()
            with self.assertRaises(AssertionError):
                fp.verify_start(other, prior)
        row["components"][0][-1] = 1.0
        with self.assertRaises(AssertionError):
            fp.verify_start(row, prior)

    def test_disallow_wrong_prefix(self):
        with self.assertRaises(ValueError):
            fp.verify_epoch({"smoke": []}, 1, [{"attempted": [], "readable": []}])
        self.assertEqual(fp.verify_epoch({"smoke": []}, 1, [])["planned"], 5350)


if __name__ == "__main__":
    unittest.main()
