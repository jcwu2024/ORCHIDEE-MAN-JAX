"""Small CPU-free tests for the training membership and immutable packet boundary."""

import unittest

from . import restart, windows


class Windows(unittest.TestCase):
    def test_permutation_and_tail(self):
        pairs = [(name, first) for name, _ in windows.SAMPLE for first in windows.YEARS]
        plan = windows.shuffle(pairs, 0, 8)
        self.assertEqual(plan, windows.shuffle(reversed(pairs), 0, 8))
        self.assertNotEqual(plan[1], windows.shuffle(pairs, 1, 8)[1])
        self.assertEqual(list(map(len, plan[1])), [8, 8, 4])
        self.assertCountEqual([item for batch in plan[1] for item in batch], pairs)

    def test_reject_before_read(self):
        for rows in ([], [("unknown", 1961)], [("005.0-069.0", 1962)], windows.SAMPLE * 2):
            with self.assertRaises((AssertionError, ValueError, RuntimeError)):
                windows.shuffle(rows, 0, 2)

    def test_numeric_fingerprint(self):
        import numpy as np

        a = np.array([3.0, 2.0])
        self.assertNotEqual(restart.fingerprint({"a": a}), restart.fingerprint({"a": a[::-1]}))
        self.assertNotEqual(restart.fingerprint({"a": a}), restart.fingerprint({"a": a.reshape(2, 1)}))
        self.assertNotEqual(restart.fingerprint({"a": a}), restart.fingerprint({"a": a.astype(np.float32)}))
