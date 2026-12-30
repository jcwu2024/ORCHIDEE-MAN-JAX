"""Small CPU-free tests for the training membership and immutable packet boundary."""

import unittest

from . import inventory, restart, windows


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

    def test_window_needs_one_predecessor_only(self):
        cold, older = inventory.required(1961), inventory.required(1996)
        self.assertEqual(len(cold), 12)
        self.assertEqual(len(older), 15)
        self.assertEqual(
            {p for p in older if p.endswith("end.npz")}, {"labels-01/base/1995/end.npz", "labels-01/base/2000/end.npz"}
        )
        self.assertEqual({p for p in older if "half-" in p}, {"input-01/half-2000.npz"})
        self.assertEqual({p for p in older if p.endswith("labels.npz")}, {"labels-01/base/2000/labels.npz"})

    def test_manifest_dispatch_rejects_foreign_sites_and_versions(self):
        reader = object.__new__(windows.Reader)
        reader.pool = dict.fromkeys(name for name, _ in windows.SAMPLE)
        with self.assertRaisesRegex(ValueError, "training station"):
            reader.resolve("unknown", 1961)
        with self.assertRaisesRegex(ValueError, "unknown teacher"):
            reader._origin(dict(provider="unstamped", site=windows.SAMPLE[0][0], pins={}))

    def test_pool_has_all_ages_and_no_drop(self):
        pairs = [(site, year) for site in windows.forge_pool.pool() for year in windows.YEARS]
        for width, n, last in ((8, 454, 6), (16, 227, 14), (32, 114, 14)):
            _, batches = windows.shuffle(pairs, 0, width)
            self.assertEqual((len(batches), len(batches[-1])), (n, last))
            self.assertEqual(sorted(x for batch in batches for x in batch), sorted(pairs))

    def test_numeric_fingerprint(self):
        import numpy as np

        a = np.array([3.0, 2.0])
        self.assertNotEqual(restart.fingerprint({"a": a}), restart.fingerprint({"a": a[::-1]}))
        self.assertNotEqual(restart.fingerprint({"a": a}), restart.fingerprint({"a": a.reshape(2, 1)}))
        self.assertNotEqual(restart.fingerprint({"a": a}), restart.fingerprint({"a": a.astype(np.float32)}))
