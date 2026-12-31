"""Small first-principles checks for the archive reader only."""

import unittest

import numpy as np

from . import audit_epoch as first
from . import trajectory_audit as series


class ForecastComparison(unittest.TestCase):
    def test_predictive_r2_allows_negative(self):
        metrics = series.cross_section([1.0, 2.0, 3.0], [3.0, 4.0, 5.0])
        self.assertEqual(metrics["bias"], 2.0)
        self.assertEqual(metrics["mae"], 2.0)
        self.assertEqual(metrics["r2"], -5.0)  # Correlation would be 1.
        self.assertIsNone(series.cross_section([2.0, 2.0], [1.0, 2.0])["r2"])
        with self.assertRaises(ValueError):
            series.cross_section([1.0, np.nan], [1.0, 2.0])

    def test_same_station_and_endpoints(self):
        rows = {}
        for i in (1, 2, 3):
            ref = np.arange(1.0, 51.0)[:, None] * np.array([i, 2 * i])
            pred = ref.copy()
            pred[34, 0] += 1
            pred[-1, 1] -= 2
            row = dict(predicted=pred, reference=ref, passed=True)
            row["metrics"] = first.station(row)
            rows[str(i)] = row
        rows["failed"] = dict(passed=False)
        score = series.endpoints(rows, ["1", "3"])
        self.assertEqual(score["count"], 2)
        self.assertEqual(score["cross"]["end_AGB"]["r2"], 1.0)
        self.assertEqual(score["cross"]["late_net_AGB"]["bias"], -1.0)
        self.assertAlmostEqual(score["cross"]["late_net_AGB"]["r2"], 1 - 2 / 450)
        self.assertEqual(score["cross"]["end_BGB"]["mae"], 2.0)
        self.assertEqual(score["cross"]["late_net_BGB"]["bias"], -2.0)
        with self.assertRaises(ValueError):
            series.endpoints(rows, ["1", "failed"])
        result = series.paired_changes(rows, rows, ["1", "3"])
        self.assertEqual(result["late_net_abs_AGB"]["equal"], 2)
        self.assertEqual(result["mae_BGB"]["omit_one_range"], [0.0, 0.0])

    def test_change_of_mae_exposes_single_large_improvement(self):
        def panel(seq):
            out = {}
            for i, offset in enumerate(seq):
                x = np.full((50, 2), offset, dtype=float)
                out[i] = dict(metrics=first.station(dict(predicted=x, reference=np.zeros_like(x))))
            return out

        before = panel([6, 0, 0])
        after = panel([1, 1, -1])
        diff = series.paired_changes(before, after, {0, 1, 2})
        self.assertEqual(diff["end_abs_BGB"]["improved"], 1)
        self.assertEqual(diff["end_abs_AGB"]["mean"], -1.0)
        self.assertEqual(diff["end_abs_AGB"]["omit_one_range"], [-2.0, 1.0])
        self.assertEqual(diff["late_net_abs_AGB"]["equal"], 3)


if __name__ == "__main__":
    unittest.main()
