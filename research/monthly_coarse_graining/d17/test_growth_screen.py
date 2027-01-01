"""Small offline fixtures for coverage, membership and growth endpoints."""

import unittest
from pathlib import Path

import numpy as np

from . import growth_screen as screen
from . import trajectory_audit as audit


class ContinuationTest(unittest.TestCase):
    def test_split_receipts(self):
        for n in (1, 2, 5, 6, 10, 15):
            expected = "fit-c-01" if n == 1 else "fit-c-02-05" if n <= 5 else "fit-c-06-15"
            self.assertEqual(audit.evidence(Path("root"), n), Path("root", expected, "evidence"))
        self.assertEqual(audit.continuation(14).resumed_step, 840)
        self.assertEqual(audit.continuation(6).job, "17856850")
        with self.assertRaises(ValueError):
            audit.evidence(Path("root"), 16)

    def test_inclusive_absolute_unrounded(self):
        self.assertTrue(screen.low_growth(10, -1))
        self.assertTrue(screen.low_growth(10, 1))
        self.assertFalse(screen.low_growth(10, -1.00000000001))
        self.assertFalse(screen.low_growth(9.9999999999, 0.5))
        with self.assertRaises(ValueError):
            screen.low_growth(20, np.nan)

    def test_panel_does_not_screen_belowground_or_failed(self):
        a = np.zeros((50, 2))
        a[34, :] = [2.0, 3.0]
        a[49, :] = [12.0, 25.0]
        b = np.zeros((50, 2))
        b[34, :] = [6.0, 4.0]
        b[49, :] = [5.0, 28.0]
        ok = dict(passed=True, strict=True, reference=a, predicted=b)
        ok["metrics"] = audit.first.station(ok)
        keys = [*screen.FOCUS, *(f"other-{i}" for i in range(60))]
        cohort = dict.fromkeys(keys, ok)
        cohort[keys[-1]] = dict(passed=False, strict=False)
        counts, rows = screen.panel(cohort, 6)
        self.assertEqual((counts["low"], counts["passed"], counts["eligible"]), (66, 66, 66))
        good = next(r for r in rows if r["passed"])
        self.assertEqual(good["prediction_AGB"], -1.0)
        self.assertEqual(good["prediction_BGB"], 24.0)
        self.assertIsNone(next(r for r in rows if not r["passed"])["low"])
        del cohort[keys[-1]]
        with self.assertRaises(ValueError):
            screen.panel(cohort, 7)

    def test_late_score_preserves_original_normalization(self):
        scores = {
            "mae_AGB": 0,
            "mae_BGB": 0,
            "net5_mae_AGB": 0,
            "net5_mae_BGB": 0,
            "late_net_abs_AGB": 7,
            "late_net_abs_BGB": 4,
        }
        self.assertAlmostEqual(screen.growth_component(7.0, 4.0) * 0.25, audit.plan.station_score(scores))

    def test_nonfinite_norm_does_not_identify_a_nonfinite_lane(self):
        keys = [["A", 1961], ["B", 1966]]
        r = dict(
            member_ok=[True, True],
            errors=[None, None],
            clock=[87600, 175200],
            numerical=False,
            accepted=False,
            initial_gradient=[0.1, None],
            gradient=None,
        )
        self.assertEqual(audit.unlocalized(keys, r), [keys[1]])
        for change in (
            dict(member_ok=[True, False]),
            dict(gradient=0.1),
            dict(accepted=True),
            dict(clock=[0, 175200]),
            dict(initial_gradient=[0.1]),
        ):
            with self.assertRaises((ValueError, audit.isolation.Stop)):
                audit.unlocalized(keys, {**r, **change})


if __name__ == "__main__":
    unittest.main()
