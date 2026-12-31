"""Small pure-array C contract tests. No JAX devices or model inputs."""

import unittest
from unittest.mock import patch

import numpy as np

from . import c_config, loss_stats, plan, route, split, verify_c


class ScaleC(unittest.TestCase):
    def test_contract(self):
        cfg = c_config.contract()
        self.assertEqual(cfg["training"], [535, 5350, 26750])
        self.assertEqual(cfg["targets"], verify_c.TARGETS)
        self.assertEqual(cfg["teacher"], route.BIND)
        self.assertEqual(cfg["order"], split.sha(route.encode(plan.population())))
        self.assertEqual([r[:3] for r in cfg["items"]], [list(k[:3]) for k in loss_stats.ITEMS])
        self.assertEqual(c_config.GROUPS, loss_stats.NAMES)
        self.assertEqual(c_config.WEIGHTS, (0.2,) * 5)
        self.assertEqual(c_config.SCALE["swe"], 1.0)
        with patch.object(c_config, "RAW", c_config.RAW + b" "):
            with self.assertRaisesRegex(ValueError, "changed D17-C"):
                c_config.contract()
        with self.assertRaises(ValueError):
            c_config.verify_training({}, cfg["release"])

    def test_window_origin(self):
        growth = np.array([[[2.0, -0.5]] * 5, [[1.0, 2.0]] * 5])
        start = np.array([[100.0, 27.0], [10.0, 30.0]])
        stock = start[:, None, :] + growth.cumsum(1)
        annual = np.concatenate([stock, growth], axis=2)
        sd = verify_c.pooled_scale(start, annual)
        expected = np.std([[2 * t, -0.5 * t] for t in range(1, 6)] + [[t, 2 * t] for t in range(1, 6)], axis=0)
        np.testing.assert_array_equal(sd, expected)
        self.assertFalse(np.allclose(sd, stock.std((0, 1))))
        self.assertFalse(np.allclose(sd, (stock[:, -1] - start).std(0)))
        with self.assertRaises(AssertionError):
            verify_c.pooled_scale(start + 1, annual)

    def test_effective_window_average(self):
        def row(x):
            return dict(
                accepted=True,
                loss=float(np.mean(x)),
                effective=len(x),
                updated=list(range(len(x))),
                components=[[v] * 5 for v in x],
            )

        rows = [row([1.0, 2.0]), row([6.0]), dict(accepted=False, updated=[])]
        rows[0]["rejected"] = dict(components=[[float("nan")] * 5])
        summary = c_config.grouped(rows)
        self.assertEqual(summary["windows"], 3)
        self.assertEqual(summary["total"], 3.0)
        self.assertEqual(list(summary["means"].values()), [3.0] * 5)
        self.assertIsNone(c_config.grouped([])["total"])
        for mutation in [dict(loss=7), dict(effective=0), dict(components=[[np.nan] * 5])]:
            with self.assertRaises(ValueError):
                c_config.grouped([dict(row([1.0]), **mutation)])

    def test_schedule_and_validation_unchanged(self):
        for epoch in range(5):
            info = plan.describe(plan.population(), 32, epoch)
            self.assertEqual([info["planned"], info["batches"], info["tail"]], [5350, 168, 6])
        self.assertEqual(
            plan.station_score(
                dict(
                    mae_AGB=15.0,
                    net5_mae_AGB=10.0,
                    late_net_abs_AGB=15.0,
                    mae_BGB=7.5,
                    net5_mae_BGB=5.0,
                    late_net_abs_BGB=7.5,
                )
            ),
            1.0,
        )
        self.assertEqual(plan.rate(plan.start(), 168, 125), 3e-4)
        self.assertEqual(plan.rate(plan.pilot_next(plan.start(), 168), 168, 0), 3e-4)


if __name__ == "__main__":
    unittest.main()
