"""D17 first-epoch readback checks on tiny synthetic arrays. No model execution."""

import unittest

import numpy as np

from . import audit_epoch as audit
from . import c_config


class AnnualEvidence(unittest.TestCase):
    def test_clipped_moment(self):
        rows = [dict(accepted=True, gradient=4e9), dict(accepted=False), dict(accepted=True, gradient=0.25)]
        audit.second_check(rows, np.array([0.999 * 0.001, 0.001 * 0.25**2]))
        with self.assertRaises(AssertionError):
            audit.second_check(rows, np.array([0.999 * 0.001 * 4e9, 0.001 * 0.25**2]))

    def test_clocks(self):
        age = np.arange(1.0, 51.0)
        x = np.column_stack((age, -2 * age))
        est = x.copy()
        est[34, 1] -= 5
        # Compare against a nonzero reference so order and bias sign both matter.
        row = dict(predicted=est + 3 * x, reference=3 * x)
        m = audit.station(row)
        self.assertEqual(m["mae_AGB"], 25.5)
        self.assertEqual(m["net5_mae_AGB"], 5.0)
        self.assertEqual(m["end_bias_BGB"], -100.0)
        self.assertEqual(m["late_net_bias_BGB"], -25.0)
        self.assertEqual(m["late_net_abs_BGB"], 25.0)
        self.assertEqual(m["late_net_abs_AGB"], 15.0)
        self.assertEqual(audit.series(x)[2].shape, (46, 2))

    def test_first_window_and_truncated_record(self):
        # An error that stays constant after establishment affects only the first rolling change.
        x = np.ones((50, 2))
        m = audit.station(dict(predicted=2 * x, reference=x))
        self.assertEqual(m["net5_mae_AGB"], 1 / 46)
        self.assertEqual(m["late_net_abs_BGB"], 0.0)
        with self.assertRaises(ValueError):
            audit.series(x[:-1])
        x[7, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.series(x)

    def test_stock_and_annual_loss(self):
        x = np.full((1, 5, 2), 120.0)
        y = x.copy()
        # A one-SD persistent AGB error has one nonzero annual difference.
        y[:, :, 0] += c_config.SCALE["AGB"]
        stock = (np.sqrt(2.0) - 1) / 2
        growth = (np.hypot(1.0, c_config.SCALE["AGB"] / c_config.SCALE["dAGB"]) - 1) / 10
        row = dict(prediction=y, reference=x, effective=1, components=[[0.0, 0.0, 0.0, stock, growth]])
        audit.check_biomass(row)
        row["components"][0][4] = 0.0
        with self.assertRaises(AssertionError):
            audit.check_biomass(row)


if __name__ == "__main__":
    unittest.main()
