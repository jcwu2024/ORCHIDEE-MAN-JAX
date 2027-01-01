"""Algebraic controls on the D18 tables. No model initialization or teacher access."""

import unittest

import numpy as np

from . import contrasts, summarize
from . import metrics as m


class PairedTests(unittest.TestCase):
    def test_loo_keeps_denominators(self):
        tab = np.array([[[1.0, -1.0], [6.0, -4.0], [0.0, 2.0]], [[3.0, -1.0], [1.0, -1.0], [2.0, 0.0]]])
        row = contrasts.matched(tab, ["site1", "261.0-097.0", "site3"])
        self.assertEqual((row["n_sites"], row["n_pairs"]), (3, 6))
        self.assertEqual((row["B_better"], row["A_better"]), (1, 1))
        self.assertAlmostEqual(row["gain"], 1.0)
        self.assertAlmostEqual(row["gain_without_261"], -0.5)
        self.assertAlmostEqual(row["gain_loo_low"], -0.5)
        self.assertAlmostEqual(row["gain_loo_high"], 2.0)

    def test_constant_baseline_by_station_and_layer(self):
        # Across-station differences make pooled R2 excellent. Every prediction
        # nevertheless loses to each channel's own constant reference mean.
        pairs = [("p", 1961), ("q", 1961)]
        layers = np.arange(len(m.COLUMNS), dtype=float)[None, :] * 10
        inputs = {}
        for i, (s, y) in enumerate(pairs):
            ref = layers + 100 * i + np.array([[-1.0], [1.0], [-1.0], [1.0]])
            for arm in (0, 1):
                guess = ref + 2 if not arm else np.full_like(ref, ref.mean(axis=0))
                rows = [m.moments(guess[:1], ref[:1]), m.moments(guess[1:], ref[1:])]
                inputs[6, s, y, arm] = dict(daily=np.stack(rows))
        results = summarize.dynamic_skill(6, inputs, pairs)
        for key in ("moisture_pooled", "GPP", "temperature_pooled"):
            a, b = (x for x in results if x["variable"] == key)
            self.assertGreater(a["pooled_R2"], 0.99)
            self.assertAlmostEqual(a["within_skill"], -3.0)
            self.assertAlmostEqual(b["within_skill"], 0.0)
            self.assertAlmostEqual(a["constant_offset_fraction"], 1.0)
            self.assertAlmostEqual(b["constant_offset_fraction"], 0.0)
            self.assertEqual(a["beats_local_mean"], 0)

    def test_time_total_state_and_origin(self):
        # End-year stock, flux total and state mean must never use the same aggregation.
        x = np.zeros((1825, len(m.COLUMNS)))
        y = x.copy()
        y[:, 0] = 2
        y[:, 2] = np.repeat([5.0, 6.0, 8.0, 7.0, 6.0], 365)
        x[:, 2] = y[:, 2] + 12.0
        y[:, m.COLUMNS.index("root_temp")] = 290.0
        v = m.score(x, y, [16.0, 0.0], [4.0, 0.0], True)
        a, w, t = summarize.yearly_records(6, {(6, m.SITES[0], 1966, 1): v}, {(6, m.SITES[0], 1966, 1): v["months"]})
        self.assertEqual(len(t), 60)
        self.assertEqual(a[0]["teacher_GPP"], 730.0)
        self.assertEqual(a[0]["teacher_root_temp"], 290.0)
        self.assertEqual(a[0]["model_dAGB"], 1.0)
        self.assertEqual(w[0]["model_net_AGB"], 2.0)
        self.assertEqual(w[0]["teacher_net_AGB"], 2.0)
        self.assertEqual(a[-1]["model_AGB"] - a[-1]["teacher_AGB"], 12.0)


if __name__ == "__main__":
    unittest.main()
