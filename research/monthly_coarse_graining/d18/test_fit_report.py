"""Small algebraic controls for the paired D18 annual summaries. No model or data files."""

import unittest

import numpy as np

from ..d17.audit_epoch import station
from .fit_report import by_year, change


def from_errors(values):
    z = np.zeros((50, 2))
    row = dict(reference=z.tolist(), predicted=np.array(values).tolist(), passed=True)
    return dict(**row, metrics=station(row))


class PairedTest(unittest.TestCase):
    def test_growth_origins_and_final_year(self):
        x = np.arange(1.0, 51.0)[:, None] * [1.0, -2.0]
        x[-1, 0] -= 5.0
        d = from_errors(x)
        out = by_year({"m": {"rows": {"s": d}}}, {"s"})
        self.assertEqual(sum(v["net5_AGB"] is not None for v in out), 46)
        self.assertEqual(out[4]["net5_AGB"], 5)
        self.assertEqual(out[-1]["net5_AGB"], 0)
        self.assertEqual(out[-1]["bias_BGB"], -100)
        self.assertEqual(d["metrics"]["late_net_abs_AGB"], 10)
        self.assertEqual(d["metrics"]["late_net_abs_BGB"], 30)

    def test_paired_severe_and_single_site_effect(self):
        panels = {}
        for k, scores in (("before", {"p": 1, "q": 2, "r": 3}), ("after", {"p": 0, "q": 4, "t": 1})):
            panels[k] = dict(
                station_scores=scores, rows={s: from_errors(np.full((50, 2), x)) for s, x in scores.items()}
            )
        rows = {"before": {"severe": ["p", "r"]}, "after": {"severe": ["q", "t"]}}
        paired = change("before", "after", panels, rows)
        self.assertEqual(paired["count"], 2)
        self.assertEqual(paired["resolved"], ["p"])
        self.assertEqual(paired["new"], ["q"])
        self.assertEqual(paired["score_delta"], 0.5)
        self.assertEqual(paired["omit_one_score_range"], [-1.0, 2.0])
        self.assertEqual(paired["metrics"]["mae_AGB"]["improved"], 1)
        self.assertEqual(paired["metrics"]["late_net_abs_BGB"]["equal"], 2)
        self.assertEqual(by_year(panels, set()), [])


if __name__ == "__main__":
    unittest.main()
