"""Lightweight numerical checks using synthetic pairs, no model loading."""

import csv
import gzip
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import eval_biomass as bio
from . import eval_blocks as blocks
from . import eval_process as hydro
from . import eval_report as report
from . import metrics as M


class ReportTest(unittest.TestCase):
    def test_growth_origin_and_years(self):
        x = np.zeros((2, 2, 50, 2))
        x[:, 1] = np.arange(1, 51)[None, :, None]
        x[:, 0] = x[:, 1]
        x[0, 0, 34, 0] += 6
        x[1, 0, 49, 1] -= 2
        y = bio.series(x)
        self.assertEqual(y["rolling5"].shape, (2, 2, 46, 2))
        np.testing.assert_array_equal(y["rolling5"][:, 1], 5)
        np.testing.assert_array_equal(y["late15"][:, 1], 15)
        s = ["1", "2"]
        sites = bio.sites_table({}, s, x)
        self.assertEqual(sites[0]["late_net_bias_AGB"], -6)
        self.assertEqual(sites[0]["end_abs_AGB"], 0)
        totals, annual = bio.summary({}, s, x, sites)
        self.assertEqual(len(totals), 8)
        self.assertEqual(
            [r["year"] for r in annual if r["pool"] == "AGB" and r["metric"] == "rolling5"], list(range(1965, 2011))
        )
        self.assertIsNone(totals[-1]["R2"])
        self.assertEqual(totals[-1]["site_median"], 1)
        self.assertEqual(totals[-1]["bias"], -1)

    def test_flags_and_pair(self):
        x = np.zeros((3, 2, 50, 2))
        x[:, 1, 49, 0] = [10, 21, 39]
        x[:, 0, 49, 0] = [1, 6, 9]
        x[1, 1, 34, 0] = 10
        x[0, 0, 49, 1] = 15
        rows = bio.sites_table({}, list("abc"), x)
        self.assertEqual([r["late_group"] for r in rows], [1, 0, 1])
        self.assertEqual([r["severe"] for r in rows], [1, 0, 1])
        self.assertEqual([r["stalled"] for r in rows], [1, 0, 0])
        r2 = bio.stats(x[:, :, 49:, 0])["R2"]
        ref = x[:, 1, 49, 0]
        self.assertAlmostEqual(r2, 1 - (9**2 + 15**2 + 30**2) / np.sum((ref - ref.mean()) ** 2))
        x[:, 0, 49, 0] += [2, -1, 0]
        later = bio.sites_table({}, list("abc"), x)
        delta, _ = bio.compare("train", [rows, later[::-1]])
        self.assertEqual([delta[-2][k] for k in ("better", "worse", "tied")], [1, 1, 1])
        self.assertAlmostEqual(delta[-2]["min_leave_one"], -1)
        self.assertAlmostEqual(delta[-2]["max_leave_one"], 0.5)
        _, sens = bio.profiles({(g, e): rows for g in ("train", "validation") for e in (2, 3)})
        self.assertAlmostEqual(sens[-2]["composition_shift"], 0)

    def test_station_layer_offsets(self):
        # Perfect tracking of slow shifts and daily weather can coexist with a poor raw skill.
        baseline = np.arange(len(M.COLUMNS), dtype=float)
        records = []
        for station in (0, 20):
            chunks = []
            for year in (0, 1):
                ref = baseline[None, :] + station + year + np.cos(np.arange(1825)[:, None])
                pred = 2 * (ref - station - baseline) + station + baseline + 3
                chunks.append(blocks.measure(pred, ref)[0])
            records.append(chunks)
        x = np.array(records)
        daily, sites = hydro.profile_rows(x, ["a", "b"], {}, True)
        row = next(r for r in daily if r["variable"] == "moisture")
        self.assertGreater(row["R2"], 0.8)
        self.assertLess(row["within_skill"], 0)
        self.assertAlmostEqual(row["centered_R2"], 0)
        self.assertAlmostEqual(row["centered_r"], 1)
        self.assertAlmostEqual(row["sd_ratio"], 2)
        self.assertEqual(row["days_layers"], 2 * 3650 * 11)
        self.assertEqual(len(sites), 2 * len(hydro.PROFILE))
        self.assertAlmostEqual(
            row["offset_fraction"], (row["centered_R2"] - row["within_skill"]) / (1 - row["within_skill"])
        )

    def test_signed_completes_but_fails_strict(self):
        data = blocks.allocate(1)
        data["length"][0] = 10
        data["negative"][:] = 0
        data["negative"][0, 2] = 1
        data["negative"][0, 8] = 2
        data["closure"][:] = 0.0
        data["clock"][0] = np.arange(1, 11) * 87600
        row = report.audit.coverage("train", 3, ["site"], data, {})[0]
        self.assertEqual((row["completed"], row["strict"], row["negative_days"]), (1, 0, 3))
        self.assertEqual(row["negative_blocks"], "1971-1975=1 2001-2005=2")
        self.assertEqual(row["first_block"], 1971)

    def test_constant_temporal_baseline_and_tsv(self):
        x = np.zeros((1, 10, len(M.COLUMNS), 8))
        x[:, :, :, 0] = 1825
        x[:, :, :, 1] = np.arange(len(M.COLUMNS))
        rec = hydro.across(hydro.per_layer(x), hydro.PROFILE["moisture"])
        self.assertEqual(rec["R2"], 1)
        self.assertEqual(rec["variable_sites"], 0)
        self.assertTrue(np.isnan(rec["centered_r"]) and np.isnan(rec["within_skill"]))
        with tempfile.TemporaryDirectory(dir=os.environ.get("D18_TMP", "tmp")) as d:
            dest = Path(d) / "one.tsv.gz"
            report.write(dest, [rec])
            with gzip.open(dest, "rt", encoding="utf-8") as fh:
                copy = next(csv.DictReader(fh, delimiter="\t"))
            self.assertEqual(copy["centered_r"], "")
            self.assertEqual(float(copy["R2"]), 1.0)
            with self.assertRaises(FileExistsError):
                report.write(dest, [rec])


if __name__ == "__main__":
    unittest.main()
