"""D18-E01 algebra, split identity, ordering and immutable block recovery. No JAX or shards."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..d17 import split
from . import eval_blocks as b
from . import eval_pins as pin
from . import metrics as m


class TestEval(unittest.TestCase):
    def test_groups(self):
        groups = split.groups()
        plan = pin.blocks(groups)
        self.assertEqual(len(plan), 39)
        self.assertEqual(len(plan[4][-1]), 3)
        self.assertEqual(len(plan[-1][-1]), 7)
        with self.assertRaises(ValueError):
            pin.label("test", 0, 2)
        with self.assertRaises(ValueError):
            pin.label("train", 0, 1)
        groups["train"][0] = groups["validation"][0]
        with self.assertRaises(ValueError):
            pin.blocks(groups)

    def test_moments(self):
        q = np.arange(1825.0)[:, None] * np.ones((1, len(m.COLUMNS))) / 100
        a, years = b.measure(q * 2 + 3, q)
        np.testing.assert_allclose(a[:, 6], 4 * a[:, 2])
        np.testing.assert_allclose(a[:, 7], 2 * a[:, 2])
        np.testing.assert_allclose(years[1, :, 2], q[364::365, 2])
        np.testing.assert_allclose(years[1, :, 0], q[:, 0].reshape(5, 365).sum(1))

    def test_recovery(self):
        arrays = b.allocate(2)
        arrays["length"][:] = [10, 0]
        for k in ["years", "closure", "origin", "negative", "daily"]:
            arrays[k][0] = 0
        arrays["daily"][0, :, :, 0] = 1825
        arrays["clock"][0] = np.arange(1, 11) * 87600
        ref = {s: dict(predicted=np.zeros((50, 2)), reference=np.zeros((50, 2)), negative_days=0) for s in ("a", "b")}
        self.assertEqual(b.compare(["a", "b"], arrays, ref), (0.0, {"b": [0, None]}))
        with tempfile.TemporaryDirectory(dir=os.environ.get("D18_TMP", "tmp")) as d:
            home = Path(d).resolve()
            keys = (home, "train", 0, ["a", "b"], 2, "frozen")
            rec = b.release(*keys, arrays, dict(failed={"b": "case"}))
            self.assertEqual(rec["strict"], 1)
            self.assertEqual(rec, b.read(*keys)[0])
            with self.assertRaises(FileExistsError):
                b.release(*keys, arrays, dict(failed={"b": "case"}))
            with self.assertRaises(ValueError):
                b.read(*keys[:-1], "other")
            p = home / (rec["name"] + ".npz")
            p.write_bytes(p.read_bytes()[:-8])
            with self.assertRaises(ValueError):
                b.read(*keys)


if __name__ == "__main__":
    unittest.main()
