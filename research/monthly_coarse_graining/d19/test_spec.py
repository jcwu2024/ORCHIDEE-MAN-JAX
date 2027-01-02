"""Host-only checks. No JAX model compilation or teacher access."""

import ast
import unittest
from pathlib import Path

import numpy as np

from ..d17 import split
from . import loss_reference, plan, selection, spec


class Code(unittest.TestCase):
    def test_no_shadowed_exchange_call(self):
        tree = ast.parse(Path(__file__).with_name("exchange.py").read_text(encoding="utf8"))
        hydro = next(f for f in tree.body if getattr(f, "name", None) == "hydrology")
        functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        calls = {n.func.id for n in ast.walk(hydro) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assignments = {n.id for n in ast.walk(hydro) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.assertFalse(calls & functions & assignments, calls & functions & assignments)


class HostContract(unittest.TestCase):
    def test_assignment(self):
        for epoch in range(1, 5):
            blocks = plan.order(epoch)
            self.assertEqual(len(blocks), 170)
            self.assertEqual(len(blocks[-1]), 23)
            self.assertEqual(len({k for b in blocks for k in b}), 5350)
            for base in range(0, 170, 10):
                sites = [s for s, y in blocks[base]]
                for j in range(10):
                    self.assertEqual(blocks[base + j], [(s, 1961 + 5 * j) for s in sites])
        with self.assertRaises(ValueError):
            plan.order(5)
        with self.assertRaises(ValueError):
            plan.order(1, [split.groups()["validation"][0]])

    def test_rates(self):
        for i in range(1, 681):
            ref = loss_reference.lr(i)
            np.testing.assert_allclose(spec.rates(i), [ref["inherited"], ref["new"]], rtol=1e-14)
        for i in (0, 681, 2.5):
            with self.assertRaises(ValueError):
                spec.rates(i)
        np.testing.assert_allclose(spec.rates(17), [1e-5, 1e-4])
        np.testing.assert_allclose(spec.rates(680), [1e-6, 1e-5])

    def test_losses(self):
        loss_reference.check()
        self.assertEqual(len(spec.SIGMA), 10)
        self.assertEqual(spec.SPEC["loss"]["photo_fraction"], 0.5)
        self.assertEqual(spec.SPEC["loss"]["weights"], [0.2] * 5)
        self.assertEqual(spec.WIDTH - spec.OLD, 121 * 64 + 65 * 12)


def dummy(multiplier, fail=False, one_only=False):
    """Synthetic trajectories on static identifiers. Never reads the teacher."""
    sites = sorted(split.groups()["validation"])
    rows = {}
    scores = {}
    x = np.arange(1.0, 51.0)[:, None] * np.array([[2.0, 1.0]])
    for i, s in enumerate(sites):
        if i == 0 and fail:
            rows[s] = dict(passed=False, strict=False)
        else:
            m = multiplier if not one_only or i == 0 else 1.0
            rows[s] = dict(passed=True, strict=True, reference=x, predicted=x + m * np.array([[1.0, 0.5]]))
            scores[s] = 0.5 * m / 15 + 0.25 * m / (46 * 10)  # first 5-y change starts from zero
    return dict(
        rows=rows,
        passed=len(scores),
        strict=len(scores),
        station_scores=scores,
        count=67,
        score=float(np.mean(list(scores.values()))),
    )


class Selection(unittest.TestCase):
    def setUp(self):
        self.ref = dummy(1)
        self.zero = selection.paired(self.ref, self.ref)

    def test_roll_and_late(self):
        stock, _, five, late = selection.inventory(np.arange(1.0, 51.0)[:, None] * np.array([[2.0, 1.0]]))
        self.assertEqual(stock.shape, (50, 2))
        self.assertEqual(five.shape, (46, 2))
        np.testing.assert_array_equal(five, np.tile([10.0, 5.0], (46, 1)))
        np.testing.assert_array_equal(late, [[30.0, 15.0]])

    def test_missing_cannot_win(self):
        bad = selection.paired(self.ref, dummy(0.5, fail=True))
        self.assertEqual(len(bad["lost"]), 1)
        self.assertLess(bad["score"], self.zero["score"])
        result = selection.choose([self.zero, bad, self.zero])
        self.assertEqual((result["best"], result["stop"]), (0, "patience"))
        with self.assertRaises(ValueError):
            selection.choose([self.zero, bad, self.zero, self.zero])

    def test_impact_and_tie(self):
        good = selection.paired(self.ref, dummy(0.5))
        solo = selection.paired(self.ref, dummy(0.5, one_only=True))
        self.assertFalse(solo["all_without_one_lower"])
        self.assertTrue(good["all_without_one_lower"])
        result = selection.choose([self.zero, solo, good, good, good])
        self.assertEqual(result["best"], 2)
        self.assertFalse(result["validation_criteria"])  # constant offset does not improve late growth
        self.assertFalse(result["automatic_replacement"])
        self.assertEqual(result["stop"], "patience")


if __name__ == "__main__":
    unittest.main()
