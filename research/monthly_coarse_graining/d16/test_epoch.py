"""No accelerator or optimizer needed for schedule and checkpoint metadata tests."""

import unittest
from hashlib import sha256
from types import SimpleNamespace

from . import epoch


def adam(step):
    return None, (SimpleNamespace(count=step),)


def fake():
    p = epoch.plan("smoke")
    token = dict(mode="smoke", order_sha=sha256(epoch.encode(p)).hexdigest(), initial="start")
    first, last = p["order"]
    rows = [
        dict(
            visited=first,
            read=first,
            eligible=first,
            valid=first,
            updated=first,
            index=0,
            step=1,
            before="start",
            after="step1",
            accepted=True,
        ),
        dict(
            visited=last,
            read=last,
            eligible=last,
            valid=[],
            updated=[],
            index=1,
            step=1,
            before="step1",
            after="step1",
            accepted=False,
        ),
    ]
    return token, rows


class Schedule(unittest.TestCase):
    def test_full_epoch(self):
        from .. import atlas_plan

        sites = tuple((s, y) for s in sorted(atlas_plan.TRAIN) for y in epoch.windows.YEARS)
        p = epoch.plan("epoch", sites)
        m = epoch.summary(p["order"], [])
        self.assertEqual([len(b) for b in p["order"]], [8] * 563 + [6])
        self.assertEqual(m["planned"]["sites"], 451)
        self.assertEqual(m["planned"]["windows"], 4510)
        self.assertEqual(set(m["planned"]["per_site"].values()), {10})
        self.assertEqual(m["read"]["windows"], 0)
        self.assertEqual(m["updates"], 0)

    def test_formal_enrollment_is_not_the_legacy_pool(self):
        from .. import atlas_plan

        sites = tuple((s, y) for s in sorted(atlas_plan.TRAIN)[:4] for y in epoch.windows.YEARS)[:-1]
        first = epoch.plan("epoch", sites)
        again = epoch.plan("epoch", sites, 1)
        self.assertNotEqual(first["order"], again["order"])
        self.assertEqual(sorted(sum(first["order"], [])), sorted(sum(again["order"], [])))
        self.assertEqual(len(first["order"]), 5)
        with self.assertRaises(ValueError):
            epoch.plan("epoch", ((atlas_plan.DEV[0], 1961),))
        with self.assertRaises(ValueError):
            epoch.plan("epoch", ())

    def test_no_advance_after_rejection(self):
        token, rows = fake()
        order = epoch.check(token, rows, adam(1))
        m = epoch.summary(order, rows)
        self.assertEqual(
            [m[k]["windows"] for k in ("planned", "read", "eligible", "valid", "updated")], [3, 3, 3, 2, 2]
        )
        self.assertEqual(m["updates"], 1)
        for wrong in (0, 2):
            with self.assertRaisesRegex(ValueError, "optimizer"):
                epoch.check(token, rows, adam(wrong))

    def test_reject_reordered_and_partial(self):
        for change in (
            dict(index=1),
            dict(visited=[]),
            dict(updated=[]),
            dict(after="start"),
            dict(before="step1"),
            dict(updated=[epoch.plan("smoke")["order"][0][0]]),
        ):
            token, rows = fake()
            rows[0].update(change)
            with self.assertRaises(ValueError):
                epoch.check(token, rows, adam(1))

    def test_different_sources_cannot_resume(self):
        token, rows = fake()
        token["mode"] = "unified"
        with self.assertRaisesRegex(ValueError, "sequence"):
            epoch.check(token, rows, adam(1))
