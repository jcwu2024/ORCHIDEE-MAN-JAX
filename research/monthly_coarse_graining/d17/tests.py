"""Metadata, deterministic order, scheduler and audit tests. No JAX, model or station payload reads."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import isolation, network, plan, readers, route, speed, split, teacher_water


def fake(values):
    missing = set(split.groups()["validation"]) - set(values)
    return dict(
        count=67,
        passed=len(values),
        failures={s: None for s in missing},
        station_scores=values,
        score=float(np.mean(list(values.values()))) if values else None,
    )


class Membership(unittest.TestCase):
    def test_frozen(self):
        g = split.groups()
        self.assertEqual([len(g[k]) for k in ("train", "validation", "test")], [535, 67, 67])
        self.assertTrue(set(g["train"]).isdisjoint(g["validation"]))
        self.assertEqual(len(set(sum(g.values(), []))), 669)

    def test_no_lookup(self):
        with TemporaryDirectory() as tmp:
            # Reject the category before any attempt to resolve a file.
            with self.assertRaisesRegex(ValueError, "no test access"):
                route.read(Path(tmp), "test", "")
            with self.assertRaisesRegex(ValueError, "outside release access"):
                route.authenticated(Path(tmp) / "absent", "", {"not-a-station"})

    def test_order(self):
        keys = plan.population()
        for width, n, tail in ((16, 335, 6), (32, 168, 6), (64, 84, 38)):
            order = plan.order(keys, width, 0)
            self.assertEqual((len(order), len(order[-1])), (n, tail))
            self.assertEqual(sorted(k for block in order for k in block), list(keys))
            self.assertEqual(order, plan.order(reversed(keys), width, 0))
            self.assertNotEqual(order, plan.order(keys, width, 1))
        self.assertEqual(
            plan.describe(keys, 16, 0)["digest"], "b0a23a4973e630a5bf37c6f583a92239e5a5722dd0a0e5b657780a1399e82eda"
        )

    def test_forbidden(self):
        s = split.groups()["validation"][0]
        for bad in [((s, 1961),), plan.population()[:1] * 2, ((split.groups()["train"][0], 2011),), ()]:
            with self.assertRaises(ValueError):
                plan.order(bad, 16, 0)

    def test_counts(self):
        blocks = plan.order(plan.population()[:3], 2, 1)
        rows = []
        for i, block in enumerate(blocks):
            keys = list(map(list, block))
            rows.append(
                dict(
                    attempted=keys,
                    readable=keys,
                    supported=keys,
                    valid=keys if i == 1 else keys[:1],
                    updated=keys if i == 1 else [],
                    accepted=bool(i),
                    step=i,
                )
            )
        result = plan.progress(plan.start(), blocks, rows)
        self.assertEqual(result["actual_updates"], 1)
        self.assertEqual(result["counts"]["attempted"]["windows"], 3)
        self.assertEqual(result["counts"]["updated"]["windows"], 1)
        rows[1]["step"] = 0
        with self.assertRaisesRegex(ValueError, "optimizer"):
            plan.progress(plan.start(), blocks, rows)

    def test_schema(self):
        def count(tree):
            if isinstance(tree, tuple):
                return sum(map(count, tree))
            return tree.size

        self.assertEqual(sum(map(count, network.initialize().values())), 357857)


class Safety(unittest.TestCase):
    def setUp(self):
        self.keys = [["train", 1961], ["other", 1966]]
        self.flags = dict(
            errors=[None, "carbon transition at 96000"],
            member_ok=[True, True],
            clock=[87600, 175200],
            numerical=True,
            accepted=False,
            step=12,
            lr=1e-4,
        )

    def test_exact_complement(self):
        good, fail = isolation.classify(self.keys, self.flags)
        self.assertEqual(good, [0])
        row = dict(
            policy=isolation.POLICY,
            rejected=self.flags,
            supported=self.keys,
            errors=[None],
            failed=fail,
            valid=self.keys[:1],
            updated=self.keys[:1],
            effective=1,
            step=13,
            clock=[87600],
            member_ok=[True],
            numerical=True,
            accepted=True,
            lr=1e-4,
        )
        self.assertEqual(isolation.confirm(row, 0, 0), 1)
        for altered in (dict(step=12), dict(updated=self.keys[1:]), dict(failed=[]), dict(lr=2e-4), dict(effective=2)):
            with self.assertRaises((ValueError, isolation.Stop)):
                isolation.confirm(dict(row, **altered), 0, 0)

    def test_no_unknown_mask(self):
        for altered in (
            dict(errors=[None, "initial roots"]),
            dict(clock=[87600, 175201]),
            dict(errors=[None, None], numerical=False),
        ):
            with self.assertRaises(isolation.Stop):
                isolation.classify(self.keys, dict(self.flags, **altered))

    def test_stop_repeated_faults(self):
        isolation.safety(2, 1, 0, 0)
        isolation.safety(16, 1, 120, 2)
        for args in ((2, 2, 0, 0), (8, 2, 0, 0), (16, 2, 46, 6)):
            with self.assertRaises(isolation.Stop):
                isolation.safety(*args)

    def test_never_publish_failed_recheck(self):
        case = self

        class Probe:
            size = 2

            def transfer(self, items):
                return items, {}

            def run(self, state, arr, n, lr):
                case.assertEqual(state, 12)
                if n == 2:
                    return 12, case.flags
                return 12, dict(accepted=False, step=12)

        row = dict(supported=self.keys)
        with self.assertRaisesRegex(isolation.Stop, "recheck"):
            isolation.attempt(Probe(), 12, ["one", "two"], row, 1e-4)
        self.assertEqual(row["updated"], [])
        self.assertEqual(row["failed_replay"]["step"], 12)


class ReadOrder(unittest.TestCase):
    def test_errors_and_tail(self):
        def load(i):
            if i == 2:
                raise RuntimeError("rejected")
            return i * 10

        for width in (1, 2):
            read = []
            for key, result in readers.pending([3, 2, 1], load, width):
                try:
                    read.append((key, result()))
                except RuntimeError as exc:
                    read.append((key, str(exc)))
            self.assertEqual(read, [(3, 30), (2, "rejected"), (1, 10)])
            self.assertEqual(list(readers.pending([], load, width)), [])

    def test_bounded(self):
        def keys():
            yield 1
            yield 2
            raise AssertionError("too many")

        rows = readers.pending(keys(), str, 2)
        key, result = next(rows)
        self.assertEqual((key, result()), (1, "1"))
        rows.close()


class WaterEvidence(unittest.TestCase):
    def setUp(self):
        self.solid = np.zeros((2, 48))
        self.solid[0, 4] = 0.25
        bits = np.zeros((2, 48), np.uint32)
        bits[0, 4] = (1 << 5) | (1 << 4)
        bits[1, 2] = teacher_water.SOIL | teacher_water.TOTAL
        self.aux = dict(bits=bits, sub=np.zeros(2), melt=np.array([0.25, 0]), water_peak=np.array([0.0, 0.007]))
        self.soil = self.aux["water_peak"].copy()
        self.rain = np.array([0.249, 0.007])
        self.m = dict(
            before=96,
            after=192,
            flags=dict(solid_input=True, water_warning=True),
            strict_water=False,
            water_events=[dict(k=147)],
            rain_residual_mm=0.249,
        )

    def check(self):
        return teacher_water.check(self.m, self.aux, self.soil, self.rain, np.zeros(3), self.solid)

    def test_disjoint_snow_and_warning(self):
        report = self.check()
        self.assertEqual(report["incomplete_flux_days"], 1)
        self.assertEqual(report["teacher_ledger_mm"], 0.007)
        self.assertEqual(report["snow_residual_mm"], 0.0)

    def test_preserve_receipt_and_interval_checks(self):
        self.m["water_events"][0]["k"] += 1
        with self.assertRaisesRegex(ValueError, "warning clocks"):
            self.check()
        self.m["water_events"][0]["k"] -= 1
        self.rain[0] += 0.01
        with self.assertRaisesRegex(ValueError, "producer rain"):
            self.check()
        self.rain[0] = 0.249
        self.aux["melt"][0] -= 1e-5
        with self.assertRaisesRegex(ValueError, "snow water"):
            self.check()

    def test_no_blanket_waiver(self):
        self.aux["water_peak"][1] = 1.1e-8
        with self.assertRaisesRegex(ValueError, "unattributed"):
            self.check()
        self.aux["bits"][0, 5] = 1 << 20
        with self.assertRaisesRegex(ValueError, "invalid Compact"):
            self.check()


class Decisions(unittest.TestCase):
    def setUp(self):
        self.sites = split.groups()["validation"]

    def test_coverage_first(self):
        schedule = plan.decide(plan.start(), 1, fake(dict.fromkeys(self.sites, 10.0)))
        next_schedule = plan.decide(schedule, 1, fake(dict.fromkeys(self.sites[:-1], 1.0)))
        self.assertEqual(next_schedule["best"], schedule["best"])

    def test_swapped_failure(self):
        one = dict.fromkeys(self.sites[1:], 1.0)
        one[self.sites[1]] = 99.0
        two = dict.fromkeys(self.sites, 1.0)
        del two[self.sites[1]]
        schedule = plan.decide(plan.start(), 1, fake(one))
        self.assertEqual(plan.decide(schedule, 1, fake(two))["best"]["epoch"], 0)
        two[self.sites[-1]] = 0.5
        self.assertEqual(plan.decide(schedule, 1, fake(two))["best"]["epoch"], 1)

    def test_plateau(self):
        seq = [plan.start()]
        for _ in range(10):
            seq.append(plan.decide(seq[-1], 3, fake(dict.fromkeys(self.sites, 1.0))))
        self.assertEqual(seq[4]["factor"], 0.5)
        self.assertEqual(seq[10]["accepted"], 30)
        self.assertTrue(seq[10]["stop"])
        self.assertFalse(seq[9]["stop"])
        self.assertAlmostEqual(plan.rate(seq[0], 335, 251), 3e-4)

    def test_zero_updates_and_empty(self):
        a = plan.decide(plan.start(), 0, fake(dict.fromkeys(self.sites, 0.0)))
        self.assertTrue(a["stop"])
        self.assertIsNone(a["best"])
        self.assertIsNone(plan.decide(plan.start(), 1, fake({}))["best"])

    def test_scales(self):
        metrics = dict(
            mae_AGB=15.0, mae_BGB=7.5, net5_mae_AGB=10.0, net5_mae_BGB=5.0, late_net_abs_AGB=15.0, late_net_abs_BGB=7.5
        )
        self.assertAlmostEqual(plan.station_score(metrics), 1.0)


class SpeedEvidence(unittest.TestCase):
    def test_headroom(self):
        old = dict(temp=3034752384, argument=564714528, output=8594185)
        limit = dict(bytes_limit=25559728128, bytes_in_use=34000000)
        self.assertTrue(speed.memory_plan(old, limit, 50 * 1024**2)["allow"])
        self.assertFalse(speed.memory_plan(old, {}, 50 * 1024**2)["allow"])
        self.assertFalse(speed.memory_plan(old, limit, 1024)["allow"])
        self.assertFalse(speed.memory_plan(dict(old, temp=24 * 1024**3), limit, 50 * 1024**2)["allow"])

    def test_timers(self):
        key = list(speed.EDGE)
        r = dict(
            attempted=[key, ["unused", 1961]],
            updated=[key],
            compute_s=1,
            read_s=4,
            wait_s=1,
            rejected=dict(compute_s=1.5, readback_s=0.3),
        )
        v = speed.timed([r], 4.0)
        self.assertTrue(v["accepted_edge"])
        self.assertEqual((v["failed"], v["updated"], v["updated_per_wall_s"], v["compute_s"]), (1, 1, 0.25, 2.5))
        self.assertEqual((v["uncovered_s"], v["readback_s"]), (0, 0.3))

    def test_unclip(self):
        for g in (np.array([0.15, 0.2]), np.array([-3.0, 4.0])):
            n = np.linalg.norm(g)
            row = dict(step=1, lr=speed.RATE, gradient=n, accepted=True)
            first = g / max(1, n) * 0.1
            np.testing.assert_allclose(speed.gradient(first, row), g)
            with self.assertRaises(ValueError):
                speed.gradient(first, dict(row, step=2))
            with self.assertRaises(ValueError):
                speed.gradient(first * 2, row)

    def test_whole_step(self):
        state = dict(first=np.array([0.03, -0.04]), second=np.array([0.00009, 0.00016]), weights=np.ones(2), step=1)
        row = dict(accepted=True, step=1, lr=speed.RATE, gradient=0.5)
        self.assertEqual(max(speed.compare_steps(state, row, state, row).values()), 0)
        with self.assertRaises(ValueError):
            speed.compare_steps(state, row, dict(state, first=-state["first"]), row)
        with self.assertRaises(ValueError):
            speed.maximum(np.array([1.0]), np.array([np.nan]))


if __name__ == "__main__":
    unittest.main()
