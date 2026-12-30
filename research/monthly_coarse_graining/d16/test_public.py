"""Small offline checks for data isolation, normalization and continuous-panel scoring."""

import unittest
from types import SimpleNamespace

import numpy as np

from . import access, epoch, intake, normalization, packets, panel, windows


class Scope(unittest.TestCase):
    def setUp(self):
        a, b = sorted(k for k, _ in windows.SAMPLE)
        self.rows = {a: {"role": "train"}, b: {"role": "train"}, "extra": {"role": "dev"}}
        self.doc = dict(
            public=access.PUBLIC,
            source_id=epoch.SOURCE_ID,
            train=[a, b],
            evaluate=[],
            purpose="sample-readback",
            training_authorized=False,
        )

    def test_approval_split_from_historical_role(self):
        self.assertEqual(len(access.assignment(self.rows, self.doc, probe=True)), 2)
        with self.assertRaises(ValueError):
            access.assignment(self.rows, self.doc, probe=False)
        future = dict(
            self.doc,
            purpose="production",
            approval="unit-test",
            training_authorized=True,
            parameter_set="original",
            index_sha256="example",
            train=["extra"],
            evaluate=self.doc["train"],
        )
        usage = access.assignment(self.rows, future, probe=False)
        self.assertEqual(usage["extra"], "train")
        for patch in (
            {"train": ["not-public"]},
            {"train": future["evaluate"]},
            {"training_authorized": False},
            {"parameter_set": "unregistered"},
        ):
            with self.assertRaises(ValueError):
                access.assignment(self.rows, future | patch, probe=False)

    def test_no_evaluation_window_or_wrong_source(self):
        obj = SimpleNamespace(usage={"extra": "evaluate"})
        with self.assertRaisesRegex(ValueError, "permission"):
            packets.TrainingReader(obj, [("extra", 1961)])
        with self.assertRaisesRegex(ValueError, "permission"):
            packets.Store.read(obj, "extra", 1961, use="train")
        with self.assertRaisesRegex(ValueError, "source"):
            access.check_id(dict(access.IDENTITY, kind="sample"), "production")
        with self.assertRaisesRegex(ValueError, "teacher"):
            epoch.schedule("epoch", dict(provider="legacy"))
        with self.assertRaisesRegex(ValueError, "sample"):
            intake.freeze(SimpleNamespace(kind="sample"), {"kind": "sample"})

    def test_technical_restrictions_do_not_select_train(self):
        flags = dict.fromkeys(packets.FLAGS, False)
        entry = dict(flags=flags, eligible=True, fit_authorized=False)
        self.assertFalse(access.technical(entry))
        for flag in ("snow", "solid_input", "freeze", "cold", "water_warning", "independent_restriction"):
            self.assertTrue(access.technical(entry | {"flags": flags | {flag: True}}))
        epoch_id = dict(
            provider=epoch.SOURCE_ID,
            physical=epoch.REF,
            tree=access.TREE,
            windows=[["extra", 1961]],
            train=self.doc["train"],
            epoch=0,
            batch=8,
        )
        with self.assertRaisesRegex(ValueError, "training windows only"):
            epoch.schedule("epoch", epoch_id)

    def test_clock_and_state_chain(self):
        w = dict(first=1966, last=1970, before=87600, after=175200, prefix="1966/")
        access.clock(w)
        for change in (dict(prefix="../"), dict(first=1967), dict(before=1), dict(after=175201)):
            with self.assertRaises(ValueError):
                access.clock(w | change)
        packet = packets.Packet(
            dict(w, key="s", input=dict(parameters=[1] * 4), code="c"),
            {},
            dict(x=np.array(0.5)),
            dict(x=np.array(0.5)),
            "origin",
            "receipt",
        )
        before = packet.link() | {"after": 87600}
        packet.connect(before)
        for change in (dict(end="tamper"), dict(origin="other"), dict(parameters=[2] * 4), dict(after=1)):
            with self.assertRaisesRegex(ValueError, "discontinuous"):
                packet.connect(before | change)

    def test_index_rejects_nested_repeats(self):
        from hashlib import sha256

        raw = b'{"sites":{"s":1,"s":2}}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            access.signed(raw, sha256(raw).hexdigest())


class Numbers(unittest.TestCase):
    def test_weighted_moments(self):
        rng = np.random.default_rng(37)
        for tail in ((), (11,), (13,)):
            x = rng.normal(size=(7, 48, *tail))
            n, mu, total = normalization.merge(normalization.moments(x[:2]), normalization.moments(x[2:]))
            self.assertEqual(n, 336)
            np.testing.assert_allclose(mu, x.mean((0, 1)), rtol=0, atol=1e-14)
            np.testing.assert_allclose(np.sqrt(total / n), x.std((0, 1)), rtol=0, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "non-training"):
            normalization.Streaming({"one"}).add(("other", 1961), None)

    def test_stock_and_growth(self):
        y = np.arange(1, 51)[:, None] * np.array([[1.0, -2.0]])
        errors = panel.stocks(np.zeros_like(y), y)
        self.assertEqual(errors["mae_AGB"], 25.5)
        self.assertEqual(errors["net5_mae_BGB"], 10.0)
        self.assertEqual(errors["late_net_abs_AGB"], 15.0)
        self.assertEqual(errors["late_net_bias_BGB"], -30.0)
        x = panel.summarize(
            dict(
                a=dict(signed=True, strict=False, error={"compact": errors}),
                b=dict(signed=False, strict=False, error={}),
            )
        )
        self.assertEqual(x["signed"]["visited"], 2)
        self.assertEqual(x["strict"]["success"], 0)
        self.assertEqual(x["signed"]["compact"]["n"], 1)
        self.assertEqual(x["signed"]["native"]["n"], 0)
