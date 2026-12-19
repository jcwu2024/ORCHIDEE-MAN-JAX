"""Synthetic cohort, complete rooted objective and mixed-length checkpoint controls."""

import json
from collections import Counter
from functools import partial
from time import perf_counter, process_time
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import psutil
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import (
    daily_joint,
    rooted_assess,
    rooted_boundary,
    rooted_fit,
    rooted_model,
    rooted_span,
)
from research.monthly_coarse_graining.compact_run import compile_checked, execute


def sites():
    return [*rooted_span.long_labels.SITES, *(f"synthetic-{i}" for i in range(26))]


def test_fixed_balanced_schedule():
    original = sites()
    schedule = rooted_span.tasks(original)
    assert schedule == rooted_span.tasks(original) and len(schedule) == 640
    for epoch in range(1, 5):
        calls = [keys[0] for round_, keys in schedule if round_ == epoch]
        expected = Counter(
            {
                (site, arm): 2 if site in rooted_span.long_labels.SITES else 1
                for site in original
                for arm in rooted_span.trainer.fit.FIT_ARMS
            }
        )
        assert len(calls) == 160 and Counter(calls) == expected
    with pytest.raises(ValueError, match="fixed original 29"):
        rooted_span.tasks(original[:-1])


def test_short_samples_remain_original_and_only_long_sites_use_long_labels(monkeypatch):
    original_sites = sites()
    roster = dict(
        group="train",
        prefix=None,
        rows=[{"site": s, "status": "admitted"} for s in original_sites]
        + [{"site": f"excluded-{i}", "status": "failed"} for i in range(3)],
    )
    rows = {r["site"]: r for r in roster["rows"] if r["status"] == "admitted"}
    admission = dict(rows={s: {"site": s} for s in rooted_span.long_labels.SITES})
    monkeypatch.setattr(rooted_span.long_fit, "admitted", lambda *_: admission)
    monkeypatch.setattr(rooted_span.data, "roster", lambda *_: roster)
    loads = []

    def case_input(physical, row, ident, count):
        loads.append((row["site"], count))
        return row["site"]

    monkeypatch.setattr(rooted_span.long_fit, "case_input", case_input)
    monkeypatch.setattr(
        rooted_span.long_fit, "example", lambda folder, row, case, arm: ("long", row["site"], case, arm)
    )
    original = SimpleNamespace(roster=roster, rows=rows, ident={}, coupled=lambda code, arm: ("short", code, arm))
    long_site, ordinary = original_sites[0], original_sites[-1]
    for mode in rooted_span.MODES:
        args = SimpleNamespace(mode=mode, physical="physical", labels="labels", panel="panel")
        dataset = rooted_span.Dataset(args, original)
        assert dataset.recheck() == roster
        assert dataset.get(ordinary, "base") == ("short", ordinary, "base")
        if mode == "span6":
            assert dataset.get(long_site, "base") == ("short", long_site, "base") and loads == []
        else:
            assert dataset.get(long_site, "base") == ("long", long_site, long_site, "base")
            assert dataset.get(long_site, "vc90") == ("long", long_site, long_site, "vc90")
            assert loads[-1] == (long_site, rooted_span.LONG)
    assert len(loads) == 2


class ToyState(NamedTuple):
    memory: object
    roots: object
    clock: object


class ToyWeather(NamedTuple):
    driver: object
    end_clock: object


class ToyBalance(NamedTuple):
    balance: object


class ToyDaily(NamedTuple):
    obs: object
    carbon: ToyBalance


def test_checkpointed_rooted_objective_matches_direct_and_cut_only_changes_derivative(monkeypatch):
    def begin(p, column):
        return ToyState(column.memory + p["initial"], column.roots, column.clock)

    def encode(p, norm, days):
        return days._replace(driver=days.driver * p["encoder"])

    def scan(site, initial, params, part, p, norm, *, trace=False, remat=False):
        assert trace and remat

        def advance(old, day):
            driver, clock = day
            checkify.check(old.clock + 48 == clock, "toy source clock")
            value = 0.999 * old.memory + 0.002 * p["grow"] * driver
            root = 0.998 * old.roots + 0.001 * value
            h = jax.nn.sigmoid(value)
            fields = net.Fields(h, 0.01 + 0.001 * h, 0.8 * h, 300.0 + value, h)
            pred = rooted_boundary.Prediction(fields, value, value, h, h, root)
            obs = jnp.stack((1.0 + value, 0.5 * value + 0.1, 3.0 + value, 2.0 + root, 0.2 * value, 0.1 * value))
            return ToyState(value, root, clock), (ToyDaily(obs, ToyBalance(jnp.asarray(0.0))), pred, h)

        return jax.lax.scan(jax.checkpoint(advance), initial, part)

    monkeypatch.setattr(rooted_model, "begin", begin)
    monkeypatch.setattr(rooted_model, "encode", encode)
    monkeypatch.setattr(rooted_model, "scan", scan)
    with jax.enable_x64():
        n = 730
        p = {"initial": jnp.asarray(0.1), "encoder": jnp.asarray(0.9), "grow": jnp.asarray(0.4)}
        norm = net.Norm(
            net.Scale(np.zeros(13), np.ones(13)),
            net.Scale(np.asarray(0.0), np.asarray(0.01)),
            net.Scale(np.asarray(0.0), np.asarray(1.0)),
        )
        start = ToyState(jnp.asarray(0.4), jnp.asarray(0.5), jnp.asarray(0))
        day = ToyWeather(jnp.linspace(0.5, 1.5, n), jnp.arange(1, n + 1) * 48)
        target_fields = net.Fields(*[jnp.full(n, v) for v in (0.6, 0.012, 0.5, 300.0, 0.4)])
        y = daily_joint.Target(
            jnp.broadcast_to(jnp.asarray([1.4, 0.3, 3.4, 2.5, 0.08, 0.04]), (n, 6)),
            target_fields,
            jnp.full(n, 0.6),
            jnp.full(n, 0.4),
        )
        values = jax.device_put((p, norm, np.asarray(0.0), start, np.ones(4), day, y))

        def evaluate(fn):
            exe, _ = compile_checked(jax.value_and_grad(fn, has_aux=True), *values)
            return execute(exe, *values)[0]

        direct, g0 = evaluate(partial(rooted_fit.coupled, emphasis=1.2))
        continuous, g1 = evaluate(partial(rooted_span.objective, emphasis=1.2, cut=False, block=365))
        cut, g2 = evaluate(partial(rooted_span.objective, emphasis=1.2, cut=True, block=365))
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-10), direct, continuous)
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-10), continuous, cut)
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10), g0, g1)
        assert abs(float(g1["initial"] - g2["initial"])) > 1e-6


def test_two_shape_training_checkpoint_failure_and_resume(tmp_path, monkeypatch):
    class Days(NamedTuple):
        end_clock: object

    class Dataset:
        def __init__(self, roster, fail=False):
            self.roster, self.fail, self.calls = roster, fail, 0

        def length(self, code):
            return rooted_span.BLOCK if code == "short" else rooted_span.LONG

        def get(self, code, arm):
            self.calls += 1
            if self.fail and self.calls == 3:
                raise ValueError("synthetic abandoned step")
            days = Days(np.arange(self.length(code)))
            return np.asarray(0.0), np.asarray(0.0), np.ones(4), days, np.asarray(0.1 if arm == "base" else 0.2)

        def recheck(self):
            return self.roster

    def toy(p, norm, site, state, params, days, target, **kwargs):
        loss = jnp.mean((p["initial"][1] - target) ** 2) * (len(days.end_clock) / rooted_span.BLOCK)
        return loss, (jnp.full(15, loss), jnp.arange(8.0))

    monkeypatch.setattr(rooted_fit, "coupled", toy)
    monkeypatch.setattr(rooted_span, "objective", toy)
    config = dict(seed=17, width=4, memory=8)
    receipt = dict(report="synthetic-report", weights="synthetic-weights", step=730, network=config)
    monkeypatch.setattr(rooted_span, "starting_receipt", lambda *_: receipt)
    roster = dict(
        group="train",
        prefix=None,
        rows=[{"site": "short", "status": "admitted"}, {"site": "long", "status": "admitted"}],
    )
    schedule = [(1, [("short", "base")]), (1, [("long", "base")]), (1, [("short", "vc90")]), (1, [("long", "vc90")])]

    def record():
        return dict(
            source=rooted_span.scripts(rooted_span.SOURCES),
            network=config,
            roster=roster,
            kind="rooted_span",
            days=rooted_span.LONG,
            starting=receipt,
            physics="synthetic",
            experiment={"mode": "span24"},
        )

    def args(output, resume=None):
        return SimpleNamespace(
            output=output,
            resume=resume,
            fit=tmp_path / "synthetic",
            rate=0.001,
            seed=17,
            batch=1,
            emphasis=1.0,
            mode="span24",
            save_every=1,
        )

    with jax.enable_x64():
        p = rooted_boundary.initialize(**config)

        def scale(n):
            return net.Scale(np.zeros(n), np.ones(n))

        norm = net.Norm(scale(13), scale(()), scale(11))
        initial = jax.device_put((p, norm))
        proc = psutil.Process()
        failed = tmp_path / "failed"
        with pytest.raises(ValueError, match="synthetic abandoned step"):
            rooted_span.train(
                args(failed), proc, record(), Dataset(roster, True), initial, schedule, (perf_counter(), process_time())
            )
        failure = json.loads((failed / "failure.json").read_bytes())
        assert failure["last_saved"] == 2 and failure["step"] == 3 and not (failed / "complete.json").exists()
        resumed, complete = tmp_path / "resumed", tmp_path / "complete"
        rooted_span.train(
            args(resumed, failed), proc, record(), Dataset(roster), initial, schedule, (perf_counter(), process_time())
        )
        rooted_span.train(
            args(complete), proc, record(), Dataset(roster), initial, schedule, (perf_counter(), process_time())
        )
        a = rooted_span.assess.provenance(resumed, None, roster)
        b = rooted_span.assess.provenance(complete, None, roster)
        assert a["step"] == b["step"] == 4
        pa, na, _ = rooted_boundary.load_fit(resumed)
        pb, nb, _ = rooted_boundary.load_fit(complete)
        jax.tree.map(np.testing.assert_array_equal, (pa, na), (pb, nb))
        backend = rooted_assess.Rooted(resumed, a)
        jax.tree.map(np.testing.assert_array_equal, (backend.p, backend.norm), (pa, na))
        manifest = json.loads((complete / "run.json").read_bytes())
        assert (
            set(manifest["builds"]) == {str(rooted_span.BLOCK), str(rooted_span.LONG)} and len(manifest["history"]) == 4
        )
