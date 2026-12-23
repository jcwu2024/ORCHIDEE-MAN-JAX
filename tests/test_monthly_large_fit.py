"""Exercise real checked JAX gradients, checkpoint handoff and restart with a small deterministic loss."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import large_checkpoint as archive
from research.monthly_coarse_graining import large_fit as fit


class Set:
    roster = {"A": {"last": 1966, "groups": {"base": 1}}, "B": {"last": 1995, "groups": {"base": 1, "extra": 2}}}

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def sample(self, site, arm):
        if self.calls == self.fail_after:
            raise IOError("interrupted")
        self.calls += 1
        n = (self.roster[site]["last"] - 1960) * 365
        value = 1 + fit.data.arms(self.roster[site]).index(arm)
        return SimpleNamespace(obs=range(n), item=lambda kind: (np.array([value], np.float64),))


def config(tmp_path, which, stage):
    directory = tmp_path / (stage + "-" + which)
    directory.mkdir()
    args = SimpleNamespace(output=directory, model="m48", cohort="P1", stage=stage, resume=None, resume_pin=None)
    row = dict(
        cohort=args.cohort,
        stage=stage,
        model=args.model,
        previous="p",
        parameters=2,
        contract={"test": True},
        source={},
        runtime={},
        admission={},
        norm=[1.0],
        release="teacher",
        prepare="prepare",
    )
    return args, row


def initialize(model, seed):
    return {"weights": jnp.array([1.0, -2.0], dtype=jnp.float64)}


def fake_objective(kind):
    def calculation(p, norm, values):
        loss = jnp.mean((p["weights"] * norm - values) ** 2)
        count = 10 if kind == "conditional" else 15
        return loss, (jnp.repeat(loss, count), jnp.zeros(2 if kind == "conditional" else 9))

    return calculation


def check_file(path, digest, stamp):
    record, actual = fit.store.sealed(path, digest)
    assert actual == digest and stamp == record["signature"]


@pytest.mark.parametrize("stage", ["conditional", "joint"])
def test_real_adam_and_interrupted_continuation_are_equivalent(tmp_path, monkeypatch, stage):
    monkeypatch.setattr(fit.large_check, "objective", fake_objective)
    monkeypatch.setattr(archive.large_boundary, "initialize", initialize)
    with jax.enable_x64():
        p = initialize("m48", 43)
        norm = jnp.ones(1)
        reference, row = config(tmp_path, "01", stage)
        fit.train(reference, row, Set(), p, norm)
        steps = len(Set.roster) * fit.plan.PASSES[stage]
        assert row["completed"] == steps and set(row["builds"]) == {"2190", "12775"}
        assert row["trained_years"] == 41 * fit.plan.PASSES[stage]
        check_file(reference.output / archive.name(steps), row["last"]["digest"], archive.fingerprint(row["binding"]))
        attempt, before = config(tmp_path, "02", stage)
        with pytest.raises(IOError, match="interrupted"):
            fit.train(attempt, before, Set(5), p, norm)
        assert before["completed"] == 4 and before["active"]["step"] == 6
        retry, after = config(tmp_path, "03", stage)
        retry.resume = attempt.output
        retry.resume_pin = before["last"]["digest"]
        fit.train(retry, after, Set(), p, norm)
        assert after["resumed"]["step"] == 4 and after["completed"] == steps
        for k in ("network", "adam"):
            a = fit.data.pkg.read_npz(reference.output / archive.name(steps) / (k + ".npz"), row["last"][k])
            b = fit.data.pkg.read_npz(retry.output / archive.name(steps) / (k + ".npz"), after["last"][k])
            assert set(a) == set(b)
            for name in a:
                np.testing.assert_array_equal(a[name], b[name])
        with pytest.raises(ValueError, match="checkpoint identity"):
            archive.load(retry.output, after["last"]["digest"], "wrong", steps, "m48", norm)
        with (retry.output / "history.jsonl").open("a") as f:
            print("{}", file=f)
        with pytest.raises(ValueError, match="history digest"):
            archive.history(retry.output, steps, after["last"]["history"])


def test_binding_rejects_changed_learning_rate_or_schedule(tmp_path):
    _, r = config(tmp_path, "01", "joint")
    r.update(schedule={"count": 3}, rate=0.00025)
    digest = archive.fingerprint(fit.binding(r))
    for changed in (dict(r, rate=0.002), dict(r, schedule={"count": 2}), dict(r, previous="x")):
        assert archive.fingerprint(fit.binding(changed)) != digest


def test_uncommitted_checkpoint_not_visible(tmp_path):
    (tmp_path / "step-00010").mkdir()
    assert not archive.published(tmp_path)
    with pytest.raises(ValueError):
        archive.name(-1)
