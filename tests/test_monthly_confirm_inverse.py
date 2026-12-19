"""Synthetic checks for the held-block confirmation with no production inputs."""

import json
from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import confirm_inverse as confirm
from research.monthly_coarse_graining import confirm_protocol as design


def test_perturbations_use_unique_streams_and_ignore_later_observations():
    with jax.enable_x64():
        truth = np.full((2190, 6), 3.0)
        first = design.trial(0)
        second = design.trial(1)
        seed, clean, sigma, noisy = confirm.targets(truth, first, "mix1", 1)
        assert seed == first["seeds"]["mix1"] and len(clean) == 78
        np.testing.assert_array_equal(confirm.targets(truth, first, "mix1", 0)[-1], clean)
        assert not np.array_equal(noisy, confirm.targets(truth, second, "mix1", 1)[-1])
        assert not np.array_equal(noisy, confirm.targets(truth, first, "mix2", 1)[-1])
        np.testing.assert_allclose((noisy - clean) / sigma, np.random.default_rng(seed).normal(size=78))
        truth[1095:] = np.nan
        np.testing.assert_array_equal(noisy, confirm.targets(truth, first, "mix1", 1)[-1])


def test_objective_and_bounds_are_not_switched_on_truth():
    A = np.tile(np.eye(4), (20, 1))[:78]
    truth = np.asarray(design.trial(0)["multipliers"]["mix4"])

    def model(q):
        return (A @ q, A), dict(cpu_s=0.0, wall_s=0.0)

    unweighted = confirm.estimate(model, A @ truth, np.ones(78), "main", None)
    np.testing.assert_allclose(unweighted["q"], truth, atol=1.0e-8, rtol=0.0)
    weighted = confirm.estimate(model, A @ truth, np.ones(78), "metric", np.eye(78))
    prior = confirm.metric.PRIOR
    expected = 1 + (truth - 1) * A.sum(0) / (A.sum(0) + 1 / prior**2)
    np.testing.assert_allclose(weighted["q"], expected, atol=1.0e-8, rtol=0.0)
    assert max(weighted["executions"], unweighted["executions"]) <= 40
    null = confirm.estimate(model, A @ np.ones(4), np.ones(78), "metric", np.eye(78))
    np.testing.assert_array_equal(null["q"], 1.0)
    with pytest.raises(ValueError, match="does not take"):
        confirm.estimate(model, A @ truth, np.ones(78), "main", np.eye(78))


def test_replay_uses_returned_clock_and_parameters(monkeypatch):
    q = np.array([1.0, 0.9, 1.04, 0.95])
    case = NS(params=np.array([68.0, 0.005, 0.3, 14.0]), state=None, days=NS(end_clock=np.arange(1, 4) * 48))
    fields = dict(obs=np.zeros((3, 6)), clock=case.days.end_clock.copy())
    values = case.params * q
    monkeypatch.setattr(confirm, "execute", lambda *args: ((0, fields, values), dict(cpu_s=0.2)))
    monkeypatch.setattr(confirm, "flatten", lambda daily: daily)
    monkeypatch.setattr(confirm, "audit", lambda *a: dict(closure={"live_gC": 0.0}))
    replay, t, closure = confirm.checked_replay(None, q, (), case)
    assert t["cpu_s"] == 0.2 and closure["live_gC"] == 0.0
    np.testing.assert_array_equal(replay["physical_parameters"], values)
    fields["clock"][0] += 1
    with pytest.raises(AssertionError):
        confirm.checked_replay(None, q, (), case)
    fields["clock"][0] -= 1
    values[0] += 1.0
    with pytest.raises(AssertionError):
        confirm.checked_replay(None, q, (), case)


def test_checkpoint_rejects_changed_physical_outputs_and_incomplete_order(tmp_path):
    site = tmp_path / "s"
    site.mkdir()
    receipt = site / "base-noise0.npz"
    np.savez(receipt, q=np.ones(4))
    tag = "base-noise0"
    info = dict(status="ok", archive=confirm.sha(receipt.read_bytes()))
    contract = dict(sites=["s"], tags=[tag, "base-noise1"])
    rec = dict(physics="physical", runtime="same", contract=contract)

    def save(name):
        (tmp_path / "run.json").write_text(
            json.dumps(dict(**rec, sites={"s": dict(results={name: info})}, peak_mib=5, cpu_s=7, wall_s=8))
        )

    save("base-noise1")
    with pytest.raises(ValueError, match="order"):
        confirm.restore(tmp_path, dict(rec))
    save(tag)
    restored = dict(rec)
    confirm.restore(tmp_path, restored)
    assert restored["prior_cpu_s"] == 7 and restored["peak_mib"] == 5
    receipt.write_bytes(b"changed")
    with pytest.raises(ValueError, match="replay changed"):
        confirm.restore(tmp_path, dict(rec))
