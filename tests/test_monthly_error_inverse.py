"""Supplemental objectives use the frozen winner, matched targets and all failures."""

from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import error_inverse as e


def test_physical_reference_keeps_first_two_available_before_examining_outcomes():
    rows = [dict(site=str(i), status="admitted" if i % 2 else "failed") for i in range(8)]
    roster = dict(group="test", prefix=None, rows=rows)
    assert e.selected_sites(roster, "physical") == ["1", "3"]
    assert e.selected_sites(roster, "prior") == e.selected_sites(roster, "metric") == ["1", "3", "5", "7"]
    with pytest.raises(ValueError, match="supplemental scope"):
        e.selected_sites(dict(roster, group="validation"), "metric")


def test_fixed_three_year_projection_never_sees_holdout():
    with jax.enable_x64():
        truth = np.arange(2190 * 6, dtype=float).reshape(-1, 6) * 1.0e-3
        for arm in e.inv.HOLDOUTS:
            a = e.targets(truth, arm, 1.0)
            changed = truth.copy()
            changed[1095:] = -1.0e12
            b = e.targets(changed, arm, 1.0)
            for v, w in zip(a, b, strict=True):
                np.testing.assert_array_equal(v, w)
            seed, clean, sigma, y = a
            assert seed == e.SEED + e.inv.HOLDOUTS.index(arm)
            assert clean.shape == sigma.shape == y.shape == (78,)
            np.testing.assert_array_equal(y, clean + np.random.default_rng(seed).normal(size=78) * sigma)
            assert np.all(e.targets(truth, arm, 0.0)[-1] == clean)


def test_missing_error_weights_block_test_access(monkeypatch):
    groups = []

    def roster(folder, group):
        groups.append(group)
        return dict(group=group)

    chosen = dict(backend="daily", fit=dict(step=42), physics="example")
    monkeypatch.setattr(e.metric, "selected", lambda freeze: ("winner", chosen, "frozen"))
    monkeypatch.setattr(e.data, "roster", roster)
    monkeypatch.setattr(e.assess, "provenance", lambda *a: chosen["fit"])
    monkeypatch.setattr(e.assess, "fingerprint", lambda *a: chosen)

    def refuse(*a):
        raise ValueError("unverified weights")

    monkeypatch.setattr(e.metric, "load", refuse)
    with pytest.raises(ValueError, match="unverified weights"):
        e.authority(NS(freeze=None, fit=None, panel=None, metric=None), "example")
    assert groups == ["train"]


def test_unknown_estimator_backend_rejected():
    with pytest.raises(ValueError, match="unregistered model"):
        e.backend_class("dry_limit")
