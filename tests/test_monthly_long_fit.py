"""The cut is on boundary sensitivities only, never on values or local gradients."""

from types import SimpleNamespace as NS
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_reduced, long_fit


class Days(NamedTuple):
    end_clock: object


class Balance(NamedTuple):
    balance: object


class Daily(NamedTuple):
    obs: object
    carbon: object


def test_blocked_scan_never_resets_and_stop_is_only_between_blocks(monkeypatch):
    def scan(site, state, params, enc, p, norm, *, trace, remat):
        assert trace and remat

        def one(old, x):
            now = old + p * x
            return now, now

        end, obs = jax.lax.scan(one, state, enc)
        return end, (Daily(obs, Balance(obs * 0)), obs * 3, None)

    monkeypatch.setattr(daily_reduced, "scan", scan)
    monkeypatch.setattr(daily_reduced, "begin", lambda p, col: p * col)
    monkeypatch.setattr(daily_reduced, "encode", lambda p, n, d: d.end_clock)

    def run(p, cut):
        return long_fit.trajectory(p, None, None, 10.0, None, Days(jnp.arange(1.0, 7.0)), cut=cut, block=2)

    with jax.enable_x64():
        full = run(1.0, False)
        limited = run(1.0, True)
        jax.tree.map(np.testing.assert_array_equal, full, limited)
        np.testing.assert_array_equal(full[1][0], [11, 13, 16, 20, 25, 31])
        np.testing.assert_array_equal(full[1][2], full[1][0] * 3)

        def rows(p, cut):
            return run(p, cut)[1][0]

        np.testing.assert_array_equal(jax.jacrev(rows)(1.0, False), full[1][0])
        np.testing.assert_array_equal(jax.jacrev(rows)(1.0, True), [11, 13, 3, 7, 5, 11])


def test_incomplete_time_block_and_unadmitted_examples_rejected():
    with pytest.raises(ValueError, match="incomplete time block"):
        long_fit.trajectory(None, None, None, None, None, Days(np.ones(3)), cut=True, block=2)
    with pytest.raises(ValueError, match="not a long training arm"):
        long_fit.example(None, None, None, "mixed")
    with pytest.raises(ValueError, match="time comparison subset"):
        long_fit.case_input(None, dict(site="083.0-113.0"), None, long_fit.BLOCK)
    with pytest.raises(ValueError, match="time comparison subset"):
        long_fit.case_input(None, dict(site="021.0-111.0"), None, 25 * 365)


def test_modes_share_sampling_order():
    ds = NS(rows=dict.fromkeys(long_fit.long_labels.SITES))
    tasks = list(long_fit.trainer.steps(ds, 8, 17, 1))
    assert len(tasks) == 120
    for epoch in range(1, 9):
        assert sorted(key for e, keys in tasks if e == epoch for key in keys) == sorted(
            (site, arm) for site in ds.rows for arm in long_fit.fit.FIT_ARMS
        )
    assert long_fit.YEARS == dict(span6=6, cut24=24, span24=24)
