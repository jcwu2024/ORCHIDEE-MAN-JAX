import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import compact_sensitivity as probe


def test_physical_summary_does_not_sum_stocks():
    obs = jnp.arange(18.0).reshape(3, 6)
    values = jax.jit(probe.features)(obs)
    np.testing.assert_allclose(values, [6.0, 7.0, 14.0, 15.0, 10.0, 11.0])


def test_local_steps_and_events_do_not_hide_a_single_failed_derivative():
    weights = np.arange(24.0).reshape(4, 6)

    def run(q):
        active = np.zeros((101, 14), dtype=int)
        active[55, 2] = q[0] > 1.0
        active[57, 0] = q[2] < 1.0
        return q @ weights, active

    q = np.ones(4)
    fd, events = probe.differences(run, q, run(q), [1.0e-4, 1.0e-6])
    assert events[0]["events"][1]["roots"] == 1 and events[0]["events"][1]["first_changed_day"] == 56
    assert events[2]["events"][0]["zero_gpp"] == 1
    reverse = weights @ probe.SCALE
    report = probe.assess(weights, reverse, fd)
    assert report["reverse_ok"] and report["fd_each_entry_any_step"]
    fd[:, 2, 3] += 1
    report = probe.assess(weights, reverse + 1, fd)
    assert not report["reverse_ok"] and not report["fd_each_entry_any_step"]
    assert report["fd_misses"] == [1, 1]
    fd[1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        probe.assess(weights, reverse, fd)
