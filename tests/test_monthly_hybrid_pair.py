"""Lightweight matched-objective checks for the independent live cost comparison."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining.hybrid_pair import finite_check, protocol, tasks, verify_point


def simulate(p, q, norm, data):
    def transition(state, row):
        next_state = jnp.tanh(q @ row + state)
        return next_state, jnp.stack([next_state, q[0] * next_state])

    return jax.lax.scan(transition, 0.0, data)


@pytest.mark.parametrize("packet", [True, False])
def test_all_directions_survive_output_selection(packet):
    with jax.enable_x64():
        x = np.arange(20).reshape(5, 4) / 20
        args = (None, jnp.ones(4), None, x, np.zeros((5, 2)), np.array([1.0, 2.0]))
        f, r, t = [jax.jit(fn) for fn in tasks(simulate, packet)]
        base = f(*args)
        assert (base[1][0] is not None) == packet
        reverse = r(*args)
        assert reverse[0] == base[0]
        np.testing.assert_allclose(base[1][1], reverse[1][1], atol=1e-15)
        d = np.array([t(*args, v)[2] for v in np.eye(4)])
        np.testing.assert_allclose(reverse[2], d, rtol=1e-10)
        checks = finite_check(f, args, d)
        assert checks[1]["relative_vector_gap"] < 1e-9
        if not packet:
            assert verify_point(reverse, np.asarray(base[1][1]), None)["obs_max"] < 1e-15
            with pytest.raises(AssertionError):
                verify_point(reverse, np.asarray(base[1][1]) + 0.1, None)


def test_pair_includes_history_but_not_the_learned_endpoints():
    meta = dict.fromkeys(
        (
            "site",
            "year",
            "days",
            "clock",
            "checkpoint",
            "forcing_sha",
            "deck_sha256",
            "physics",
            "parameters",
            "arjv",
            "vcmax_scale",
            "scripts",
        ),
        "same",
    )
    assert protocol(meta) == protocol(dict(meta, name="control", daily="different"))
    assert protocol(meta) != protocol(dict(meta, checkpoint="another"))
    assert protocol(meta) != protocol(dict(meta, arjv=1.0))
