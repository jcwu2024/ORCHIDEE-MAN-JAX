"""The two uses of yesterday's roots are independent diagnostic interventions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_root_probe as probe
from research.monthly_coarse_graining import root_replay, rooted_boundary


def vector(i):
    x = np.zeros(11)
    x[i] = 1.0
    return x


def test_annual_reset_and_previous_day_are_distinct_from_today():
    r0, first, second = map(vector, [1, 2, 3])
    roots = np.tile(first, (370, 1))
    roots[81:] = second
    years = np.arange(370) % 365 == 0
    y = probe.previous(roots, r0, years)
    np.testing.assert_array_equal(y[[0, 365]], [r0, r0])
    np.testing.assert_array_equal(y[[1, 81, 82, 366]], [first, first, second, second])
    years[5] = True
    with pytest.raises(AssertionError):
        probe.previous(roots, r0, years)
    with pytest.raises(ValueError, match="shape"):
        probe.previous(roots[:, :10], r0, years)


@pytest.mark.parametrize(
    "mode,neural,physical",
    [("free", False, False), ("network", True, False), ("uptake", False, True), ("both", True, True)],
)
def test_uses_and_shifts_checked_against_untouched_previous(mode, neural, physical):
    a, b = vector(3), vector(4)
    initial = (a + b) / 2
    own = initial
    truth = b
    for opening in (False, True):
        n, p = jax.jit(probe.select)(own, truth, initial, opening, probe.flags(mode))
        np.testing.assert_array_equal(n, initial if opening else truth if neural else own)
        np.testing.assert_array_equal(p, initial if opening else truth if physical else own)
    years = np.arange(12) % 365 == 0
    ground = probe.previous(np.tile(b, (12, 1)), initial, years)
    roots = np.tile(initial, (12, 1))
    if physical:
        roots[1:] = b
    carried = probe.previous(roots, initial, years)
    n, p = (ground if sel else carried for sel in (neural, physical))
    result = probe.check_used(roots, ground, initial, years, mode, n, p)
    assert result["year_openings"] == 1 and result["different_days"] == int(np.any(n != p, axis=1).sum())
    tampered = n.copy()
    tampered[0] = a
    with pytest.raises(AssertionError):
        probe.check_used(roots, ground, initial, years, mode, tampered, p)


def test_hold_when_all_dry_then_support_can_only_be_lost():
    a, b = vector(3), vector(4)
    initial = (a + b) / 2
    wet = -np.ones((48, 11))
    wet[9, 3] = 1.0
    wet[10:, 4] = 1.0
    amt = np.full_like(wet, 0.4)
    end, h, g, _, profile = rooted_boundary.uptake(jnp.asarray(initial), jnp.asarray(wet), jnp.asarray(amt))
    restart = root_replay.day(initial, profile)
    for got, ref in zip((end, h, g), restart, strict=True):
        np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(end, a)
    np.testing.assert_array_equal(np.flatnonzero(h), [9])
    # Only a new physical opening could make layer 4 reappear after this day.
    observations = np.stack([a, b])
    with pytest.raises(ValueError, match="regained"):
        probe.check_used(
            observations,
            observations,
            initial,
            np.array([True, False]),
            "free",
            np.stack([initial, a]),
            np.stack([initial, a]),
        )


def test_free_checks_all_times_interventions_share_day_one_and_discrete_gates():
    v = dict(humrel=np.zeros((probe.trace.DAYS, 2)), active=np.zeros((probe.trace.DAYS, 2), dtype=bool))
    v["column.roots"] = vector(3)
    other = {k: a.copy() for k, a in v.items()}
    assert probe.compare(v, other, True)["max_abs"] == 0
    other["column.roots"] = vector(4)
    other["humrel"][33, 0] = 1.0
    assert probe.compare(v, other, False)["max_abs"] == 0
    with pytest.raises(AssertionError):
        probe.compare(v, other, True)
    other["humrel"][0, 0] = 1.0e-13
    with pytest.raises(AssertionError):
        probe.compare(v, other, False)
    with pytest.raises(ValueError):
        probe.flags("future")
