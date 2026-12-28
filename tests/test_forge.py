"""No teacher files or long scans are required for these D10 checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_plan
from research.monthly_coarse_graining import forge_bench as bench
from research.monthly_coarse_graining import forge_method as method
from research.monthly_coarse_graining import forge_pool as pool
from research.monthly_coarse_graining import forge_steps as steps


def test_fixed_phase_population_and_real_tail():
    fixed = pool.pool()
    assert len(fixed) == 363 and set(fixed) <= set(atlas_plan.TRAIN)
    assert set(fixed).isdisjoint(atlas_plan.DEV)
    for i, phase in enumerate(("P", "J", "F")):
        seed, bs = pool.groups(phase)
        assert seed == 20261228 + 1000 * i and (seed, bs) == pool.groups(phase)
        years, segment, accumulate, b, _ = pool.STAGES[phase]
        assert all(len(group) == b for group in bs[:-1])
        assert len(bs[-1]) == len(fixed) % b
        assert sorted(sum(bs, [])) == sorted(fixed)
        assert (years * 365) % (segment * accumulate) == 0
        assert pool.groups(phase, 1)[1] != bs
    with pytest.raises(ValueError):
        pool.groups("P", -1)


def test_no_false_restart_or_ignored_carry():
    for stage in pool.STAGES:
        for start, carry in ((365, None), (0, object())):
            with pytest.raises(ValueError, match="carry"):
                steps.window([object()], stage, start, 365, carry)


def test_architecture_identical_start_extra_capacity_and_causal_rows():
    p = method.initialize("m96")
    q = method.initialize("intraday")
    block = q.pop("intraday")
    jax.tree.map(np.testing.assert_array_equal, p, q)
    assert sum(x.size for x in jax.tree.leaves(p)) == 78312
    assert sum(x.size for x in block) == 2304
    x = jnp.asarray(np.random.default_rng(12).normal(size=(2, 48, 24)))
    np.testing.assert_array_equal(method.residual(x, block), x)
    active = (block[0], jnp.eye(24))
    y = method.residual(x, active)
    assert not np.allclose(x, y)
    np.testing.assert_array_equal(method.residual(x.at[:, 22:].set(0), active)[:, :22], y[:, :22])
    grad = jax.grad(lambda w: method.residual(x, w).sum())(block)
    assert np.any(grad[1]) and not np.any(grad[0])


def test_average_before_clipping_and_reject_bad_gradients():
    p = {"a": jnp.array([0.2, -0.4])}
    o = steps.optimizer("P").init(p)
    one = steps.commit_update("P", p, o, {"a": jnp.array([3.0, -4.0])}, 1)
    two = steps.commit_update("P", p, o, {"a": jnp.array([6.0, -8.0])}, 2)
    jax.tree.map(np.testing.assert_array_equal, one, two)
    assert float(one[2]) == 5.0
    with pytest.raises(FloatingPointError):
        steps.commit_update("P", p, o, {"a": jnp.array([jnp.inf, 0.0])}, 1)
    with pytest.raises(ValueError):
        steps.commit_update("P", p, o, p, 0)


def test_cross_device_numeric_gate():
    ref = dict(grad_0=np.array([0.2]), carry_0=np.array([1], dtype=np.int32))
    assert bench.compare(ref, ref)["pass_1e8"]
    assert not bench.compare(ref, dict(ref, grad_0=np.array([0.2001])))["pass_1e8"]
    assert not bench.compare(ref, dict(ref, carry_0=np.array([2], dtype=np.int32)))["pass_1e8"]
    with pytest.raises(ValueError):
        bench.compare(ref, dict(ref, grad_0=np.array([np.nan])))
