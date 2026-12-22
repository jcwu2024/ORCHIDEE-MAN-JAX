"""Small columns exercise the same B28 scan, reinjection of checks, AD and projection."""

from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_runtime_core as core


def test_finite_steps_do_not_change_timing_case():
    sides = list(core.direction_table())
    assert len(sides) == 16
    assert {tuple((a, h, s)) for a, h, s, q in sides} == {
        (a, h, s) for a in range(4) for h in [1e-6, 1e-2] for s in [-1, 1]
    }
    for axis, step, sign, q in sides:
        np.testing.assert_array_equal(q, np.ones(4) + np.eye(4)[axis] * step * sign)
    assert core.sha(core.PLAN) == core.PLAN_SHA


def test_independent_observation_and_projection():
    import jax

    with jax.enable_x64(True):
        x = np.random.default_rng(53).normal(size=(core.long.DAYS, 6))
        raw = core.observation(x)
        assert raw.shape == (1248,)
        np.testing.assert_allclose(raw, core.daily_inverse.observe(x), rtol=0, atol=1e-13)
        scale, c = core.projection(x)
        np.testing.assert_allclose(c * scale, np.linspace(0.5, 1.5, 1248) / 1248)
        x[:, 2:4] = 0
        assert np.all(core.projection(x)[0].reshape(-1, 26)[:, 24:] == 0.25)
        with pytest.raises((AssertionError, ValueError, RuntimeError)):
            core.observation(x[:-1])


class Tiny(NamedTuple):
    obs: object


def test_checkpointed_columns_retain_the_full_parameter_carry():
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from research.monthly_coarse_graining.compact_run import compile_checked, execute

    def step(site, state, params, block, weights, norm, trace):
        # Both the weather transformation and the inherited state are needed after year 1.
        direction = jnp.arange(1.0, 5.0)
        gain = jnp.vdot(params, direction)
        y = block.sum() * weights / norm * site
        new = state * 2.0 + gain * y
        checkify.check(jnp.min(block) > 0, "missing weather")
        rec = Tiny(jnp.full((365, 6), new))
        return new, rec, jnp.ones(365, dtype=int) if trace else None

    with jax.enable_x64(True):
        f = core.functions(step, lambda p, x: x * p)
        p = np.array([2.0, 3.0, 4.0, 5.0])
        q = np.ones(4)
        x = np.full(730, 1.0 / 365)
        args = (np.float64(1.0), np.float64(1.0), p, x, np.float64(6.0), np.float64(3.0))
        c = np.linspace(0.01, 0.4, 52)
        ref = np.repeat([12 + 2 * 40, 24 + 6 * 40], 365)
        for kind in ("forward", "jvp", "vjp"):
            prefix = (q, c) if kind == "vjp" else (q,)
            exe, _ = compile_checked(f[kind], *prefix, *args)
            result, _ = execute(exe, *prefix, *args)
            if kind == "forward":
                end, record, active = result
                np.testing.assert_allclose(record.obs[:, 0], ref)
                np.testing.assert_allclose(end, ref[-1])
                np.testing.assert_array_equal(active, 1)
                expected = core.observation(np.asarray(record.obs))
            elif kind == "jvp":
                z, jac = map(np.asarray, result)
                np.testing.assert_allclose(z, np.broadcast_to(expected, (4, 52)))
                column = core.observation(np.broadcast_to(np.repeat([2.0, 6.0], 365)[:, None], (730, 6)))
                np.testing.assert_allclose(jac, column[:, None] * p * np.arange(1.0, 5.0))
            else:
                value, g = result
                np.testing.assert_allclose(value, c @ expected)
                np.testing.assert_allclose(g, c @ jac)
            bad = list(args)
            bad[3] = x.copy()
            bad[3][400] = -1.0
            with pytest.raises(checkify.JaxRuntimeError, match="missing weather"):
                execute(exe, *prefix, *bad)


def test_threshold_and_discrete_integrity():
    a = dict(a=np.array([1.0, 2.0]), b=np.array([2], dtype=int))
    assert core.compare_fields(a, a) == 0.0
    with pytest.raises(AssertionError):
        core.compare_fields(dict(a, b=a["b"] - 1), a)
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        core.compare_fields(dict(a, a=a["a"] + 1.0e-5), a)
    c = np.linspace(1, 2, core.NOBS)
    jac = np.arange(4 * core.NOBS, dtype=float).reshape((-1, 4))
    g = c @ jac
    assert core.verify_duality(jac, c, g)["passed"]
    assert not core.verify_duality(jac, c, g + 1.0)["passed"]
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        core.verify_duality(jac, c, g * np.nan)


def test_registered_cost_samples_use_one_cotangent_and_sixteen_unique_sides():
    from research.monthly_coarse_graining import bridge_runtime as run

    q = np.ones(4)
    z = np.arange(core.NOBS).astype(float)
    j = np.ones((len(z), 4))
    c = np.linspace(1.0, 2.0, len(z))
    assert run.phase_inputs("vjp", q, c, ("forcing",))[1] is c
    assert run.phase_inputs("jvp", q, c, ("forcing",))[1] == "forcing"
    assert [fields["hot"] for _, _, fields in run.sequence("forward")] == [False, True, True]
    assert len({name for name, _, fields in run.sequence("delta")}) == 16
    for kind, outputs in (("vjp", (c @ z, c @ j)), ("jvp", (np.broadcast_to(z, (4, len(z))), j))):
        result, detail = run.sample(kind, outputs, None, None, "physics", q, z, c)
        assert detail["primal_ok"] and detail["primal_abs"] == 0
        np.testing.assert_array_equal(result["q"], q)
        _, detail = run.sample(kind, outputs, None, None, "physics", q, z + 1, c)
        assert not detail["primal_ok"]
    with pytest.raises(FloatingPointError):
        run.sample("vjp", (c @ z, np.full(4, np.nan)), None, None, "physics", q, z, c)


def test_b28_no_missing_source_modules():
    from research.monthly_coarse_graining import bridge_runtime as run

    assert set(run.sources()).issuperset({"compact_model", "rooted_model", "bridge_runtime_core", "checked_fit"})
    assert run.location(run.ROOT, "physics", "forward").parts[-3:] == ("runtime48", "physics", "forward")
    with pytest.raises(ValueError):
        run.location(run.ROOT, "another", "forward")
