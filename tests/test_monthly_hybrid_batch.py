from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from research.monthly_coarse_graining import hybrid_batch as study
from research.monthly_coarse_graining.compact_run import compile_checked, execute


class Encoded(NamedTuple):
    end_clock: object
    forcing: object


class Daily(NamedTuple):
    obs: object


class Model:
    @staticmethod
    def scan(site, initial, params, year, p, norm, *, remat):
        checkify.check(site > 0, "synthetic negative site")

        def step(state, f):
            end = state + f * params * site * p
            return end, Daily(jnp.array([end[0], end[1], end[2], end[3], end[0] / 2, end[1] / 3]))

        return jax.lax.scan(step, initial, year.forcing)


class Budget:
    def __init__(self):
        self.builds = 0

    def compile(self, fn, *args):
        self.builds += 1
        return compile_checked(fn, *args)

    def call(self, fn, *args):
        return execute(fn, *args)

    def check(self, **kwargs):
        pass

    def peak(self):
        return 0.0


def case(site, forcing, params, years=1):
    weather = Encoded(jnp.arange(years * 365).reshape(years, 365), jnp.full((years, 365), forcing))
    return jnp.asarray(site, dtype=float), jnp.full(4, site), jnp.asarray(params, dtype=float), weather


def test_batch_matrix_matches_loop_and_preserves_site_independence():
    budget = Budget()
    rows = [case(1, 1, [2, 0.1, 0.3, 5], 2), case(2, 3, [3, 0.2, 0.4, 9], 2)]
    batch = study.Batch(Model, rows, jnp.array(2.0), None, [1963, 1964], budget)
    q0 = np.ones((2, 4))
    a, loop = batch.evaluate(q0, "loop")
    b, vect = batch.evaluate(q0, "vmap")
    assert len(loop["builds"]) == len(vect["builds"]) == 1 and budget.builds == 2
    assert all(study.match(x, y)["status"] == "ok" for x, y in zip(a, b, strict=True))
    assert a[0].estimate.shape == (2, 12, 7) and a[0].jacobian_multiplier.shape == (2, 12, 7, 4)
    # The second December stock retains both years, and its physical
    # derivative is independent of its own baseline multiplier.
    np.testing.assert_allclose(a[0].jacobian_physical[-1, -1, 2, 2], 2 * 730)
    change = q0.copy()
    change[0, 0] = 1.01
    c, timings = batch.evaluate(change, "vmap")
    assert not timings["builds"] and budget.builds == 2
    assert study.match(c[1], b[1])["estimate"]["exact"]
    assert np.any(c[0].estimate != b[0].estimate)


def test_batch_preserves_source_check_failure_and_loop_survivor():
    rows = [case(1, 1, [2, 0.1, 0.3, 5]), case(-1, 1, [3, 0.2, 0.4, 9])]
    batch = study.Batch(Model, rows, jnp.array(2.0), None, [1963], Budget())
    q = np.ones((2, 4))
    a, loop = batch.evaluate(q, "loop")
    assert loop["successful"] == 1 and a[1] is None and "synthetic negative site" in loop["failures"]["1"]
    b, vect = batch.evaluate(q, "vmap")
    assert vect["successful"] == 0 and b == [None, None] and "synthetic negative site" in vect["failures"]["batch"]
    with pytest.raises(ValueError, match="physical parameter"):
        batch.evaluate(np.array([[1, 1, 1, 1], [1, 1, 3, 1]]), "loop")
