"""Forecast without targets and reuse the D9 independent carbon gates and diagnostic readback."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from . import compact_run, large_speed
from . import forge_method as model
from . import large_eval_core as core


def continuous(case, p, norm, *, signed, roll=model.rollout):
    """Annual scans bound memory use. No teacher state or annual restart enters this graph."""
    n = len(case.days.end_clock)
    years = n // 365
    blocks = jax.tree.map(lambda x: x.reshape((years, 365, *x.shape[1:])), case.days)

    def run(previous, days, *, cold=False):
        state, (daily, pred) = roll(
            p, norm, case.site, previous, case.params, case.seed, days, cold=cold, signed=signed, remat=False
        )
        return state, (daily, pred.end)

    state, records = run(case.column, jax.tree.map(lambda x: x[0], blocks), cold=True)
    if years > 1:
        state, suffix = jax.lax.scan(run, state, jax.tree.map(lambda x: x[1:], blocks))
        records = jax.tree.map(lambda a, b: jnp.concatenate((a, b.reshape((-1, *b.shape[2:])))), records, suffix)
    daily, boundary = records
    large_speed._check_trajectory(case, state, daily)
    valid = jnp.all(jnp.stack([jnp.isfinite(x).reshape((n, -1)).all(axis=1) for x in boundary]), axis=0)
    valid = valid & jnp.all(boundary.qsurf >= 0, axis=1)
    bad = jnp.min(jnp.where(valid, case.days.end_clock[-1] + 48, case.days.end_clock))
    checkify.check(jnp.all(valid), "invalid predicted boundary at {clock}", clock=bad)
    return state, daily, boundary


class Runner(core.Runner):
    """Inject the candidate executable into the existing D9 runner, preserving its acceptance logic."""

    def __init__(self, p, norm, *, forecast=continuous):
        super().__init__(p, norm)
        self.fn = forecast

    def forecast(self, case, *, signed):
        key = core._admit(case), bool(signed)
        build = None
        if key not in self._compiled:
            args = (jax.device_put(case), *self._weights)
            exe, build = compact_run.compile_checked(partial(self.fn, signed=bool(signed)), *args)
            self._compiled[key] = exe, build, core._signature(args)
            del args
        record, obs, fields = super().forecast(case, signed=signed)
        if build is not None:
            record.update(build=build, build_reused=False)
            record["wall_s"] += sum(build[k]["wall_s"] for k in ("lower", "compile"))
            record["cpu_s"] += sum(build[k]["cpu_s"] for k in ("lower", "compile"))
        return record, obs, fields
