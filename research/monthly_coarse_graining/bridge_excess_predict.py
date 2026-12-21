"""B7c：自主比湿通道的严格与有符号预测入口。"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import bridge_excess_live as live
from . import compact_package as package
from . import daily_boundary, daily_reduced, daily_run, rooted_model, signed_audit
from .compact_run import compile_checked, execute
from .delivery_capture import verify

SEGMENT = 1095


def strict_block(site, initial, params, days, p, norm, parameters, enabled):
    """原严格日推进，仅替换步末比湿，段间延续完整状态。"""
    encoded = rooted_model.encode(p, norm, days)
    weather = daily_boundary.atmosphere(days)
    if params.shape != (4,) or encoded.end_clock.ndim != 1 or not encoded.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )

    def step(old, inputs):
        day, w = inputs
        state = daily_reduced.opening(site, old, day)
        roots = jnp.where(day.new_year, site.initial_roots, state.roots)
        plant = daily_boundary.dawn(site, state.plant, state.inundation, day.new_year)
        memory, pred = rooted_model.decoder.decode(
            p, norm, state.memory, roots, state.humrel, plant, day.code, day.air.qair
        )
        y = live.switch_end(parameters, w, plant, state.humrel, pred.end, norm, day.air.qair, enabled)
        checkify.check(
            jnp.all(jnp.isfinite(memory))
            & jnp.all(jnp.isfinite(pred.end.qsurf))
            & jnp.all(pred.end.qsurf >= 0.0)
            & jnp.all(jnp.isfinite(y.qsurf))
            & jnp.all(y.qsurf >= 0.0)
            & jnp.all(jnp.logical_not(enabled) | (y.qsurf >= day.air.qair))
            & jnp.all(jnp.isfinite(y.humrel))
            & jnp.all(jnp.isfinite(pred.logit))
            & jnp.all(pred.roots >= 0)
            & (jnp.abs(pred.roots.sum() - 1.0) < 1.0e-10)
            & jnp.all((roots != 0.0) | (pred.roots == 0.0)),
            "invalid predicted profile or root support at {clock}",
            clock=day.end_clock,
        )
        fields = daily_boundary.inlet(y, state.humrel, state.qsurf)
        plant, daily, _ = daily_reduced.living(site, state, params, day, fields)
        new = rooted_model.State(plant, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, pred.roots)
        return new, daily

    return jax.lax.scan(step, initial, (encoded, weather))


def signed_forecast(site, column, params, days, p, norm, parameters, enabled):
    """同 B7b 完整有符号递推，评估入口只输出端点与原逐日记录。"""
    return live.forecast(site, column, params, days, p, norm, parameters, enabled)[:2]


def strict_simulate(values, cache):
    site, state, params, days, p, norm, parameters, enabled = values
    verify(len(days.end_clock) > 0, "trajectory length")
    segments, builds, times = [], {}, []
    for i in range(0, len(days.end_clock), SEGMENT):
        part = jax.tree.map(lambda v: v[i : i + SEGMENT], days)
        args = (site, state, params, part, p, norm, parameters, enabled)
        leaves, tree = jax.tree.flatten(args)
        key = (tree, tuple((v.shape, v.dtype, v.weak_type) for v in leaves))
        if key not in cache:
            cache[key], builds[str(len(cache))] = compile_checked(strict_block, *args)
        (state, daily), timing = execute(cache[key], *args)
        segments.append(jax.device_get(daily))
        times.append(timing)
    samples = [{k: sum(v[k] for v in times) for k in ("cpu_s", "wall_s")}]
    daily = jax.tree.map(lambda *a: np.concatenate(a, axis=0), *segments)
    return (jax.device_get(state), daily), dict(samples=samples, builds=builds, segments=len(segments))


class Strict:
    def __init__(self, p, norm, parameters, enabled=True):
        self.p, self.norm, self.parameters = p, norm, parameters
        self.enabled = enabled
        self.cache = {}

    def __call__(self, case, params):
        initial = rooted_model.begin(self.p, case.state)
        args = jax.block_until_ready(
            jax.device_put(
                (case.site, initial, params, case.days, self.p, self.norm, self.parameters, np.asarray(self.enabled))
            )
        )
        (end, daily), timing = strict_simulate(args, self.cache)
        fields = package.flatten(daily)
        return end, fields, dict(**daily_run.audit(fields, jax.device_get(initial), end), **timing)


class Signed:
    def __init__(self, p, norm, parameters, builds, enabled=True):
        self.p, self.norm, self.parameters = p, norm, parameters
        self.enabled = enabled
        self.compiler = signed_audit.Compiler(builds)

    def __call__(self, case, params):
        (end, daily), timing = self.compiler.run(
            "coupled",
            signed_forecast,
            case.site,
            case.state,
            params,
            case.days,
            self.p,
            self.norm,
            self.parameters,
            np.asarray(self.enabled),
        )
        end, daily = jax.device_get((end, daily))
        initial = jax.device_get(rooted_model.begin(self.p, case.state))
        fields = package.flatten(daily)
        return end, fields, dict(**daily_run.audit(fields, initial, end), timing=timing)


def predictors(p, norm, parameters, builds, enabled=True):
    return dict(strict=Strict(p, norm, parameters, enabled), signed=Signed(p, norm, parameters, builds, enabled))
