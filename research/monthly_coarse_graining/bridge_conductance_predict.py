"""Autonomous B11d predictor. One living plant, two independent fast histories.

The first C3 participates via conductance only. Only the second pass updates
carbon. No daily teacher canopy, weather cache, or second parameter arm is
part of this public computation. Call through checkify, like rooted_model.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import (
    architecture_model,
    compact_package,
    daily_boundary,
    daily_canopy,
    daily_reduced,
    daily_run,
    rooted_model,
    signed_audit,
)
from . import bridge_conductance as b
from .delivery_capture import verify

SEGMENT = 1095
ORIGINAL = 48
PACKED = ORIGINAL + 2 + 11 + b.HIDDEN + 11


class Correction(NamedTuple):
    weights: object
    norm: object
    supply: object
    humidity: object


class FirstState(NamedTuple):
    memory: object
    h: object
    q: object
    roots: object


def pack(first, feedback):
    # All quantities survive a numerical segment boundary, even when just
    # one output is selected. The public memory remains one numeric array.
    values = jnp.concatenate(
        (first.memory, jnp.stack((first.h, first.q)), first.roots, feedback.memory, feedback.roots)
    )
    if values.shape != (PACKED,):
        raise ValueError("unexpected B11 first or correction state")
    return values


def unpack(memory):
    if memory.shape != (PACKED,):
        raise ValueError("incomplete B11 carry")
    i = ORIGINAL
    j = i + 2 + 11
    return (
        FirstState(memory[:i], memory[i], memory[i + 1], memory[i + 2 : j]),
        b.State(memory[j : j + b.HIDDEN], memory[j + b.HIDDEN :]),
    )


def begin(p, column):
    x = rooted_model.begin(p, column)
    first = FirstState(x.memory, x.humrel, x.qsurf, x.roots)
    second = b.State(jnp.zeros(b.HIDDEN, x.memory.dtype), x.roots)
    return x._replace(memory=pack(first, second))


def base_state(x):
    """Original-field projection for a disabled-correction control only."""
    f, _ = unpack(x.memory)
    return x._replace(memory=f.memory)


def select(raw, roots, correction, air, supply, humidity):
    def choose(a, c):
        return jnp.where(supply, c, a)

    y = daily_boundary.Fields(
        choose(raw.humrel, correction.h),
        jnp.where(humidity, air + correction.dq / 1000.0, raw.qsurf),
        choose(raw.growth, correction.growth),
        raw.stempdiag,
        choose(raw.shumdiag, correction.profile),
    )
    return y, choose(roots, correction.roots)


def boundary(site, plant, tide, day, weather, features, first, feedback, p, norm, head):
    """Same inputs for fixed-canopy controls and autonomous trajectories."""
    entering = jnp.where(day.new_year, site.initial_roots, first.roots)
    memory, proposal = rooted_model.decoder.decode(
        p, norm, first.memory, entering, first.h, features, day.code, day.air.qair
    )
    end = proposal.end
    fields = daily_boundary.inlet(end, first.h, first.q)
    photo = daily_canopy.evaluate(site, plant, day.air, tide, fields.humrel, fields.qsurf)
    raw = b.First(
        proposal.wet, proposal.amount, end.humrel, end.growth, (end.qsurf - day.air.qair) * 1000, photo.gsmean
    )
    new_feedback, correction = b.step(
        head.weights, head.norm, site.initial_roots, feedback, weather, features, raw, True
    )
    new_first = FirstState(memory, end.humrel[-1], end.qsurf[-1], proposal.roots)
    return new_first, new_feedback, proposal, correction, raw


def supported(roots, entering):
    return jnp.all(roots >= 0) & (jnp.abs(roots.sum() - 1) < 1e-10) & jnp.all((entering != 0) | (roots == 0))


def advance(site, old, params, day, weather, p, norm, head, *, strict=False, detail=False):
    state = daily_reduced.opening(site, old, day)
    first, feedback = unpack(state.memory)
    plant = daily_boundary.dawn(site, state.plant, state.inundation, day.new_year)
    f, r, pred, correction, raw = boundary(
        site, state.plant, state.inundation, day, weather, plant, first, feedback, p, norm, head
    )
    y, roots = select(pred.end, f.roots, correction, day.air.qair, head.supply, head.humidity)
    memory = pack(f, r)
    checkify.check(
        jnp.all(jnp.isfinite(memory))
        & jnp.all(jnp.isfinite(pred.end.qsurf))
        & jnp.all(pred.end.qsurf >= 0)
        & jnp.all(jnp.isfinite(pred.end.humrel))
        & jnp.all(jnp.isfinite(pred.logit))
        & jnp.all(jnp.isfinite(raw.gs))
        & jnp.all(jnp.isfinite(correction.gate))
        & jnp.all(jnp.isfinite(correction.transpir))
        & jnp.all(jnp.isfinite(y.qsurf))
        & jnp.all(y.qsurf >= 0)
        & jnp.all(jnp.logical_not(head.humidity) | (y.qsurf >= day.air.qair))
        & jnp.all(jnp.isfinite(y.humrel))
        & jnp.all(jnp.isfinite(y.shumdiag))
        & supported(f.roots, jnp.where(day.new_year, site.initial_roots, first.roots))
        & supported(r.roots, jnp.where(day.new_year, site.initial_roots, feedback.roots))
        & supported(roots, jnp.where(day.new_year, site.initial_roots, state.roots)),
        "invalid B11 fast state at {clock}",
        clock=day.end_clock,
    )
    fields = daily_boundary.inlet(y, state.humrel, state.qsurf)
    living = daily_reduced.living if strict else architecture_model.signed_living
    live, daily, canopy = living(site, state, params, day, fields)
    checkify.check(jnp.all(jnp.isfinite(canopy.gsmean)), "invalid final conductance at {clock}", clock=day.end_clock)
    new = rooted_model.State(live, memory, y.humrel[-1], y.qsurf[-1], state.inundation, day.end_clock, roots)
    return new, (daily, y, roots, canopy.gpp, canopy.assimilate, raw.gs, canopy.gsmean) if detail else daily


def block(site, initial, params, days, p, norm, head, *, strict=False, detail=False):
    if params.shape != (4,) or days.end_clock.ndim != 1 or not days.end_clock.size:
        raise ValueError("expected four parameters and non-empty trajectory")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )
    encoded = rooted_model.encode(p, norm, days)
    weather = daily_boundary.atmosphere(days)

    def step(old, z):
        day, w = z
        return advance(site, old, params, day, w, p, norm, head, strict=strict, detail=detail)

    return jax.lax.scan(jax.checkpoint(step), initial, (encoded, weather))


def traced(site, column, params, days, p, norm, head):
    final, outputs = block(site, begin(p, column), params, days, p, norm, head, detail=True)
    return (final, *outputs)


def forecast(site, column, params, days, p, norm, head):
    """B3-compatible result, for the same observation and derivative timing."""
    return traced(site, column, params, days, p, norm, head)[:6]


def signed(site, column, params, days, p, norm, head):
    return block(site, begin(p, column), params, days, p, norm, head)


def strict(site, state, params, days, p, norm, head):
    return block(site, state, params, days, p, norm, head, strict=True)


class Predictor:
    """Use separate executables for the two existing carbon conventions."""

    def __init__(self, p, norm, head, builds, strict_entry):
        self.values = (p, norm, head)
        self.compiler = signed_audit.Compiler(builds)
        self.strict_entry = strict_entry

    def __call__(self, case, params):
        initial = begin(self.values[0], case.state)
        if self.strict_entry:
            state = initial
            parts, times = [], []
            for i in range(0, len(case.days.end_clock), SEGMENT):
                days = jax.tree.map(lambda x: x[i : i + SEGMENT], case.days)
                (state, daily), time = self.compiler.run(
                    "b11_strict", strict, case.site, state, params, days, *self.values
                )
                parts.append(jax.device_get(daily))
                times.append(time)
            fields = compact_package.flatten(jax.tree.map(lambda *a: np.concatenate(a), *parts))
            extra = dict(segments=len(parts), samples=[{k: sum(t[k] for t in times) for k in ("cpu_s", "wall_s")}])
        else:
            (state, daily), timing = self.compiler.run(
                "b11_signed", signed, case.site, case.state, params, case.days, *self.values
            )
            fields = compact_package.flatten(jax.device_get(daily))
            extra = dict(timing=timing)
        final = jax.device_get(state)
        verify(np.isfinite(final.memory).all() and final.memory.shape == (PACKED,), "B11 final state")
        return final, fields, dict(**daily_run.audit(fields, jax.device_get(initial), final), **extra)


def predictors(p, norm, head, builds):
    return {name: Predictor(p, norm, head, builds, name == "strict") for name in ("strict", "signed")}
