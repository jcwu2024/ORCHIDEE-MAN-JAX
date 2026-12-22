"""B20 autonomous ORCHIDEE-MAN with weather- or plant-dependent rainfall memory.

The twelve nonnegative features encode preceding rainfall. They are not soil
water stores. The original 48-value GRU and half-hour physical clock are kept.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from . import daily_boundary as net
from . import rooted_model, signed_rooted
from .delivery_capture import verify

MODES = ("today", "weather", "living")
MEMORY = 48
SIZE = 12
PACKED = MEMORY + SIZE
COUNT = 37704
TAU = np.geomspace(1.1, 365.0, SIZE)


def flags(mode):
    verify(mode in MODES, "B20 unsupported rain history")
    return np.array([mode != "today", mode == "living"], dtype=bool)


def initialize(original, seed):
    verify(seed in (43, 71) and sum(x.size for x in jax.tree.leaves(original)) == 34512, "B20 M48 start")
    rng = np.random.Generator(np.random.PCG64(seed + 120000))
    read = jnp.asarray(rng.standard_normal((83, SIZE)) / np.sqrt(83.0))
    bias = -jnp.log(jnp.expm1(1.0 / jnp.asarray(TAU)))
    head = dict(rate=(read, bias), inject=jnp.zeros((SIZE + 1, 168), dtype=jnp.float64))
    p = dict(m48=original, rain=head)
    verify(sum(x.size for x in jax.tree.leaves(p)) == COUNT, "B20 trainable storage")
    return p


def begin(p, column):
    state = rooted_model.begin(p["m48"], column)
    memory = jnp.concatenate((state.memory, jnp.zeros(SIZE, dtype=state.memory.dtype)))
    return state._replace(memory=memory)


def features(previous, precipitation, switches):
    history = jnp.where(switches[0], previous, 0.0)
    return jnp.arcsinh(jnp.concatenate((precipitation[None], history / jnp.asarray(TAU))))


def injection(p, previous, precipitation, switches):
    shift = features(previous, precipitation, switches) @ p["rain"]["inject"]
    core = p["m48"]
    w, b = core["input"]
    v, a = core["decoder"]
    return dict(core, input=(w, b + shift[:144]), decoder=(v, a + shift[144:]))


def retention(head, switches, summary, living):
    if summary.shape != (72,) or living.shape != (11,):
        raise ValueError("B20 requires weather and current trajectory descriptors")
    x = jnp.concatenate((summary, jnp.where(switches[1], living, 0.0)))
    return jax.nn.sigmoid(net.dense(head["rate"], x))


def carry(head, switches, previous, precipitation, summary, living):
    keep = retention(head, switches, summary, living)
    return jnp.where(switches[0], previous * keep + precipitation, 0.0)


def day_end(site, state, day, daily, pred, exchange):
    # Annual opening may update inundation and firstcall_season. The latter is
    # not a canopy input. daily.inundation is the one used in this day's C3.
    opening = net.dawn(site, state.plant, daily.inundation, day.new_year)
    responses = jnp.stack(
        (pred.end.humrel.mean(), jnp.arctan(exchange.gsmean / 0.25).mean(), jnp.arcsinh(exchange.gpp / 0.25).mean())
    )
    return jnp.concatenate((opening, responses))


def advance(site, old, params, day, p, norm, switches, *, trace=False, signed=True):
    previous = old.memory[MEMORY:]
    state = old._replace(memory=old.memory[:MEMORY])
    # Native air.precip_rain is already in mm per source interval.
    rain = day.air.precip_rain
    amount = rain.sum()
    core = injection(p, previous, amount, switches)
    step = signed_rooted.advance if signed else rooted_model.advance
    new, (daily, pred, x) = step(site, state, params, day, core, norm, trace=True)
    living = day_end(site, state, day, daily, pred, x)
    updated = carry(p["rain"], switches, previous, amount, day.code.summary, living)
    checkify.check(
        jnp.all(jnp.isfinite(living))
        & jnp.all(jnp.isfinite(updated))
        & jnp.all(rain >= 0)
        & jnp.all(updated >= 0)
        & jnp.all(updated <= previous + amount + 1e-8),
        "invalid B20 rainfall history at {clock}",
        clock=day.end_clock,
    )
    packed = new._replace(memory=jnp.concatenate((new.memory, updated)))
    return packed, (daily, pred, x) if trace else daily


def block(site, initial, params, days, p, norm, flags, *, trace=False, remat=False, signed=True):
    if params.shape != (4,) or days.end_clock.ndim != 1 or not days.end_clock.size:
        raise ValueError("expected four parameters and a nonempty trajectory")
    if initial.memory.shape != (PACKED,) or flags.shape != (2,) or flags.dtype != jnp.bool_:
        raise ValueError("B20 needs 60 memory values and two switches")
    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0.0)
        & (jnp.abs(site.initial_roots.sum() - 1.0) < 1e-10),
        "requires verified USDA2 root configuration",
    )
    checkify.check(
        jnp.all(jnp.isfinite(initial.memory))
        & jnp.all(initial.memory[MEMORY:] >= 0)
        & (flags[0] | (~flags[1] & jnp.all(initial.memory[MEMORY:] == 0))),
        "B20 invalid switches or restart state",
    )
    encoded = rooted_model.encode(p["m48"], norm, days)

    def step(old, day):
        return advance(site, old, params, day, p, norm, flags, trace=trace, signed=signed)

    return jax.lax.scan(jax.checkpoint(step) if remat else step, initial, encoded)


def integrate(site, column, params, days, p, norm, flags, *, trace=False, remat=False, signed=True):
    return block(site, begin(p, column), params, days, p, norm, flags, trace=trace, remat=remat, signed=signed)
