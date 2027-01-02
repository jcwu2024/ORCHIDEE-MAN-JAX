"""One five-year block, daily water/annual carbon stop-gradient, no value reset."""

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from .. import carbon_pilot
from ..d17 import engine, network, objective
from ..d17.c_config import SCALE
from ..d17.model import check_start
from ..d18.stability import detach_if
from . import model, spec

NAMES = (
    "moisture",
    "temperature",
    "roots",
    "us",
    "store",
    "swe",
    "lai",
    "supply",
    "qsurf",
    "wetness",
    "soil_k",
    "surface_k",
    "growth",
    "wet",
    "bare",
    "transpir",
    "runoff",
    "drainage",
    "gpp",
    "npp",
    "resp_maint",
    "resp_growth",
    "AGB",
    "BGB",
    "dAGB",
    "dBGB",
)
SLICES = ((0, 7), (7, 18), (18, 22), (22, 24), (24, 26))


def daylight(name, error, sw):
    """The last prediction rolls to tomorrow and is scored in whole-day only."""
    light = sw[1:] > 0.0
    n = jnp.sum(light)
    z = error[:-1] / spec.LOSS["sigma_h_day" if name == "supply" else "sigma_q_day"]
    rho = z * z / (1.0 + jnp.sqrt(1.0 + z * z))
    lit = jnp.sum(jnp.where(light, rho, 0.0)) / jnp.maximum(1, n)
    whole = objective.penalty(error, SCALE[name])
    return jnp.where(n > 0, 0.5 * (whole + lit), whole)


def leaf(estimated, target, sigma):
    return objective.penalty(jnp.log1p(estimated) - jnp.log1p(target), sigma)


def daily(x, obs, target, sw):
    b, y = x.end, x.fields
    deltas = (
        b.mc - target.moisture,
        b.ptn - target.temperature,
        b.roots - target.roots,
        b.us - target.us,
        b.store - target.store,
        b.snow - target.swe,
        y.humrel - target.supply,
        y.qsurf - target.qsurf,
        y.shumdiag - target.wetness,
        y.stempdiag - target.soil_k,
        x.surface - target.surface_k,
        y.growth - target.growth,
        *(x.flux[:, i] - target.flux[:, i] for i in range(3)),
        *(x.routes[i] - target.routes[i] for i in range(2)),
        *(obs[i] - target.obs[i] for i in (0, 1, 4, 5)),
    )
    names = NAMES[:6] + NAMES[7:22]
    values = jnp.stack(
        [
            daylight(k, d, sw) if k in ("supply", "qsurf") else objective.penalty(d, SCALE[k])
            for k, d in zip(names, deltas, strict=True)
        ]
    )
    mae = jnp.stack([jnp.mean(jnp.abs(d)) for d in deltas])
    return values, mae


def components(terms):
    return jnp.stack([terms[i:j].mean() for i, j in SLICES])


def annual(stocks, truth, start, ref):
    change = jnp.diff(jnp.concatenate((start[None], stocks)), axis=0)
    expected = jnp.diff(jnp.concatenate((ref[None], truth)), axis=0)
    d = jnp.concatenate((stocks - truth, change - expected), axis=1)
    terms = jnp.stack([objective.penalty(d[:, i], SCALE[k]) for i, k in enumerate(NAMES[-4:])])
    return terms, jnp.abs(d).mean(0)


def member(p, norm, site, initial, params, seed, days, target, truth_start, *, old_loss=False):
    """old_loss is for zero-correction gradient parity only. Never used by the optimizer."""
    check_start(site, initial, params)
    checkify.check((initial.clock % 87600 == 0) & (initial.clock + 87600 == days.end_clock[-1]), "five year clock")
    sigma = jnp.asarray(spec.SIGMA)[initial.clock // 87600]

    def day_step(old, row):
        day, labels = row
        subsequent = old.clock != initial.clock
        actual = old._replace(
            boundary=detach_if(old.boundary, subsequent),
            plant=detach_if(old.plant, subsequent & (old.clock % 17520 == 0)),
        )
        lai = actual.plant.lai
        checkify.check((lai >= 0.0) & jnp.isfinite(lai), "invalid predicted day-start LAI")
        end, r, x = model.advance(p, norm, site, actual, params, seed, day)
        y = labels.original
        if old_loss:
            value, mae = objective.daily(x, r.obs, y), jnp.zeros(3)
        else:
            value, mae = daily(x, r.obs, y, day.air.swdown)
        counts = jnp.stack(
            (
                ((x.fields.humrel > 1e-8) != (y.supply > 1e-8)).sum(),
                jnp.any(r.root_support != (y.roots != 0)),
                r.limited,
                r.obs[0] < 0,
            )
        )
        return end, (value, mae, r.obs[2:4], r.balance, counts, lai)

    def year_step(state, row):
        weather, labels = row
        encoded = network.atmosphere(p, norm, weather)
        end, (value, mae, stock, budget, counts, lai) = jax.lax.scan(jax.checkpoint(day_step), state, (encoded, labels))
        loss, err = value.mean(0), mae.mean(0)
        a, b = lai.mean(), labels.lai.mean()
        if not old_loss:
            loss = jnp.concatenate((loss[:6], leaf(a, b, sigma)[None], loss[6:]))
            err = jnp.concatenate((err[:6], jnp.abs(a - b)[None], err[6:]))
        return end, (loss, err, stock[-1], budget.max(0), counts.sum(0), jnp.stack((a, b)))

    years = jax.tree.map(lambda a: a.reshape(5, 365, *a.shape[1:]), (days, target))
    end, (parts, err, stocks, budgets, counts, lai) = jax.lax.scan(jax.checkpoint(year_step), initial, years)
    truth = target.original.obs[364::365, 2:4]
    start = carbon_pilot.biomass(initial.plant.carbon)
    stock, abserr = annual(stocks, truth, start, truth_start)
    terms = jnp.concatenate((parts.mean(0), stock))
    raw = jnp.concatenate((err.mean(0), abserr))
    if old_loss:
        metrics = jnp.concatenate((parts.mean(0), stock.reshape(2, 2).mean(-1)))
    else:
        metrics = components(terms)
    checkify.check(
        engine.finite((metrics, stocks, end, raw, terms, lai)) & (end.clock == days.end_clock[-1]),
        "loss or end clock",
    )
    return metrics, (end, stocks, truth, budgets.max(0), counts.sum(0), terms, raw, lai)
