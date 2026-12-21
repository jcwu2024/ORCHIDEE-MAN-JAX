"""B12 water budget network. B8 intraday prediction and the day-end ledger are separate checks."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bridge_budget_projection as projection
from . import bridge_soil_day as day
from . import bridge_soil_roll as roll
from . import bridge_water_balance as balance
from . import daily_boundary as net
from . import rooted_boundary
from .delivery_capture import verify

PLAN = Path(__file__).with_name("BRIDGE_BUDGET_PROTOCOL.md")
PROTOCOL = "9f77ef74e5ef6559a028eb67c9f15dd34d54062bd1472b949c2e88ca54aef9fb"
BASE = balance.BASE.parent / "budget"
WATER = "8dfb986da6ce310e60da2d2dba244054fc7cb9651dc70d910754ed5bccf55055"
ARMS = roll.ARMS
SEEDS = day.SEEDS
MODES = {"open": (False, False), "penalty": (False, True), "closed": (True, False)}
LEDGER = ("store_end", "wet", "bare", "transpir", "runoff", "drainage")
TERMS = (*roll.TERMS, *LEDGER, *("response_" + k for k in LEDGER))
STATS = ("penalty", "raw_mae", "raw_max", "adjustment_mae", "final_mae", "final_max", "bound_max")
FIELDS = ("total", *TERMS, *STATS, "grad_norm", "update_norm")
EPOCHS = 12
STEPS = 6206
DAYS = roll.N * EPOCHS


class Scale(NamedTuple):
    thickness: object
    means: object
    rms: object
    node_change: object
    column_change: object


class State(NamedTuple):
    mc: object
    roots: object
    h: object
    store: object


class Inputs(NamedTuple):
    weather: object
    plant: object
    rain: object
    reset: object
    initial: State


class Target(NamedTuple):
    water: day.Target
    ledger: object


class Output(NamedTuple):
    water: day.Prediction
    ledger: object
    raw_mc: object
    raw_ledger: object
    residual: object
    imbalance: object
    ground: object


def schedule(seed):
    yield from roll.schedule(seed)
    rng = np.random.Generator(np.random.PCG64(seed + 60000))
    for _ in range(4):
        yield day.FIT_DAYS, rng.permutation(58).astype(np.int32).reshape(-1, 1)


def rms(x, axis=None):
    return np.maximum(1.0e-6, np.sqrt(np.mean(np.square(x), axis=axis)))


def calibrate(soil, water, r):
    """Use only 1963 to 1966. Compute node volumes from differences, not daily absolute storage."""
    widths = np.asarray([r["receipts"][s]["thickness"] for s in r["sites"]])
    w = widths[0]
    verify(w.shape == (11,) and (w > 0).all() and np.all(widths == w), "B12 common grid")
    n = day.FIT_DAYS
    daily = balance.fields_of(water["daily"][:, :, :n])
    flux = np.stack([daily[k] for k in LEDGER], axis=-1)
    mc = soil["mc"][:, :, :n]
    increments = np.empty_like(mc)
    increments[:, :, 0] = mc[:, :, 0] - soil["initial_mc"][:, None]
    increments[:, :, 1:] = np.diff(mc, axis=2)
    change = increments * w
    col = daily["soil_end"] - daily["soil_start"]
    np.testing.assert_allclose(change.sum(axis=-1), col, rtol=0, atol=1e-10)
    plant = soil["plant"][:, :, :n]
    np.testing.assert_allclose(0.4 * plant[..., 0] * plant[..., 1], daily["store_capacity"], rtol=0, atol=1e-12)
    verify(flux.shape == (58, 5, n, 6) and np.isfinite(flux).all(), "training daily ledger")
    axes = (0, 1, 2)
    return Scale(w.copy(), flux.mean(axes), rms(flux, axes), rms(change, axes), rms(col))


def initialize(parent, scale, seed):
    verify(seed in SEEDS, "B12 seed")
    rng = np.random.Generator(np.random.PCG64(seed + 50000))
    norm = np.asarray(scale.means) / np.asarray(scale.rms)
    verify(norm.shape == (6,) and np.all(norm[3:] > 0), "nonpositive mean transpiration, runoff or drainage")
    offset = np.r_[norm[:3], np.log(np.expm1(norm[3:]))]
    weight = rng.standard_normal((48, 6)) * (0.05 / np.sqrt(48))
    return dict(parent, store_input=jnp.zeros(48, dtype=jnp.float64), flux=(jnp.asarray(weight), jnp.asarray(offset)))


def extract(soil, water, windows, length):
    """Only each window start may enter the prediction. Other days supply targets."""
    old, truth = roll.extract(soil, windows, length)
    flat = roll.indices(windows, length)
    seq, t = np.divmod(flat, day.FIT_DAYS)
    s, a = np.divmod(seq, len(ARMS))
    fields = balance.fields_of(water["daily"][s, a, t])
    ledger = np.stack([fields[k] for k in LEDGER], axis=-1)
    rain = water["rain"][s[..., 0], t[..., 0]]
    initial = State(*(v[0] for v in old.truth), fields["store_start"][0])
    return Inputs(old.weather, old.plant, rain, old.reset, initial), Target(truth, ledger)


def ledger_head(raw, scale, available, capacity):
    # The interception bucket has an upper limit only; negative storage
    # occurs in the source record. A signed wet flux makes ground nonnegative.
    first = raw[:3] * scale.rms[:3]
    store = jnp.minimum(first[0], capacity)
    wet = jnp.minimum(first[1], available - store)
    return jnp.concatenate((jnp.stack((store, wet, first[2])), jax.nn.softplus(raw[3:]) * scale.rms[3:]))


def settle(mc, ledger, old, scale, rain, closed):
    w = scale.thickness
    ground = (old.store + rain - ledger[0]) - ledger[1]
    target = jnp.dot(old.mc, w) + ground
    x = jnp.concatenate((mc * w, ledger[2:]))
    sigma = jnp.concatenate((scale.node_change, scale.rms[2:]))
    balanced = projection.project(x, target, sigma, w)
    final_mc = jnp.where(closed, balanced[:11] / w, mc)
    final_flux = jnp.where(closed, balanced[11:], ledger[2:])
    settled = jnp.concatenate((ledger[:2], final_flux))
    residual = target - jnp.dot(final_mc, w) - jnp.sum(final_flux)
    return final_mc, settled, residual, target - jnp.sum(x), ground


def decode(p, scale, code, plant, old, reset, rain, closed):
    """Corresponds to bridge_soil_day.decode with one extra canopy input and six ledger outputs."""
    roots = jnp.where(plant[-1] > 0, reset, old.roots)
    z0 = day.transformed(old.mc)
    context = jnp.concatenate((plant, roots, (roots != 0).astype(plant.dtype), old.h[None], z0, code.summary))
    hidden = jax.nn.silu(net.dense(p["context"], context) + p["store_input"] * (old.store / 0.1))
    hidden += jax.nn.silu(net.dense(p["residual"], hidden))
    prior_z, prior_mc = day.storage(p["storage"], hidden, z0)
    raw = ledger_head(net.dense(p["flux"], hidden), scale, old.store + rain, 0.4 * plant[0] * plant[1])
    mc, ledger, residual, imbalance, ground = settle(prior_mc, raw, old, scale, rain, closed)
    z = jnp.where(closed, day.transformed(mc), prior_z)
    row = jnp.tanh(code.rows + net.dense(p["decoder"], hidden))
    row = row + jnp.tanh(net.dense(p["refine"], row))
    wet, amount = jnp.split(net.dense(p["out"], row), 2, axis=-1)
    amount = jax.nn.sigmoid(amount)
    last, h, g, gate, profile = rooted_boundary.uptake(roots, wet, amount)
    y = day.Prediction(h, g, profile, mc, last, z, gate, wet, amount)
    return State(mc, last, h[-1], ledger[0]), Output(y, ledger, prior_mc, raw, residual, imbalance, ground)


def predict(p, norm, scale, x, closed):
    """[day,window,arm,...] with no future water state available to the loop."""
    codes = net.encode(p, norm, x.weather)
    arm = jax.vmap(decode, in_axes=(None, None, None, 0, 0, None, None, None))
    batch = jax.vmap(arm, in_axes=(None, None, 0, 0, 0, 0, 0, None))

    def step(state, z):
        code, plant, rain = z
        return batch(p, scale, code, plant, state, x.reset, rain, closed)

    return jax.lax.scan(jax.checkpoint(step), x.initial, (codes, x.plant, x.rain))[1]


def objective(pred, truth, plant, scale, penalty):
    w, y = pred.water, truth.water
    original = day.losses(w, y)
    extra = jnp.stack(
        (
            roll.contrasts(w.h, y.h, 0.20),
            roll.contrasts(w.profile, y.profile, 0.20),
            roll.contrasts(w.z, day.transformed(y.mc), 0.25),
        )
    )
    error = (pred.ledger - truth.ledger) / scale.rms
    levels = optax.huber_loss(error).mean((0, 1, 2))
    diff = optax.huber_loss(error[:, :, 1:] - error[:, :, :1]).mean((0, 1, 2))
    parts = jnp.concatenate((original, extra, levels, diff))
    budget = optax.huber_loss(pred.imbalance / scale.column_change).mean()
    score = (parts.sum() + jnp.where(penalty, budget, 0.0)) / len(TERMS)
    lower = jnp.stack(
        (
            -w.mc.min(),
            (w.mc - 0.41).max(),
            -pred.ledger[..., 3:].min(),
            -pred.ground.min(),
            (pred.ledger[..., 0] - 0.4 * plant[..., 0] * plant[..., 1]).max(),
            jnp.zeros(()),
        )
    )
    raw = jnp.abs(pred.imbalance)
    actual = jnp.abs(pred.residual)
    shift = jnp.abs((w.mc - pred.raw_mc) * scale.thickness).sum(axis=-1) + jnp.abs(pred.ledger - pred.raw_ledger).sum(
        axis=-1
    )
    stats = jnp.stack((budget, raw.mean(), raw.max(), shift.mean(), actual.mean(), actual.max(), lower.max()))
    return score, jnp.concatenate((parts, stats))


def loss(p, norm, scale, x, y, closed, penalty):
    return objective(predict(p, norm, scale, x, closed), y, x.plant, scale, penalty)


def update(state, norm, scale, example, closed, penalty):
    p, moments = state
    (cost, terms), g = jax.value_and_grad(loss, has_aux=True)(p, norm, scale, *example, closed, penalty)
    d, moments = roll.OPT.update(g, moments, p)
    record = jnp.concatenate((cost[None], terms, jnp.stack((optax.tree.norm(g), optax.tree.norm(d)))))
    return (optax.apply_updates(p, d), moments), record
