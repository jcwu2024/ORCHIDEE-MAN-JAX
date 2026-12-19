"""Identify the entering HYDROL bare-soil limit from known warm flux labels."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import checkify

from .canopy_bridge import recover_aero_energy

# Conservative numerical separation from the source gates. These are
# identification margins, not changes to DIFFUCO or HYDROL.
MIN_ENERGY = 1e-6  # mm per half-hour
HUMIDITY_MARGIN = 1e-10  # kg kg^-1
BETA_MARGIN = 1e-6
GRID_FLOOR = 1e-3


class Target(NamedTuple):
    limit: object
    valid: object
    censored: object
    effective_bare: object
    available_beta: object
    eligible: object


class Recovered(NamedTuple):
    target: Target
    energy_exchange: object
    qsatt: object


class Labels(NamedTuple):
    lai: object
    veget: object
    qsurf: object
    temp_sol: object
    wet: object
    bare: object
    transpir: object


def from_labels(labels):
    """Select only the already archived plant, atmosphere and flux targets."""
    return Labels(*(labels[name] for name in Labels._fields))


def extract(energy_exchange, qsatt, qair, wet, bare, transpir):
    """Invert the warm snow-free source min(limit, 1 - beta2 - beta3).

    Inputs broadcast stepwise with signed ENERBIL fluxes in mm and positive
    energy exchange in mm before the snow factor. DIFFUCO's saturation
    comparison uses its old-surface qsatt. An exact target is available on
    non-saturated positive-exchange steps separated from the beta cap and
    consistent with the source grid limit domain (zero or at least 1e-3).
    Censored rows only identify an approximate lower bound on the limit;
    target.limit on every invalid row is a masked numerical placeholder.
    """
    x, sat, air, wet, bare, tr = jnp.broadcast_arrays(
        *(jnp.asarray(a, dtype=jnp.float64) for a in (energy_exchange, qsatt, qair, wet, bare, transpir))
    )
    finite = jnp.all(jnp.stack([jnp.isfinite(a) for a in (x, sat, air, wet, bare, tr)]), axis=0)
    positive_energy = finite & (x > MIN_ENERGY)
    denominator = jnp.where(positive_energy, x, 1.0)
    b2, b4, b3 = (jnp.where(positive_energy, value / denominator, 0.0) for value in (wet, bare, tr))
    remaining = 1.0 - (b2 + b3)
    margin = remaining - b4
    eligible = (
        positive_energy
        & (sat - air > HUMIDITY_MARGIN)
        & (wet >= 0.0)
        & (bare >= 0.0)
        & (tr >= 0.0)
        & (b4 <= 1.0 + BETA_MARGIN)
        & (margin >= -BETA_MARGIN)
    )
    grid = (b4 == 0.0) | (b4 >= GRID_FLOOR - BETA_MARGIN)
    valid = eligible & grid & (margin > BETA_MARGIN)
    censored = eligible & (jnp.abs(margin) <= BETA_MARGIN)
    return Target(jnp.where(valid, b4, 0.0), valid, censored, b4, remaining, eligible)


def recover(site, initial, days, labels):
    """Fast sequential target extraction from observed temperatures and fluxes.

    Apply checkify before compiling, as in the existing CONDVEG surface
    recovery. The only recurrence reconstructs aerodynamic surface memory;
    no physical carbon, C3, HYDROL or thermal diffusion trajectory is rerun.
    ``labels`` must start at the source checkpoint represented by ``initial``.
    Return one Recovered record per day, each with 48 steps.
    """
    if labels.qsurf.ndim != 2 or labels.qsurf.shape[1] != 48:
        raise ValueError("expected consecutive daily source labels with 48 half-hours")
    if any(getattr(labels, name).shape != labels.qsurf.shape for name in Labels._fields[2:]):
        raise ValueError("incompatible subdaily labels")
    n = labels.qsurf.shape[0]
    if n == 0 or labels.lai.shape != (n,) or labels.veget.shape != (n,) or days.end_clock.shape != (n,):
        raise ValueError("incompatible daily labels or atmospheric sequence")
    checkify.check(jnp.all(days.end_clock == initial.clock + 48 * jnp.arange(1, n + 1)), "bare target source clock")

    def step(carry, item):
        surface, temp = carry
        air, row = item
        plant = initial.plant._replace(lai=row.lai, veget=row.veget)
        aero = recover_aero_energy(site, plant, air, row.qsurf, surface, temp, row.temp_sol)
        target = extract(aero.energy_exchange, aero.qsatt, air.qair, row.wet, row.bare, row.transpir)
        return (aero.final_surface, row.temp_sol[-1]), Recovered(target, aero.energy_exchange, aero.qsatt)

    _, result = jax.lax.scan(step, (initial.fast.surface, initial.fast.ground_temperature), (days.air, labels))
    return result
