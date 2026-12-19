"""Dynamic PFT14 root and water-stress replay from half-hour HYDROL shumdiag.

This is the single warm USDA2 mineral-tile legacy-stress branch with source
under-residual smoothing. The caller owns the annual root reset.
"""

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import hydrol

PCENT = hydrol.USDA_PCENT[1]


def _step(roots, shumdiag):
    # hydrol.f90::hydrol_soil 6584–6629, 6641–6673: the active tree
    # cannot regain a layer whose previous root weight is exactly zero.
    stress = jnp.clip(shumdiag / PCENT, 0.0, 1.0).at[0].set(0.0)
    candidate = jnp.where(roots != 0.0, stress, 0.0)
    total = jnp.sum(candidate)
    positive = total > 0.0
    normalized = candidate / jnp.where(positive, total, 1.0)
    updated = jnp.where(positive, normalized, roots)
    humrel = jnp.sum(updated * stress)
    growth = jnp.sum(updated * shumdiag)
    return updated, (humrel, growth)


def day(roots, shumdiag):
    """Return end-of-day roots, 48 post-HYDROL humrel and 48 growth values.

    Inputs have shapes (11,) and (48, 11), respectively. The supplied
    shumdiag rows are the current half-hour water diagnostics in [0, 1].
    At the start of a source year pass site.initial_roots as roots. The
    first photosynthetic exchange still consumes the prior source humrel,
    not the first post-HYDROL output of this function.

    The admitted under-MCR route smooths the entire USDA2 profile below
    its wilting threshold (residual equals wilt), so its all-zero observed
    profile also has zero growth and unchanged roots. Arbitrary masks on
    wet diagnostic inputs outside that source route can hide root and
    phenology quantities. See ROOT_REPLAY.md for the source derivation.
    """
    roots = jnp.asarray(roots)
    shumdiag = jnp.asarray(shumdiag)
    if roots.shape != (11,) or shumdiag.shape != (48, 11):
        raise ValueError("expected 11 entering roots and 48 by 11 shumdiag")
    end, (humrel, growth) = jax.lax.scan(_step, roots, shumdiag)
    return end, humrel, growth
