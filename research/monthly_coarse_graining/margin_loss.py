"""Extra supervision before or after HYDROL's residual-moisture corrections.

The forward model is unchanged. Teacher root eligibility and the observed
pre-correction water content appear only in the objective. See hydrol_soil
(hydrol.f90 6473–6521, 6571–6727) and hydrol_soil_smooth_under_mcr (7663–7746).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_orchidee.sechiba import hydrol as hy

from .delivery_capture import verify
from .horizon_water import terms
from .water_decoder import rollout


class Reference(NamedTuple):
    eligible: object
    post: object
    raw: object


class LossScale(NamedTuple):
    knee: object
    rms: object
    count: object


def margin(mc, dz):
    """Signed dimensionless distance before clipping by the native water stress law."""
    mc = jnp.asarray(mc)
    layers = hy.hydrol_layer_moisture_content(mc.reshape(-1, 11), dz)
    wilt = hy.hydrol_layer_moisture_content(jnp.full(11, hy.USDA_MCW[1], dtype=mc.dtype), dz)
    field = hy.hydrol_layer_moisture_content(jnp.full(11, hy.USDA_MCF[1], dtype=mc.dtype), dz)
    return ((layers - wilt) / (hy.USDA_PCENT[1] * (field - wilt))).reshape(mc.shape)


def targets(records, dz, *, lengths=(84, 7), span=7):
    """Fix all loss scales on the very same training prefix as the original C arm."""
    verify(hy.USDA_MCR[1] == hy.USDA_MCW[1] and len(records) == len(lengths) and span > 0, "soil or sample")
    pieces = []
    for record, n in zip(records, lengths, strict=True):
        f = record[1]
        verify(0 < n <= len(f["raw_mc"]) and n % span == 0, "training days")
        np.testing.assert_array_equal(f["dz"][:n], np.broadcast_to(dz, (n, 48, 11)))
        use = f["inlet_roots"][:n] > 0
        use[..., 0] = False
        post = np.asarray(margin(f["final_mc"][:n], dz))
        raw = np.asarray(margin(f["raw_mc"][:n], dz))
        verify(use.shape == post.shape == raw.shape == (n, 48, 11), "margin shape")
        verify(np.isfinite(post).all() and np.isfinite(raw).all(), "margin labels")
        pieces.append(Reference(use, post, raw))
    ref = jax.tree.map(lambda *xs: np.concatenate(xs), *pieces)
    moving = ref.post[ref.eligible & (ref.post > 0) & (ref.post < 1)]
    verify(len(moving) > 0, "no eligible transition range")
    knee = float(np.quantile(moving, 0.25))

    def encode(x):
        return np.arcsinh(x / knee)

    rms = float(np.sqrt(np.mean(encode(ref.post[ref.eligible]) ** 2)))
    verify(knee > 0 and rms > 0 and np.isfinite(rms), "training scale")
    n = int(ref.eligible.sum())
    labels = Reference(ref.eligible, encode(ref.post), encode(ref.raw))
    meta = dict(
        knee=knee,
        rms=rms,
        count=n,
        interior=int(len(moving)),
        exact_zero=int((ref.eligible & (ref.post == 0)).sum()),
        raw_below_zero=int((ref.eligible & (ref.raw < 0)).sum()),
        raw_negative_at_floor=int((ref.eligible & (ref.raw < 0) & (ref.post == 0)).sum()),
    )
    return jax.tree.map(lambda a: a.reshape(-1, span, 48, 11), labels), LossScale(knee, rms, n), meta


def extra(mc, dz, scale, eligible, transformed):
    delta = (jnp.arcsinh(margin(mc, dz) / scale.knee) - transformed) / scale.rms
    return jnp.sum(jnp.where(eligible, optax.huber_loss(delta), 0.0)) / scale.count


def objective(p, norm, dz, samples, reset, ref, scale, coefficients):
    """Continuous full adjoint, with a single reset at the beginning of each site."""
    counts = samples.target.mask.sum(axis=(0, 1, 2))
    n = samples.days.net.shape[0]

    def segment(previous, data):
        block, first, label = data
        start = jax.tree.map(lambda a, b: jnp.where(first, a, b), block.dawn, previous)
        end, (q, out) = rollout(p, norm.network, dz, start, block.days, paper_ledger=True)
        original = terms(norm, counts, n, block.target, q, out)
        post = extra(out.soil.mc, dz, scale, label.eligible, label.post)
        raw = extra(out.before_corrections, dz, scale, label.eligible, label.raw)
        return end, (original, post, raw, jnp.max(abs(out.balance)), (~out.feasible).sum())

    initial = jax.tree.map(lambda a: a[0], samples.dawn)
    _, (base, post, raw, balance, failures) = jax.lax.scan(segment, initial, (samples, reset, ref))
    flux, cumulative, state = base.sum(axis=0)
    original = (flux + cumulative + 2 * state) / 4
    penalty = jnp.stack([post.sum(), raw.sum()])
    loss = original + 0.25 * jnp.dot(coefficients, penalty)
    return loss, jnp.stack([original, flux, cumulative, state, balance.max(), failures.sum(), *penalty])


def optimizer(rate):
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))
    differentiate = jax.value_and_grad(objective, has_aux=True)

    @jax.jit
    def update(p, moments, *args):
        (loss, stats), grad = differentiate(p, *args)
        delta, next_moments = opt.update(grad, moments, p)
        return (
            optax.apply_updates(p, delta),
            next_moments,
            jnp.concatenate((jnp.stack([loss, optax.tree.norm(grad)]), stats)),
            grad,
        )

    return opt, update
