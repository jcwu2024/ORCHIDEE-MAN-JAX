"""Matched free-running, truncated and restarted water decoder training.

The same block program is used for A/B/C. Only the two connection masks
change. All reductions refer to the whole update, including sparse labels.
No half-hour outputs need to cross the boundary of a rematerialized block.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .decoder_learning import Sample, join, scales, windows
from .water_decoder import Dawn, rollout


class Blocks(NamedTuple):
    samples: Sample  # [blocks, days, steps, ...], dawn is [blocks, ...]
    first: object  # first block of each independent site


class Trace(NamedTuple):
    starts: Dawn
    ends: Dawn
    terms: object  # per-block contributions to global means
    balance: object
    failures: object


def training_prefix(record, length):
    sample, fields, *_ = record
    if not 0 < length <= len(sample.days.net):
        raise ValueError("fit period outside source")
    return jax.tree.map(lambda x: x[:length], (sample, {k: fields[k] for k in ("inlet_mc", "sink")}))


def prepare(records, lengths=(84, 7), span=7):
    """Existing verified records, separated before scaling or forming windows."""
    subsets = [training_prefix(r, n) for r, n in zip(records, lengths, strict=True)]
    if span < 1 or any(n % span for n in lengths):
        raise ValueError("each site must contain whole blocks")
    dz = records[0][1]["dz"][0, 0]
    for record in records:
        np.testing.assert_array_equal(record[1]["dz"][0, 0], dz)
        if not np.all(record[1]["ok_freeze_cwrr"]) or np.any(record[1]["frozen"]):
            raise ValueError("requires OK_FREEZE_CWRR with ice-free soil")
    train = join([s for s, _ in subsets])
    starts = np.arange(0, sum(lengths), span)
    samples = windows(train, starts, span)
    first = np.isin(starts, np.cumsum((0, *lengths[:-1])))
    return train, scales(subsets), dz, Blocks(samples, first)


def connections(blocks, group):
    """A resets each block, B cuts adjoints, C propagates both."""
    if group not in ("A", "B", "C"):
        raise ValueError("expected group A, B or C")
    reset = np.ones_like(blocks.first) if group == "A" else blocks.first
    cut = np.full_like(blocks.first, group == "B")
    return reset, cut


def terms(norm, counts, n, target, q, out):
    """Additive version of decoder_learning.loss for equal-size segments."""
    diff = jnp.where(target.mask, q - target.proposal, 0.0)
    total = optax.huber_loss(diff / norm.network.channels).sum(axis=(0, 1))
    flux = (total / jnp.maximum(counts, 1)).sum() / jnp.maximum(jnp.sum(counts > 0), 1)

    def mean(x):
        return optax.huber_loss(x).mean() / n

    cumulative = mean(jnp.cumsum(diff[..., 1:11], axis=1) / norm.cumulative)
    state = (
        mean((out.soil.mc - target.mc) / norm.mc)
        + mean((out.soil.us.sum(-1) - target.supply) / norm.supply)
        + mean((out.limit - target.limit) / norm.limit)
        + mean((out.runoff - target.runoff) / norm.runoff)
        + mean((out.drain - target.drain) / norm.drain)
    ) / 5
    return jnp.stack([flux, cumulative, state])


def objective(p, norm, dz, samples, links, *, remat=False):
    """One scalar over all days. A stop never changes the primal state."""
    counts = samples.target.mask.sum(axis=(0, 1, 2))
    n = samples.days.net.shape[0]

    def segment(state, row):
        block, reset, cut = row
        start = jax.tree.map(lambda a, b: jnp.where(reset, a, b), block.dawn, state)
        start = jax.tree.map(lambda x: jnp.where(cut, jax.lax.stop_gradient(x), x), start)
        end, (q, out) = rollout(p, norm.network, dz, start, block.days, paper_ledger=True)
        contributions = terms(norm, counts, n, block.target, q, out)
        trace = Trace(start, end, contributions, jnp.max(abs(out.balance)), (~out.feasible).sum())
        return end, trace

    if remat:
        segment = jax.checkpoint(segment, prevent_cse=False)
    initial = jax.tree.map(lambda x: x[0], samples.dawn)
    _, trace = jax.lax.scan(segment, initial, (samples, *links))
    flux, cumulative, state = trace.terms.sum(axis=0)
    return (flux + cumulative + 2 * state) / 4, trace


def optimizer(rate, *, remat=False):
    """One shared Adam step after summing losses and clipping the full gradient once."""
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))
    differentiate = jax.value_and_grad(objective, has_aux=True)

    def update(p, moments, norm, dz, samples, links):
        (value, trace), grad = differentiate(p, norm, dz, samples, links, remat=remat)
        delta, moments = opt.update(grad, moments, p)
        params = optax.apply_updates(p, delta)
        stats = jnp.concatenate(
            (
                jnp.stack([value, optax.global_norm(grad)]),
                trace.terms.sum(axis=0),
                jnp.stack([trace.balance.max(), trace.failures.sum()]),
            )
        )
        return params, moments, stats

    return opt, jax.jit(update)
