"""Development data, train-only normalizers and recurrent water losses."""

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_orchidee.sechiba import hydrol as hy

from .causal_water import Soil
from .decoder_weather import weather
from .delivery_capture import sha, verify
from .stage_replay import load, validate
from .water_decoder import Dawn, Day, Scale, Scaling, batch
from .water_ledger import Labels


class Truth(NamedTuple):
    proposal: object
    mask: object
    mc: object
    supply: object
    limit: object
    runoff: object
    drain: object


class Sample(NamedTuple):
    dawn: Dawn
    days: Day
    target: Truth


class Scales(NamedTuple):
    network: Scaling
    mc: object
    supply: object
    limit: object
    runoff: object
    drain: object
    cumulative: object


def load_site(source, site):
    """Only the audited stage archives, used as development cases."""
    folder = source / (site + "-boundary")
    f, info = load(folder, site)
    net, _ = validate(f)
    check = json.loads((source / "verified/run.json").read_bytes())["sites"][site]
    verify(sha((folder / "run.json").read_bytes()) == check["capture"], "capture manifest")
    path = source / "verified" / (site + ".npz")
    verify(sha(path.read_bytes()) == check["labels"], "water labels")
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(f["istp"], z["istp"])
        labels = Labels(*(z[key] for key in Labels._fields))
    dawn = Dawn(Soil(*(f[k][:, 0] for k in ("inlet_mc", "inlet_roots", "inlet_us"))), f["limit"][:, 0])
    days = Day(weather(f), net, f["transpir"], f["potential"], f["frac_bare"], f["vegtot"])
    mask = np.ones(labels.proposal.shape, dtype=bool)
    mask[..., 0], mask[..., 12] = labels.alpha_mask, labels.b_mask
    target = Truth(labels.proposal, mask, f["final_mc"], f["end_humrel"], f["limit_out"], f["runoff"], f["drain"])
    return (
        Sample(dawn, days, target),
        f,
        labels,
        dict(
            capture=check["capture"],
            labels=check["labels"],
            restart=info["checkpoint_sha256"],
            frames=info["frames"],
            forcing=info["forcing_sha256"],
            clock=info["initial_clock"],
            deck=info["deck_sha256"],
            days=info["days"],
        ),
    )


def join(samples):
    return jax.tree.map(lambda *v: np.concatenate(v), *samples)


def scales(training):
    """One entry per training site. No held-out data or per-day statistics at evaluation."""
    sample = join([item[0] for item in training])
    x, t = sample.days, sample.target
    mc = np.concatenate([item[1]["inlet_mc"] for item in training])
    sink = np.concatenate([item[1]["sink"] for item in training])
    live = np.concatenate((mc, sink, x.net[..., None], x.potential[..., None]), axis=-1)
    state = np.column_stack((*sample.dawn.soil, sample.dawn.limit))

    def standard(a):
        a = a.reshape(-1, a.shape[-1])
        s = a.std(axis=0)
        return Scale(a.mean(axis=0), np.where(s > 1e-12, s, 1.0))

    def rms(a):
        v = np.sqrt(np.mean(np.square(a), axis=(0, 1)))
        return np.where(v > 0, v, 1.0)

    counts = t.mask.sum(axis=(0, 1))
    verify(np.all(counts > 0), "unidentified training channel")
    scale = np.sqrt(np.where(t.mask, t.proposal**2, 0.0).sum(axis=(0, 1)) / counts)
    verify(np.all(scale > 0), "zero channel scale")
    network = Scaling(standard(x.weather), standard(state), standard(live), scale)
    return Scales(
        network,
        rms(t.mc - hy.USDA_MCW[1]),
        rms(t.supply),
        rms(t.limit),
        rms(t.runoff),
        rms(t.drain),
        rms(np.cumsum(t.proposal[..., 1:11], axis=1)),
    )


def windows(data, starts, length):
    """Gather consecutive days after choosing starts within sites. No later recorded dawn is passed."""
    ix = starts[:, None] + np.arange(length)
    return Sample(
        jax.tree.map(lambda a: a[starts], data.dawn),
        jax.tree.map(lambda a: a[ix], data.days),
        jax.tree.map(lambda a: a[ix], data.target),
    )


def start_table(lengths, length):
    tables = []
    offset = 0
    for n in lengths:
        verify(1 <= length <= n, "window outside site")
        tables.append(offset + np.arange(n - length + 1))
        offset += n
    return np.concatenate(tables)


def loss(p, norm, dz, sample, *, paper_ledger=False):
    """Means by valid channel, then equal group weights. Never differentiate the binary switches."""
    q, out = batch(p, norm.network, dz, sample.dawn, sample.days, paper_ledger=paper_ledger)
    t = sample.target
    diff = jnp.where(t.mask, q - t.proposal, 0.0)
    err = optax.huber_loss(diff / norm.network.channels)
    counts = t.mask.sum(axis=(0, 1, 2))
    each = err.sum(axis=(0, 1, 2)) / jnp.maximum(counts, 1)
    flux = each.sum() / jnp.maximum(jnp.sum(counts > 0), 1)

    def mean(a):
        return optax.huber_loss(a).mean()

    cumulative = mean(jnp.cumsum(diff[..., 1:11], axis=2) / norm.cumulative)
    state = jnp.stack(
        (
            mean((out.soil.mc - t.mc) / norm.mc),
            mean((out.soil.us.sum(-1) - t.supply) / norm.supply),
            mean((out.limit - t.limit) / norm.limit),
            mean((out.runoff - t.runoff) / norm.runoff),
            mean((out.drain - t.drain) / norm.drain),
        )
    ).mean()
    value = ((flux + cumulative) / 2 + state) / 2
    checks = jnp.stack((flux, cumulative, state, jnp.max(jnp.abs(out.balance)), (~out.feasible).sum()))
    return value, checks
