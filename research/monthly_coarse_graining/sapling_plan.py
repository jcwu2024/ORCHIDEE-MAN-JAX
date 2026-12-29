"""D14 immutable scientific inputs, independent seed identity and three training clocks."""

import math
from dataclasses import dataclass

import numpy as np

from . import forge_pool as pool
from . import replicate_plan as d13
from .delivery_capture import verify

TAG = "hybrid-sapling-8b333478"
PROTOCOL = "32f8dcb89c445b0b718373651392bd8b7ac7a1622bc7b9f904a52e39c3c547ad"
RT = d13.prior.RT
TP = RT / "transfer" / TAG
OUT = RT / "outputs/research" / TAG
WP = RT / "worktrees" / TAG
TRAINING_SOURCE = "91b9c7550e8eeeb20dfc1b5fbaf4e49bba083853"
PINS = {
    ("intraday", 17): "f605ada5c08d756e9276cb93fd5f5668181df2e5c600ba1a948eb66d7be7b080",
    ("intraday", 71): "05fb52622c2e62dae259aa1fe62fb6da921ecb333d4fe2fd13056e42c3d85f83",
    ("m96", 17): "485f50e86123ed17e495f88ce151468d51654beab7833c826b0be75c5ad385be",
    ("m96", 71): "f17c1f9053ba82594ed49a39295626bdef654c4a1e59c005860fb78f036cc1da",
}
SIZES = {"m96": (24, 96, 78312), "intraday": (24, 96, 80616), "wide": (48, 200, 288040), "wideatt": (48, 200, 297256)}
RATES = {"P": (0.002, 0.001, 0.0005), "J": (1e-4,), "A": (1e-4,), "F": (1e-4, 1e-4)}


@dataclass(frozen=True)
class Stage:
    phase: str
    epoch: int
    years: int
    detach_days: int
    step_years: int
    batch: int
    rate: float
    shuffle: int

    @property
    def opportunities(self):
        return math.ceil(363 / self.batch) * (self.years // self.step_years)

    def order(self):
        names = sorted(pool.pool())
        perm = np.random.Generator(np.random.PCG64(self.shuffle)).permutation(names).tolist()
        return [perm[k : k + self.batch] for k in range(0, len(perm), self.batch)]


def stage(phase, epoch=1):
    verify(phase in RATES and type(epoch) is int and 1 <= epoch <= len(RATES[phase]), "stage or round")
    years, chunk, n, batch, _ = pool.STAGES["F" if phase == "A" else phase]
    interval = 5 if phase == "A" else n * chunk // 365
    seed = 20261228 + 1000 * ("P", "J", "F", "A").index(phase) + epoch - 1
    return Stage(phase, epoch, years, chunk, interval, batch, RATES[phase][epoch - 1], seed)


def curriculum():
    return [stage(s, e + 1) for s, rates in RATES.items() for e in range(len(rates))]


def strength(phase, end_year, enabled):
    """Multiplier before averaging the annual objective. One application per complete window."""
    verify(phase in ("A", "F", "J") and 1 <= end_year <= stage(phase).years, "joint range")
    return float(enabled and phase in ("A", "F") and end_year % 5 == 0)


def sample(phase, size, tail=False):
    order = stage(phase).order()
    if tail:
        verify(size == len(order[-1]), "original tail only")
        return order[-1]
    verify(1 <= size <= 16, "small probe only")
    return sum(order, [])[:size]


def initialize(arm, seed):
    import jax
    import jax.numpy as jnp

    from . import multisoil_net, rooted_boundary

    width, memory, count = SIZES[arm]
    p = multisoil_net.initialize(rooted_boundary.initialize(seed, width, memory), seed)
    if arm in ("intraday", "wideatt"):
        qkv = np.random.default_rng(seed + 19531).standard_normal((width, 3 * width)) / np.sqrt(width)
        p["intraday"] = (jnp.asarray(qkv), jnp.zeros((width, width), dtype=qkv.dtype))
    verify(sum(x.size for x in jax.tree.leaves(p)) == count, "network size")
    return p
