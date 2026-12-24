"""Mineral material inputs for the opt-in M96 soil-conditioned network."""

import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.sechiba import thermosoil as th

from . import compact_water

TEXTURES = compact_water.TEXTURES

CHANNELS = ("ks", "avan", "nvan", "mcr", "mcs", "mcf", "mcw", "quartz", "dry_solid_capacity")
# Mineral, not peat. SMCMAX_USDA and USDA_MCS describe the same saturated mineral fraction.
_TABLE = np.stack(
    (
        hy.USDA_KS,
        hy.USDA_AVAN,
        hy.USDA_NVAN,
        hy.USDA_MCR,
        hy.USDA_MCS,
        hy.USDA_MCF,
        hy.USDA_MCW,
        th.QZ_USDA,
        th.SO_CAPA_DRY_NS_USDA,
    ),
    axis=1,
)
if not np.array_equal(hy.USDA_MCS, th.SMCMAX_USDA) or any(hy.USDA_PCENT[i - 1] != 0.8 for i in TEXTURES):
    raise ValueError("review mineral porosity and root stress assumptions")
if not np.isfinite(_TABLE).all() or not (0 < _TABLE).all():
    raise ValueError("invalid mineral inputs")
# Fixed physical reference and scales. No fitted statistics from station data.
_LOG = np.arange(len(CHANNELS)) < 2
_SCALE = (4.0, 2.0, 1.0, 0.05, 0.05, 0.20, 0.06, 0.75, 2.5e5)


def admitted(njsc):
    code = jnp.asarray(njsc)
    if code.shape != (1,) or not jnp.issubdtype(code.dtype, jnp.integer):
        raise ValueError("expected one integer USDA code with shape (1,)")
    return jnp.any(code[0] == jnp.asarray(TEXTURES))


def properties(njsc):
    """Single mineral column, in source units. Throw the checkify error before use."""
    checkify.check(admitted(njsc), "unsupported mineral texture {code}", code=jnp.asarray(njsc)[0])
    return jnp.asarray(_TABLE)[jnp.asarray(njsc)[0].astype(jnp.int32) - 1]


def features(njsc):
    """Center at USDA2 and log-scale conductivity and van Genuchten alpha."""
    raw = properties(njsc)
    reference = jnp.asarray(_TABLE[1])
    delta = raw - reference
    return jnp.where(jnp.asarray(_LOG), jnp.log1p(delta / reference), delta) / jnp.asarray(_SCALE)


def initialize(p, seed):
    """Project nine static inputs into all three recurrent gates and the daily decoder."""
    rng = np.random.default_rng(seed + 104729)
    size = p["input"][1].size + p["decoder"][1].size
    weights = rng.normal(size=(len(CHANNELS), size)) * (0.25 / np.sqrt(p["input"][0].shape[0] + len(CHANNELS)))
    return dict(p, soil=jnp.asarray(weights))


def condition(p, njsc):
    """Apply the two site-dependent offsets before the original M96 matrix operations."""
    if njsc is None:
        raise ValueError("m96_soil requires site.heat.njsc")
    shifts = features(njsc) @ p["soil"]
    gate, head = jnp.split(shifts, (p["input"][1].size,))
    inputs, bias = p["input"]
    decoder, offset = p["decoder"]
    return dict(p, input=(inputs, bias + gate), decoder=(decoder, offset + head))


def item(example, kind):
    """Extend a cold Example's conditional batch. Joint batches already retain the Site."""
    if example.case.seed is None:
        raise ValueError("expected a cold example")
    site = example.case.site
    if not compact_water.texture_matches(site.water, site.heat.njsc):
        raise ValueError("unsupported or inconsistent mineral texture")
    batch = example.item(kind)
    return (*batch, site.heat.njsc) if kind == "conditional" else batch
