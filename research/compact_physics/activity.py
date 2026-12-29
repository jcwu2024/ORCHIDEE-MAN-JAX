"""Source-timed active layer and cryospheric carry for the unified column.

The old three-field Phase is readable for historical experiments. A new
calculation starts only at the empty paper column, never by inferring an
annual maximum or a liquid profile from a mid-run legacy checkpoint.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.sechiba import hydrol as hy
from jax_orchidee.stomate.soilcarbon_kernels import AltCalcDocResult, altcalc_doc
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import verify

from . import snow
from . import transition as tr


class State(NamedTuple):
    column: object
    liquid: object
    frozen: object
    active: AltCalcDocResult
    pack: snow.Pack

    @property
    def clock(self):
        return self.column.clock


class Days(NamedTuple):
    air: object
    met: object
    new_year: object
    end_clock: object
    dayno: object
    precip_snow: object


def initialize(site, ptn, maximum):
    """stomate_io 1227–1241, coupled 1192–1204. Only the public maximum restarts."""
    zero = jnp.zeros_like(maximum, dtype=jnp.int64)
    return altcalc_doc(ptn, site.heat.znt, maximum, zero, maximum, zero, jnp.ones_like(maximum, bool), firstcall=True)


def origin(site, column):
    verify(int(column.clock) == 0 and not np.any(column.plant.carbon), "empty origin required")
    phase = tr.warm_origin(column)
    # Imposed PFT14 and PFT1 have altmax=0 at the no-restart plant entry.
    active = initialize(site, column.fast.thermal.ptn, jnp.zeros((1, 2), dtype=jnp.float64))
    return State(*phase, active, snow.origin(site, column))


def update(site, ptn, state, dayno):
    """soilcarbon_leak 1166–1172, altcalc_DOC 2477–2576.

    TDEEP is the new 32-level PTN, zi_soil is zz_deep = znt, and the
    effective veget_mask_2d on this path includes both temperature slots.
    The source day is per interval, including the midnight interval.
    """
    return altcalc_doc(
        ptn,
        site.heat.znt,
        state.altmax,
        state.altmax_ind,
        state.altmax_lastyear,
        state.altmax_ind_lastyear,
        jnp.ones_like(state.altmax, bool),
        firstcall=False,
        dayno=dayno,
    )


def annual_roots(site, maximum):
    """hydrol_var_init 4097–4143, positive ALT cuts at strict znh < ALT.

    The full-depth precomputed profile is the normalized no-crop solution.
    Zero depth is *not* that solution. It uses the source unnormalized roots.
    """
    checkify.check(jnp.isfinite(maximum) & (maximum >= 0), "bad public altmax")
    roots = hy.hydrol_nroot_from_humcste(
        humcste=jnp.array([0.8], dtype=site.water.dz.dtype),
        dz_mm=site.water.dz,
        zz_mm=site.water.zz,
        altmax=maximum.reshape(1, 1),
        ok_pc=False,
        ok_leak=True,
    )[0, 0]
    full = maximum > site.water.zz[-1] / 1000.0
    checkify.check(~full | jnp.all(jnp.abs(roots - site.initial_roots) < 1e-12), "full-depth nroot")
    return jnp.where(full, site.initial_roots, roots)


def winter_inlet(pack, fast):
    """Require the actual three layers and the coupled THERMOSOIL end state.

    explicitsnow_initialize/finalize 73–86/581–585, hydrol 1737–1740,
    thermosoil 655–657,700–714,1128–1140. Never infer layers from SWE.
    """
    thermal = fast.thermal
    occupied = jnp.any(pack.snowdz > 0, axis=1)
    return (
        snow.consistent(pack, fast.surface)
        & jnp.all(occupied == (pack.snow > 0))
        & jnp.all(pack.gtemp == thermal.ptn[:, 0, 1])
        & jnp.all(jnp.isfinite(thermal.cgrnd_snow))
        & jnp.all(jnp.isfinite(thermal.dgrnd_snow))
        & jnp.all(jnp.isfinite(thermal.lambda_snow))
        & jnp.all(jnp.isfinite(thermal.soilcap) & (thermal.soilcap > 0))
        & jnp.all(jnp.isfinite(thermal.soilflx))
        & jnp.all(~occupied | (fast.ground_temperature <= 273.15))
    )


def annual(site, state, pb):
    """Rebuild only the annual fields. Carry snow, soil, US and HUMREL together."""
    checkify.check(winter_inlet(state.pack, state.column.fast), "inconsistent annual snow/heat restart")
    alt = state.active.altmax
    roots = annual_roots(site, alt[0, 1])
    refreshed = tr.annual(site, state, pb, roots=roots)
    return refreshed._replace(active=initialize(site, refreshed.column.fast.thermal.ptn, alt))


def restore(fields, clock, prototype, *, within_day=False):
    """Decode an authenticated numeric checkpoint against the bound cold schema."""
    schema = pkg.flatten(prototype)
    verify(set(fields) == set(schema) and clock > 0 and bool(clock % 48) == within_day, "restart schema or clock")
    for k, a in fields.items():
        verify(a.shape == schema[k].shape and a.dtype == schema[k].dtype and np.isfinite(a).all(), "schema " + k)
    phase = pkg.rebuild({k: v for k, v in fields.items() if not k.startswith(("active.", "pack."))})
    active = AltCalcDocResult(*(fields["active." + k] for k in AltCalcDocResult._fields))
    pack = snow.Pack(*(fields["pack." + k] for k in snow.Pack._fields))
    state = State(**phase, active=active, pack=pack)
    verify(bool(snow.consistent(pack, state.column.fast.surface)), "snow layers or cover")
    np.testing.assert_array_equal(pack.gtemp, state.column.fast.thermal.ptn[:, 0, 1])
    mc = state.column.fast.soil.soil.mc
    verify(
        int(state.clock) == clock
        and (state.liquid > 0).all()
        and (state.liquid <= mc).all()
        and (state.frozen >= 0).all()
        and (state.frozen <= 1).all(),
        "liquid, ice or source clock",
    )
    for k in active._fields:
        v = getattr(active, k)
        verify((v >= 0).all() and ("ind" not in k or (v <= 32).all()), "invalid " + k)
    verify((active.alt <= active.altmax).all(), "invalid maximum")
    return state
