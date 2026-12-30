"""The audit changes the disposition of three added diagnostics, never the physics.

No policy is the original strict path. The paper route requires a checked
materialized deck and per-step observations. See control.f90 215-244,
constantes_soil.f90 463-483 and hydrol.f90 6333-6391, 7392-7398, 9415-9483.
"""

from dataclasses import dataclass
from hashlib import sha256

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from jax_orchidee.driver.init import parse_run_def_bool

SWITCHES = dict(
    HYDROL_CWRR=True,
    OK_FREEZE=True,
    OK_FREEZE_CWRR=True,
    OK_EXPLICITSNOW=True,
    OK_FREEZE_THERMIX=True,
    OK_THERMODYNAMICAL_FREEZING=True,
    CHECK_CWRR=False,
    CHECK_CWRR2=False,
    CHECK_WATERBAL=False,
    CHECK_RIVERBAL=False,
    DO_IRRIGATION=False,
    DO_FULLIRR=False,
    DO_FLOODPLAINS=False,
    DO_PONDS=False,
    OK_PC=False,
    OK_LEAK=True,
    TIDES=False,
    PEAT_OCCUR=False,
)
CHANNELS = ("soil_balance", "snow_balance", "combined_balance")
LIMIT = 1e-8
# constantes_var.f90:174. This is independent of the added residual gate.
MIN_SECHIBA = 1e-8
FLAGS = {"OK_LAIDEV__00014": False, "OK_PEAT": False, "PEAT_HYDRO": True}
LAYOUT = ("NUMLAYERS", "LIQLAYERS", "PREF_SOIL_VEG__00014")


def switches(data):
    values = {}
    layout = {}
    for line in data.decode().splitlines():
        name, sep, value = line.split("#", 1)[0].partition("=")
        name = name.strip().upper()
        if sep and name in SWITCHES:
            if name in values:
                raise ValueError("duplicate " + name)
            values[name] = parse_run_def_bool(value)
        if sep and (name in FLAGS or name in LAYOUT):
            if name in layout:
                raise ValueError("duplicate " + name)
            layout[name] = parse_run_def_bool(value) if name in FLAGS else float(value)
    if values != SWITCHES:
        raise ValueError("unverified source water switches " + str(values))
    # hydrol_soil:5717-5723,7180-7185. This binding is narrower than
    # the general source. Do not admit an unverified tile or number of layers.
    if layout != dict(FLAGS, NUMLAYERS=10, LIQLAYERS=10, PREF_SOIL_VEG__00014=4):
        raise ValueError("unverified source water layout " + str(layout))
    return values


@dataclass(frozen=True, init=False)
class PaperWater:
    deck: str
    source: bool

    def __init__(self, data, *, source):
        if type(source) is not bool:
            raise ValueError("explicit water mode required")
        switches(data)
        object.__setattr__(self, "deck", sha256(data).hexdigest())
        object.__setattr__(self, "source", source)


def residual(x, policy=None):
    """Only the monitored soil, snow and combined residuals use this decision."""
    if policy is not None and type(policy) is not PaperWater:
        raise ValueError("require verified water contract")
    if policy is not None and policy.source:
        return np.isfinite(x) if isinstance(x, np.ndarray) else jnp.isfinite(x)
    return abs(x) < LIMIT


def finite(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))


def infiltration_ok(total, flux, xp=jnp):
    """hydrol_soil_infilt 7581-7588. Fatal even when CHECK_CWRR2 is off."""
    valid = xp.isfinite(total) & xp.isfinite(flux)
    return xp.all(valid & (total >= -MIN_SECHIBA) & (total <= flux + MIN_SECHIBA))


def defect(e, f, g, rhs, x, xp=jnp):
    """Actual three-diagonal equation residual in mm, with no boundary wrap."""
    center = f * x - rhs
    lower = xp.concatenate((xp.zeros_like(x[:1]), e[1:] * x[:-1]))
    upper = xp.concatenate((g[:-1] * x[1:], xp.zeros_like(x[:1])))
    return xp.max(xp.abs(center + lower + upper))


def system(tile, dummy, ice, mcr, mcs):
    """Read both solves. The dummy second equation is conditional in HYDROL."""
    total, flux = tile.infilt.infilt_tot, tile.surface.flux_infilt
    checkify.check(infiltration_ok(total, flux), "hydrol_soil_infilt: invalid infilt_tot")
    a, r, c = tile.setup, tile.solve, tile.coef_after_infilt
    main = defect(a.e[0], a.f[0], a.g1[0], r.rhs[0], r.mcl_after_tridiag[0])

    def secondary(matrix, solution):
        return defect(*(v[0, :, 0] for v in (matrix.e, matrix.f, matrix.g1, matrix.rhs, solution.mcl)))

    repeat = secondary(dummy.saved, dummy.first)
    alternate = secondary(dummy.residual_equations, dummy.second)
    enabled = dummy.resolv_alt[0, 0]
    peak = jnp.maximum(main, jnp.maximum(repeat, jnp.where(enabled, alternate, 0.0)))
    checkify.check(
        (peak < LIMIT)
        & finite((r.bet, r.gam, dummy.first, dummy.second))
        & jnp.all(r.bet != 0)
        & jnp.all(dummy.first.bet != 0)
        & (~enabled | jnp.all(dummy.second.bet != 0)),
        "failed normal or dummy CWRR solve",
    )
    return dict(
        e=a.e[0],
        f=a.f[0],
        g=a.g1[0],
        rhs=r.rhs[0],
        tri=r.mcl_after_tridiag[0],
        mc=tile.infilt.mc[0],
        ice=ice,
        liquid=tile.mclint_for_flux[0],
        top=tile.surface.flux_top[0],
        k=c.k[0, -1],
        a=c.a[0, -1],
        b=c.b[0, -1],
        mcr=mcr[0],
        mcs=mcs[0],
        bin=c.bin_i[0],
        defect=peak,
        infilt_tot=total[0],
        flux_infilt=flux[0],
    )


def observations(day, d):
    """Every residual and system, plus the exact physical inlet of the first event per day."""
    if d["before"]["pack"].snow_nobio.shape[-1] != 1:
        raise ValueError("explicitsnow_main:447-452 requires one non-vegetated slot")
    warning = jnp.any(jnp.stack([jnp.abs(d[k]) >= LIMIT for k in CHANNELS]), axis=0)
    idx = jnp.argmax(warning)
    sample = jax.tree.map(lambda x: x[idx], d["before"])
    return dict(
        balances={k: d[k] for k in CHANNELS},
        system=d["matrix"],
        terms={
            k: d[k]
            for k in (
                "rootsink",
                "init_drain",
                "check_tr",
                "corrected",
                "correction",
                "drainage",
                "runoff",
                "potential_sub",
                "snow_mass",
                "previous_snow",
                "melt",
                "vevapsno",
                "subsinksoil",
                "canopy_balance",
                "evap_balance",
                "energy_balance",
                "throughfall",
                "ae",
                "ground",
            )
        },
        snowfall=day.precip_snow,
        before=sample,
        selected=idx + 1,
    )
