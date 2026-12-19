"""Native ENERBIL local step for one active PFT14, without snow or flood.

All fields are scalar; pressure is hPa, temperatures K, timestep is 1800 s,
water fluxes mm/step and energy fluxes W/m2. Soil coefficients are the values
entering this step, not the values produced by this step's THERMOSOIL call.
"""

from typing import NamedTuple

import jax.numpy as jnp

from jax_orchidee.sechiba import enerbil as en


class EnergyInputs(NamedTuple):
    temp_sol: object
    lwdown: object
    swnet: object
    pb: object
    emis: object
    epot_air: object
    petAcoef: object
    petBcoef: object
    qair: object
    peqAcoef: object
    peqBcoef: object
    soilflx: object
    rau: object
    u: object
    v: object
    q_cdrag: object
    vbeta: object
    vbeta_pft: object
    valpha: object
    vbeta1: object
    vbeta2: object
    vbeta3: object
    vbeta3pot: object
    vbeta4: object
    vbeta4_pft: object
    vbeta5: object
    soilcap: object
    veget_max: object


class EnergyResult(NamedTuple):
    temp_sol: object
    qsurf: object
    qair: object
    epot_air: object
    qsol_sat_new: object
    evapot: object
    evapot_penm: object
    bare: object
    bare_pft: object
    wet: object
    transpir: object
    transpot: object
    snow: object
    flood: object
    vevapp: object
    netrad: object
    fluxlat: object
    fluxsens: object
    lwup: object
    lwnet: object
    tsol_rad: object
    energy_residual: object
    water_residual: object


def driver_air(temp_air, zlev, qair):
    """Non-WATCHOUT, non-relaxation driver coefficients (not a generic driver)."""
    air = en.dim2_driver_non_watchout_energy_coupling_inputs(
        jnp.atleast_1d(temp_air), jnp.atleast_1d(zlev), jnp.atleast_1d(qair)
    )
    return {k: value[0] for k, value in air.items()}


def inputs_from_frame(fields, day, half_hour):
    """Read one *validation-only* native precall frame from compact_capture.

    Autonomous callers instead construct EnergyInputs from their own state,
    forcing, thermal memory, and current DIFFUCO output.
    """
    import numpy as np

    def field(name):
        return np.asarray(fields["energy__" + name][day, half_hour])

    ok = field("ok_laidev").reshape(-1)
    if ok.size < 14 or ok[13] or float(field("dt_sechiba").reshape(-1)[0]) != 1800.0:
        raise ValueError("frame outside the fixed OK_LAIDEV=False, 1800-second path")
    veg = field("veget_max").reshape(-1)
    if veg.size < 14 or np.any(np.delete(veg, (0, 13)) != 0):
        raise ValueError("frame has another active PFT")
    pft_names = {"vbeta_pft", "vbeta2", "vbeta3", "vbeta3pot", "vbeta4_pft", "veget_max"}
    values = {}
    for name in EnergyInputs._fields:
        x = field(name).reshape(-1)
        if name in pft_names:
            values[name] = x[13]
        elif x.size == 1:
            values[name] = x[0]
        else:
            raise ValueError(f"invalid scalar frame field {name}")
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite frame input")
    if values["temp_sol"] < 273.15 or values["vbeta5"] != 0:
        raise ValueError("frame outside the warm no-flood domain")
    if "energy__snowdz" in fields and np.any(field("snowdz") != 0):
        raise ValueError("frame contains snow")
    return EnergyInputs(**values)


def compare_boundary(fields):
    """Compare every in-domain captured native input/output pair, recording exclusions.

    This validation-only helper compiles a batched local ENERBIL kernel; enforce
    the caller's CPU and memory budget before invoking it. No captured exit is
    supplied to the prediction. Errors are maxima in each native output unit.
    """
    import jax
    import numpy as np

    shape = np.asarray(fields["energy__temp_sol"]).shape
    if len(shape) < 2 or shape[1] != 48:
        raise ValueError("expected [days,48,...] input clock")
    samples, positions, excluded = [], [], []
    for day in range(shape[0]):
        for half in range(48):
            try:
                samples.append(inputs_from_frame(fields, day, half))
                positions.append((day, half))
            except ValueError as exc:
                excluded.append(dict(day=day + 1, half_hour=half + 1, reason=str(exc)))
    if not samples:
        raise ValueError("no frames inside the declared domain")
    batch = jax.tree.map(lambda *x: np.asarray(x), *samples)
    output = jax.device_get(jax.jit(jax.vmap(step))(batch))
    mapping = {
        "temp_sol": ("surftemp", "temp_sol_new", False),
        "qair": ("surftemp", "qair_new", False),
        "epot_air": ("surftemp", "epot_air_new", False),
        "qsol_sat_new": ("surftemp", "qsol_sat_new", False),
        "qsurf": ("flux", "qsurf", False),
        "evapot": ("flux", "evapot", False),
        "evapot_penm": ("evapot_corr", "evapot_corr", False),
        "bare": ("evapveg_grid", "vevapnu", False),
        "snow": ("evapveg_grid", "vevapsno", False),
        "flood": ("evapveg_grid", "vevapflo", False),
        "bare_pft": ("evapveg_pft", "vevapnu_pft", True),
        "wet": ("evapveg_pft", "vevapwet", True),
        "transpir": ("evapveg_pft", "transpir", True),
        "transpot": ("evapveg_pft", "transpot", True),
        "vevapp": ("flux", "vevapp", False),
        "netrad": ("flux", "netrad", False),
        "fluxlat": ("flux", "fluxlat", False),
        "fluxsens": ("flux", "fluxsens", False),
        "lwup": ("flux", "lwup", False),
        "lwnet": ("flux", "lwnet", False),
        "tsol_rad": ("flux", "tsol_rad", False),
    }
    errors = {}
    for name, (group, native_name, pft) in mapping.items():
        arr = np.asarray(fields[f"energy__out_{group}_{native_name}"])
        target = np.asarray([arr[d, h].reshape(-1)[13 if pft else 0] for d, h in positions])
        observed = np.asarray(getattr(output, name))
        if not np.isfinite(target).all() or not np.isfinite(observed).all():
            raise ValueError(f"nonfinite comparison output {name}")
        errors[name] = float(np.max(np.abs(observed - target)))
    return dict(
        frames_total=shape[0] * 48,
        frames_compared=len(positions),
        excluded=excluded,
        max_abs=errors,
        max_abs_energy_residual=float(np.max(np.abs(output.energy_residual))),
        max_abs_water_residual=float(np.max(np.abs(output.water_residual))),
    )


def _warm_step(**a):
    """Follow ENERBIL 480–551 with a branch-safe humidity readout.

    enerbil.f90, enerbil_surftemp 1225–1240, evaluates the ratio only for
    nonzero exchange. A select *after* division leaves a 0/0 derivative
    in reverse mode on dry nights. Use the same EPSILON test before dividing.
    """

    def take(names):
        return {k: a[k] for k in names.split()}

    b = en.enerbil_begin_local_diagnostics(**take("temp_sol temp_sol_pft lwdown swnet pb emis ok_laidev"))
    s = en.enerbil_surftemp_explicit_solve(
        **{
            k: getattr(b, k)
            for k in "psold psold_pft qsol_sat qsol_sat_pft pdqsold pdqsold_pft netrad netrad_pft".split()
        },
        **take(
            "emis epot_air petAcoef petBcoef qair peqAcoef peqBcoef soilflx soilflx_pft rau u v q_cdrag "
            "q_cdrag_pft vbeta vbeta_pft valpha vbeta1 vbeta5 soilcap soilcap_pft veget_max ok_laidev dt_sechiba"
        ),
    )
    fevap = s.lareva + s.larsub
    unchanged = jnp.abs(fevap) < jnp.finfo(fevap.dtype).eps
    speed = en._wind_speed(a["u"], a["v"], min_wind=0.1)
    zikq = 1.0 / (a["rau"] * speed * a["q_cdrag"])
    b1, b5 = a["vbeta1"], a["vbeta5"]
    evap = (1.0 - b1) * (1.0 - b5) * a["vbeta"]
    denom = en.CHALSU0 * (b1 * (1.0 - b5)) + en.CHALEV0 * (evap * a["valpha"] + b5)
    formula = zikq / jnp.where(unchanged, 1.0, denom) * fevap + s.qsol_sat_new
    qair = jnp.where(unchanged, a["qair"], formula)
    s = s._replace(qair_new=qair)
    air = dict(qair=qair, qsol_sat_new=s.qsol_sat_new)
    common = take("rau u v q_cdrag")
    vapor = take("vbeta1 vbeta5 dt_sechiba")
    flux = en.enerbil_flux_local_diagnostics(
        **common,
        **air,
        **vapor,
        **take("emis temp_sol vbeta valpha lwdown swnet"),
        epot_air=s.epot_air_new,
        psnew=s.psnew,
        temp_sol_new=s.temp_sol_new,
    )
    corr = en.enerbil_flux_evapot_corr(
        flux=flux,
        **common,
        **take("emis pb"),
        epot_air=s.epot_air_new,
        psnew=s.psnew,
    )
    grid = en.enerbil_evapveg_grid_fluxes(**common, **air, **vapor, **take("vbeta2 vbeta3 vbeta4"))
    pft = en.enerbil_evapveg_pft_fluxes(
        **common,
        **air,
        **vapor,
        **take("vbeta2 vbeta3 vbeta3pot vbeta4_pft veget_max q_cdrag_pft ok_laidev"),
        qsol_sat_new_pft=s.qsol_sat_new_pft,
    )
    return s, flux, grid, pft, corr


def step(i: EnergyInputs) -> EnergyResult:
    """Execute original local kernels with scalar grid and active-PFT inputs.

    The caller guarantees one active PFT14, no snow/flood, and OK_LAIDEV=False.
    vbeta1 remains an explicit input because DIFFUCO can change it for frost.
    The 2-slot array is bare and the active PFT; the physical PFT identity and
    parameters enter through the upstream DIFFUCO/C3 values. Only the grid
    surface temperature is prognostic in this fixed OK_LAIDEV=False branch.
    """

    def grid(x):
        return jnp.atleast_1d(x)

    def pft(x):
        return jnp.stack((jnp.zeros_like(jnp.asarray(x)), jnp.asarray(x)))[None, :]

    def duplicated(x):
        return jnp.broadcast_to(jnp.asarray(x), (1, 2))

    s, flux, ground, veg, corr = _warm_step(
        temp_sol=grid(i.temp_sol),
        temp_sol_pft=duplicated(i.temp_sol),
        lwdown=grid(i.lwdown),
        swnet=grid(i.swnet),
        pb=grid(i.pb),
        emis=grid(i.emis),
        ok_laidev=(False, False),
        epot_air=grid(i.epot_air),
        petAcoef=grid(i.petAcoef),
        petBcoef=grid(i.petBcoef),
        qair=grid(i.qair),
        peqAcoef=grid(i.peqAcoef),
        peqBcoef=grid(i.peqBcoef),
        soilflx=grid(i.soilflx),
        soilflx_pft=duplicated(i.soilflx),
        rau=grid(i.rau),
        u=grid(i.u),
        v=grid(i.v),
        q_cdrag=grid(i.q_cdrag),
        q_cdrag_pft=duplicated(i.q_cdrag),
        vbeta=grid(i.vbeta),
        vbeta_pft=pft(i.vbeta_pft),
        valpha=grid(i.valpha),
        vbeta1=grid(i.vbeta1),
        vbeta2=pft(i.vbeta2),
        vbeta3=pft(i.vbeta3),
        vbeta3pot=pft(i.vbeta3pot),
        vbeta4=grid(i.vbeta4),
        vbeta4_pft=pft(i.vbeta4_pft),
        vbeta5=grid(i.vbeta5),
        soilcap=grid(i.soilcap),
        soilcap_pft=duplicated(i.soilcap),
        veget_max=pft(i.veget_max),
        dt_sechiba=1800.0,
    )
    temp = s.temp_sol_new[0]
    energy = flux.netrad[0] - flux.fluxsens[0] - flux.fluxlat[0] + i.soilflx - i.soilcap * (temp - i.temp_sol) / 1800.0
    total = ground.vevapsno[0] + ground.vevapnu[0] + ground.vevapflo[0] + veg.vevapwet[0, 1] + veg.transpir[0, 1]
    return EnergyResult(
        temp_sol=temp,
        qsurf=flux.qsurf[0],
        qair=s.qair_new[0],
        epot_air=s.epot_air_new[0],
        qsol_sat_new=s.qsol_sat_new[0],
        evapot=flux.evapot[0],
        evapot_penm=corr.evapot_corr[0],
        bare=ground.vevapnu[0],
        bare_pft=veg.vevapnu_pft[0, 1],
        wet=veg.vevapwet[0, 1],
        transpir=veg.transpir[0, 1],
        transpot=veg.transpot[0, 1],
        snow=ground.vevapsno[0],
        flood=ground.vevapflo[0],
        vevapp=flux.vevapp[0],
        netrad=flux.netrad[0],
        fluxlat=flux.fluxlat[0],
        fluxsens=flux.fluxsens[0],
        lwup=flux.lwup[0],
        lwnet=flux.lwnet[0],
        tsol_rad=flux.tsol_rad[0],
        energy_residual=energy,
        water_residual=flux.vevapp[0] - total,
    )
