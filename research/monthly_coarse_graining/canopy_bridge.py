"""Warm PFT14 source C3 resistance, transpiration and boundary recovery.

The canopy and beta functions are the physical layer. The recovery helpers
condition on recorded or supplied surface and water states. They do not
predict those states or solve the complete soil/energy model.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba import enerbil as en

from . import compact_exchange, compact_surface, compact_water


class Canopy(NamedTuple):
    gpp: object
    gsmean: object
    assimilate: object
    resistance: object
    rveget: object
    rstruct: object


class TranspirationBoundary(NamedTuple):
    speed_drag: object  # max(min_wind, wind) * q_cdrag, m s^-1
    zqsvegrap: object  # wet fraction, source max(0, store/capacity)
    vbeta23: object  # DIFFUCO_INTER transfer to transpiration
    vbeta2: object  # wet evaporation beta before DIFFUCO_COMB
    evap_bare_lim: object  # entering HYDROL bare evaporation limit
    qsatt: object  # old surface saturated humidity, kg kg^-1
    energy_exchange: object  # dt * (new saturation - new qair) * rho * speed_drag, mm


class Transpiration(NamedTuple):
    transpir: object
    transpot: object
    wet: object
    bare: object
    vbeta3: object
    vbeta3pot: object
    vbeta2: object
    vbeta4: object
    vbeta1: object
    vbeta: object
    cresist: object
    xxtemp: object
    toveg: object
    tosnow: object


class RecoveredAeroEnergy(NamedTuple):
    final_surface: object
    speed_drag: object
    qsatt: object
    qsol_sat_new: object
    qair_new: object
    energy_exchange: object


class EffectiveBetas(NamedTuple):
    wet: object
    bare: object
    transpir: object
    identifiable: object


def _daily_vector(value):
    return jnp.broadcast_to(jnp.asarray(value, dtype=jnp.float64), (48,))


def evaluate(site, plant, air, inundation, humrel, qsurf):
    """Original 20-layer C3 and resistances for one day's 48 inlet states.

    Uses the same inputs and original activity as daily_canopy.evaluate.
    GPP and gsmean keep native units; resistance, rveget and rstruct are
    s m^-1, before the configured rveg_pft factor. On inactive rows retain
    the original undefined resistance sentinel and rstruct constant.
    """
    p = site.exchange.parameters
    h, q = (jnp.asarray(v, dtype=jnp.float64) for v in (humrel, qsurf))
    if h.shape != (48,) or q.shape != (48,):
        raise ValueError("one day requires 48 half-hour entry humidities")
    sw, t, pb, ca = (jnp.asarray(getattr(air, k), dtype=h.dtype) for k in ("swdown", "temp_air", "pb", "ccanopy"))
    if any(v.shape != h.shape for v in (sw, t, pb, ca)):
        raise ValueError("one day requires 48 half-hour atmospheric inputs")
    lai, veget, growth, vmax = (_daily_vector(v) for v in (
        plant.lai, plant.veget, plant.temp_growth, site.heat.veget_max[0, 1],
    ))
    empty = jnp.zeros_like(h)
    activity = df.diffuco_trans_co2_activity(
        swdown=sw, humrel=h[:, None], veget=veget[:, None], veget_max=vmax[:, None], lai=lai[:, None],
        qsintveg=empty[:, None], qsintmax=empty[:, None], temp_growth=growth,
        tphoto_min=jnp.atleast_1d(p["tphoto_min"]), tphoto_max=jnp.atleast_1d(p["tphoto_max"]),
        ok_laidev=jnp.asarray([False]),
    ).assimilate[:, 0]

    # Every unselected C3 row gets finite, valid working operands, including
    # positive top/integrated stomatal conductance before the 1/g conversion.
    # The true source activity and inactive output defaults are reapplied
    # afterwards. The whole C3+resistance conversion is the original helper.
    def protect(value, dormant):
        return jnp.where(activity, value, dormant)

    active_t, active_pb = protect(t, 298.0), protect(pb, 1005.0)
    parameters = dict(p)
    parameters.update(
        ok_laidev=False,
        swdown=protect(sw, 500.0), qsurf=protect(q, 0.014),
        qsatt=df.diffuco_trans_co2_qsatt_explicit(t2m=active_t, pb=active_pb),
        t2m=active_t, pb=active_pb, wind=jnp.ones_like(h),
        temp_growth=protect(growth, (p["tphoto_min"] + p["tphoto_max"]) / 2),
        ca=protect(ca, 375.0), vcmax=protect(_daily_vector(plant.vcmax), 40.0),
        humrel=protect(h, 0.7), veget=protect(veget, 0.75), veget_max=protect(vmax, 1.0),
        lai=protect(lai, 1.5), qsintveg=empty, qsintmax=empty, vbeta23=empty,
        q_cdrag=empty, q_cdrag_pft=empty, arjv=protect(_daily_vector(site.arjv), 2.45),
        control_salinity=protect(_daily_vector(site.salt), 1.0),
        control_inudate=protect(_daily_vector(inundation), 1.0),
        dt_sechiba=site.exchange.dt, min_wind=site.exchange.min_wind,
    )
    out = df.diffuco_trans_co2_c3_pft_explicit(**parameters).output
    rveget = jnp.where(activity, out.rveget[:, 0], df.UNDEF_SECHIBA)
    rstruct = jnp.where(activity, out.rstruct[:, 0], p["rstruct_const"])
    return Canopy(
        jnp.where(activity, out.gpp[:, 0], 0.0), jnp.where(activity, out.gsmean[:, 0], 0.0), activity,
        rveget + rstruct, rveget, rstruct,
    )


def _pft(active):
    return jnp.stack((jnp.zeros_like(active), active), axis=-1)


def _capacity(site, plant):
    return _daily_vector(site.water.interception_capacity * plant.veget * plant.lai)


def boundary_from_state(site, plant, air, humrel, temp_sol_old, store_in, previous_rstruct,
                        speed_drag, evap_bare_lim, energy_exchange):
    """Original warm, natural PFT DIFFUCO_INTER on supplied daily states.

    Each varying input is (48,), with old temperature K, store mm, previous
    structure resistance s m^-1, speed_drag m s^-1, bare limit dimensionless
    and energy_exchange mm per step before the frost factor. Uses the
    source air density, interception capacity and strict storage/soil gates.
    """
    h, ts, store, old_r, drag, limit, exchange = tuple(map(_daily_vector, (
        humrel, temp_sol_old, store_in, previous_rstruct, speed_drag, evap_bare_lim, energy_exchange,
    )))
    veg = _daily_vector(plant.veget)
    capacity = _capacity(site, plant)
    qsatt = df.diffuco_qsatt_explicit(temp_sol=ts, pb=air.pb)
    rho = en.sechiba_air_density_from_pb_temp_air(air.pb, air.temp_air)
    # Thin scalar-column excerpt of diffuco_inter_explicit 3799–3825,
    # with the shared natural-vegetation speed*drag factor as an input.
    # Preserve source conditions including the strictly positive evaporation
    # estimate, storage comparison, and humrel >= MIN_SECHIBA.
    has_capacity = capacity > df.MIN_SECHIBA
    safe_capacity = jnp.where(has_capacity, capacity, 1.0)
    # A vectorized reciprocal multiply can round an exact store/capacity
    # self-division down one ulp. Restore the scalar source identity only
    # at exact positive equality, keeping the quotient's local derivative.
    wet_fraction = jnp.where(
        has_capacity & (store == capacity), 1.0 + (store - capacity) / safe_capacity, store / safe_capacity
    )
    z = jnp.where(has_capacity, jnp.maximum(0.0, wet_fraction), 0.0)
    active = (veg > df.MIN_SECHIBA) & (store > 0.0)
    wet = jnp.where(active, veg * z / (1.0 + drag * old_r), 0.0)
    estimate = site.exchange.dt * wet * drag * rho * (qsatt - air.qair)
    limit_active = active & (estimate > 0.0)
    ratio = jnp.where(limit_active, store / jnp.where(limit_active, estimate, 1.0), 0.0)
    limited = limit_active & (ratio < 1.0)
    transfer = jnp.where(limited & (h >= df.MIN_SECHIBA), jnp.maximum(wet - wet * ratio, 0.0), 0.0)
    wet = jnp.where(limited, wet * ratio, wet)
    return TranspirationBoundary(drag, z, transfer, wet, limit, qsatt, exchange)


def transpiration(site, plant, air, humrel, canopy, boundary):
    """Close source DIFFUCO_TRANSP_CO2 -> BARE -> COMB -> ENERBIL fluxes.

    Uses the current physical C3 resistance and explicit vector boundary
    quantities. `energy_exchange` is the signed ENERBIL amount *before*
    multiplying by (1-vbeta1), which is set here by DIFFUCO_COMB.
    All result vectors have shape (48,). Water fluxes are mm/half-hour.
    This is the admitted one-mineral-tile warm natural PFT14 branch with
    no flooding or snow evaporation before the dew/frost combination.
    """
    h = _daily_vector(humrel)
    vmax, veg, lai = (_daily_vector(v) for v in (site.heat.veget_max[0, 1], plant.veget, plant.lai))
    # diffuco_trans_co2_outputs_from_fvcb 3105–3114 (Fortran 2935–2969).
    c = 1.0 / (1.0 + boundary.speed_drag * (site.exchange.parameters["rveg_pft"] * canopy.resistance))
    c = jnp.where(canopy.assimilate, c, 0.0)
    z = boundary.zqsvegrap
    beta3 = vmax * (1.0 - z) * c + jnp.minimum(boundary.vbeta23, vmax * z * c)
    beta3 = jnp.where(canopy.assimilate & (h >= df.MIN_SECHIBA), beta3, 0.0)
    beta3pot = jnp.where(canopy.assimilate, jnp.maximum(0.0, vmax * c), 0.0)
    beta2, beta3_pft = _pft(boundary.vbeta2), _pft(beta3)

    # Original bare and combination kernels preserve strict dew/frost and
    # total-beta reset, including their dependence on the other betas.
    bare = df.diffuco_bare_cwrr_beta(boundary.evap_bare_lim, beta2, beta3_pft, _pft(vmax))
    comb = df.diffuco_comb_explicit(
        humrel=_pft(h), qair=air.qair, temp_air=air.temp_air, qsatt=boundary.qsatt,
        veget=_pft(veg), veget_max=_pft(vmax), lai=_pft(lai), tot_bare_soil=1.0 - veg,
        vbeta1=jnp.zeros_like(h), vbeta2=beta2, vbeta3=beta3_pft,
        vbeta4=bare.vbeta4, vbeta4_pft=bare.vbeta4_pft, qsintmax=_pft(_capacity(site, plant)),
    )
    # enerbil_evapveg, Fortran 1807–1833, grid natural vegetation and no
    # flood: xxtemp times the corresponding post-combination PFT beta.
    xxtemp = (1.0 - comb.vbeta1) * boundary.energy_exchange
    return Transpiration(
        xxtemp * comb.vbeta3[:, 1], xxtemp * beta3pot, xxtemp * comb.vbeta2[:, 1], xxtemp * comb.vbeta4,
        comb.vbeta3[:, 1], beta3pot, comb.vbeta2[:, 1], comb.vbeta4, comb.vbeta1, comb.vbeta, c, xxtemp,
        comb.toveg, comb.tosnow,
    )


def entering(first, exits):
    """Align an observed/predicted exit sequence with the next inlet."""
    return jnp.concatenate((jnp.atleast_1d(first), jnp.asarray(exits)[:-1]))


def recover_aero_energy(site, plant, air, qsurf, initial_surface, initial_temp_sol, temp_sol):
    """Conditional boundary recovery from known inlet qsurf and exit temperature.

    The only causal carry is the original source surface state. Use the
    case initial surface and advance across consecutive days; the day's
    plant height is the unchanged source state height. This label recovery
    calls the checked source CONDVEG step, so functionalize with checkify.
    The admitted non-relax DIM2 path has PEQ_A=0, PEQ_B=qair and analytically
    qair_new=qair. Reconstituting temperature increments from stored exits
    and using this identity can change floating-point roundoff.
    """
    old_temp = entering(initial_temp_sol, temp_sol)

    def step(surface, item):
        a, old, q = item
        aero = compact_exchange.aerodynamics(site.exchange, compact_exchange.AeroInputs(
            a.u, a.v, a.zlev, a.zlevuv, surface.z0m[0], surface.z0h[0], surface.roughheight[0],
            old, a.temp_air, a.pb, q, a.qair,
        ))
        after = compact_surface.compact_surface_step(
            _pft(jnp.atleast_1d(plant.veget)), site.heat.veget_max, _pft(jnp.atleast_1d(plant.lai)),
            _pft(jnp.atleast_1d(plant.height)), a.zlev[None], a.temp_air[None], a.pb[None],
            aero.u[None], aero.v[None], site.surface, snowdz=site.snow["snowdz"],
        ).next_state
        return after, (aero.speed * aero.q_cdrag, aero.rau)

    final, (drag, rho) = jax.lax.scan(step, initial_surface, (air, old_temp, qsurf))
    qsatt = df.diffuco_qsatt_explicit(temp_sol=old_temp, pb=air.pb)
    derivative = en.qsat_moisture_dev_qsatcalc(old_temp, air.pb)
    # Source ENERBIL_SURFTEMP 1197: qsat + (1/CP)*pdqsold*dtheta.
    delta = en.CP_AIR * jnp.asarray(temp_sol) - en.CP_AIR * old_temp
    qsat_new = qsatt + (1.0 / en.CP_AIR) * derivative * delta
    qair_new = air.qair
    exchange = site.exchange.dt * (qsat_new - qair_new) * rho * drag
    return RecoveredAeroEnergy(final, drag, qsatt, qsat_new, qair_new, exchange)


def recover_store(site, plant, air, initial_store, wet):
    """Replay the original canopy reservoir from known wet flux and rain.

    Returns day's final store and 48 inlet stores (mm). The observed wet
    flux conditions this reconstruction and is not independently predicted.
    """
    def step(store, item):
        rain, flux = item
        exchange = compact_water.WaterExchange(rain, flux, None, None, None, None, plant.veget, plant.lai)
        state = compact_water.WaterState(None, store, None, None)
        new, _, _ = compact_water.interception(site.water, state, exchange)
        return new, store

    return jax.lax.scan(step, initial_store, (air.precip_rain, wet))


def recover_effective_betas(xxtemp, wet, bare, transpir):
    """Observed post-COMB betas conditional on a nonzero energy exchange.

    `identifiable` is false where xxtemp is exactly zero; those stored fluxes
    do not identify any beta. The effective bare beta is not the underlying
    entering HYDROL limit, which can be clipped or reset by source gates.
    """
    scale = jnp.asarray(xxtemp)
    valid = scale != 0.0
    denominator = jnp.where(valid, scale, 1.0)
    values = tuple(jnp.where(valid, flux / denominator, 0.0) for flux in (wet, bare, transpir))
    return EffectiveBetas(*values, valid)


def _source_rows(matrix):
    return compact_exchange.ExchangeInputs(*jnp.asarray(matrix).T)


def _physical_inputs(site, plant, air, tide, rows, change):
    vcmax, h, q, store, prior, drag, limit, energy, old_temp = change
    plant = plant._replace(vcmax=vcmax)
    speed = jnp.maximum(site.exchange.min_wind, jnp.sqrt(rows.u * rows.u + rows.v * rows.v))
    y = evaluate(site, plant, air, tide, h, q)
    b = boundary_from_state(site, plant, air, h, old_temp, store, prior, speed * drag, limit, energy)
    z = transpiration(site, plant, air, h, y, b)
    return y, b, z


def _source(site, plant, air, tide, rows, change):
    from .compact_safe_c3 import exchange

    vcmax, h, q, store, prior, drag, limit, energy, old_temp = change
    rows = rows._replace(
        swdown=air.swdown, t2m=air.temp_air, pb=air.pb, ca=air.ccanopy, qair=air.qair,
        humrel=h, qsurf=q, qsintveg=store, qsintmax=_capacity(site, plant), rstruct=prior,
        q_cdrag=drag, evap_bare_lim=limit, temp_sol=old_temp,
        vcmax=_daily_vector(vcmax), lai=_daily_vector(plant.lai), veget=_daily_vector(plant.veget),
        temp_growth=_daily_vector(plant.temp_growth), arjv=_daily_vector(site.arjv),
        control_salinity=_daily_vector(site.salt), control_inudate=_daily_vector(tide),
        veget_max=_daily_vector(site.heat.veget_max[0, 1]), tot_bare_soil=1.0 - _daily_vector(plant.veget),
    )
    x = jax.vmap(exchange, in_axes=(None, 0))(site.exchange, rows)
    exchange_amount = (1.0 - x.vbeta1) * energy
    y = Canopy(x.gpp, x.gsmean, x.assimilate, x.rveget + x.rstruct, x.rveget, x.rstruct)
    z = Transpiration(
        exchange_amount * x.vbeta3, exchange_amount * x.vbeta3pot, exchange_amount * x.vbeta2,
        exchange_amount * x.vbeta4, x.vbeta3, x.vbeta3pot, x.vbeta2, x.vbeta4, x.vbeta1, x.vbeta, x.cresist,
        exchange_amount, (x.qsatt_surface < rows.qair) & (rows.t2m > df.TP_00),
        (x.qsatt_surface < rows.qair) & (rows.t2m <= df.TP_00),
    )
    return y, x.vbeta23, z


def _change(plant, rows, energy):
    return (jnp.asarray(plant.vcmax), rows.humrel, rows.qsurf, rows.qsintveg, rows.rstruct,
            rows.q_cdrag, rows.evap_bare_lim, jnp.asarray(energy), rows.temp_sol)


def _direction(change):
    return tuple(jnp.full_like(x, v) for x, v in zip(change, (0.05, 0.001, 0.0001, 0.001, 0.01, 0.0001, 0.001, 0.001, 0.01), strict=True))


def _projection(y, z):
    return jnp.stack((y.gpp, y.gsmean, jnp.where(y.assimilate, y.rveget / 1000, 0.0), y.rstruct / 1000,
                      z.vbeta3, z.vbeta3pot, z.wet, z.bare, z.transpir, z.transpot), axis=-1)


def _error(a, b, *, atol=1e-10, rtol=1e-10):
    import numpy as np

    a, b = np.asarray(a), np.asarray(b)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.shape != b.shape:
        raise ValueError("nonfinite or inconsistent boundary comparison")
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    passed = np.array_equal(a, b) if a.dtype == bool or b.dtype == bool else np.allclose(a, b, atol=atol, rtol=rtol)
    return dict(max_abs=float(d.max()), scaled=float(d.max() / max(1.0, float(np.abs(b).max()))), passed=bool(passed))


def _case(folder):
    import json

    from .compact_package import load

    metadata = json.loads((folder / "case.json").read_text())
    (site, initial, _, days, _, _), origin, _ = load(folder, metadata["runtime"], metadata["physics"])
    return site, initial, days, origin


def _development(base):
    """Only the two published development boundaries and audited drought days."""
    import numpy as np

    from . import daily_canopy

    for code in ("109", "359"):
        site, initial, days, origin = _case(base / "compact_20261219" / "cases" / code)
        folder = base / "compact_20261219" / "frames-v2" / code
        matrix, gpp, gs, active, clock, manifest = daily_canopy._boundary(folder)
        with np.load(folder / "boundary.npz", allow_pickle=False) as raw:
            target = {k: raw["exchange__" + k] for k in ("rveget", "rstruct", "vbeta1", "vbeta2", "vbeta3", "vbeta3pot", "vbeta4", "vbeta23")}
            target.update(gpp=gpp, gsmean=gs, assimilate=active)
            for k in ("transpir", "transpot", "vevapwet"):
                target["wet" if k == "vevapwet" else k] = raw["energy__out_evapveg_pft_" + k][..., 0, 13]
            target["bare"] = raw["energy__out_evapveg_grid_vevapnu"][..., 0]
            post_temp, qsat, qair = (raw["energy__out_surftemp_" + k][..., 0] for k in ("temp_sol_new", "qsol_sat_new", "qair_new"))
        yield code, site, initial, days, origin, matrix, target, clock, post_temp, qsat, qair, (0, 1), manifest["boundary"]
        if code == "109":
            indices, matrix, gpp, clock, stage = daily_canopy._drought(base / "annual_horizon_20261219" / "109-boundary")
            path = base / "annual_horizon_20261219" / "109-boundary" / "stages.npz"
            with np.load(path, allow_pickle=False) as raw:
                target = {k: raw[k][indices] for k in ("gpp", "wet", "bare", "transpir")}
                qsat, qair = raw["qsat_new"][indices], raw["qair"][indices]
            # Drought rows have true input drag/store/resistance and solution
            # humidity but not every post-C3 resistance or beta field.
            yield "109_drought", site, initial, days, origin, matrix, target, clock, None, qsat, qair, tuple(indices), stage["frames"]


def _day_args(site, initial, air, matrix, qsat, qair):
    import numpy as np

    rows = _source_rows(matrix)
    for name in ("lai", "veget", "vcmax", "temp_growth", "control_inudate"):
        np.testing.assert_array_equal(getattr(rows, name), np.full(48, getattr(rows, name)[0]))
    plant = initial.plant._replace(**{k: getattr(rows, k)[0] for k in ("lai", "veget", "vcmax", "temp_growth")})
    tide = rows.control_inudate[0]
    speed = jnp.maximum(site.exchange.min_wind, jnp.sqrt(rows.u * rows.u + rows.v * rows.v))
    energy = site.exchange.dt * (qsat - qair) * rows.rau * speed * rows.q_cdrag
    return site, plant, air, tide, rows, _change(plant, rows, energy)


def _timings(site, plant, air, tide, rows, change, physical_call, source_call):
    import statistics
    from time import perf_counter, process_time

    from .daily_canopy import evaluate as old_evaluate

    funcs = dict(
        daily_canopy=(jax.jit(old_evaluate), (site, plant, air, tide, change[1], change[2])),
        resistance=(jax.jit(evaluate), (site, plant, air, tide, change[1], change[2])),
        bridge=(physical_call, (site, plant, air, tide, rows, change)),
        full_exchange=(source_call, (site, plant, air, tide, rows, change)),
    )
    for fun, args in funcs.values():
        jax.block_until_ready(fun(*args))
    samples = {k: [] for k in funcs}
    for rep in range(5):
        order = tuple(funcs) if rep % 2 == 0 else tuple(reversed(funcs))
        for key in order:
            fun, args = funcs[key]
            start, cpu = perf_counter(), process_time()
            for _ in range(100):
                jax.block_until_ready(fun(*args))
            samples[key].append(dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu))
    return {k: dict(samples=v, calls=100, wall_ms_per_day=statistics.median(x["wall_s"] for x in v) * 10,
                    cpu_ms_per_day=statistics.median(x["cpu_s"] for x in v) * 10) for k, v in samples.items()}


def _development_forward(base):
    import numpy as np
    from jax.experimental import checkify

    physical, source = jax.jit(_physical_inputs), jax.jit(_source)
    recover = jax.jit(checkify.checkify(recover_aero_energy))
    store_fn = jax.jit(recover_store)
    records = {}
    timing = None
    for code, site, initial, days, origin, matrix, target, clock, post_temp, qsat, qair, indices, receipt in _development(base):
        records[code] = dict(case=origin["case"], receipt=receipt, days=[])
        surface, last_temp, store, rstruct = initial.fast.surface, initial.fast.ground_temperature, initial.fast.soil.store, initial.fast.rstruct
        for j, index in enumerate(indices):
            air = jax.tree.map(lambda x: x[index], days.air)
            args = _day_args(site, initial, air, matrix[j], qsat[j], qair[j])
            y, b, z = jax.device_get(physical(*args))
            a, transfer, ref = jax.device_get(source(*args))
            checks = {k: _error(getattr(y, k), getattr(a, k)) for k in y._fields}
            checks.update({k: _error(getattr(z, k), getattr(ref, k)) for k in z._fields})
            checks["vbeta23"] = _error(b.vbeta23, transfer)
            observed = dict(**y._asdict(), **z._asdict(), vbeta23=b.vbeta23)
            readback = {k: _error(observed[k], v[j], atol=1e-8, rtol=1e-10) for k, v in target.items()}
            if not all(v["passed"] for v in (*checks.values(), *readback.values())):
                raise ValueError((code, int(index), checks, readback))
            record = dict(day=int(index) + 1, clock=[int(clock[j, 0]), int(clock[j, -1])],
                          activity=int(np.sum(y.assimilate)), conditional_source=checks, recorded=readback)
            if post_temp is not None:
                rows = args[4]
                err, aero = recover(site, args[1], air, rows.qsurf, surface, last_temp, post_temp[j])
                err.throw()
                store, store_in = store_fn(site, args[1], air, store, target["wet"][j])
                speed = jnp.maximum(site.exchange.min_wind, jnp.sqrt(rows.u ** 2 + rows.v ** 2))
                recovered = dict(speed_drag=_error(aero.speed_drag, speed * rows.q_cdrag), qsatt=_error(aero.qsatt, b.qsatt),
                                 qsol_sat_new=_error(aero.qsol_sat_new, qsat[j]), qair_new=_error(aero.qair_new, qair[j]),
                                 energy_exchange=_error(aero.energy_exchange, b.energy_exchange), store_in=_error(store_in, rows.qsintveg),
                                 rstruct_in=_error(entering(rstruct, y.rstruct), rows.rstruct))
                if not all(v["passed"] for v in recovered.values()):
                    raise ValueError((code, int(index), recovered))
                record["recovery"] = recovered
                surface, last_temp, rstruct = aero.final_surface, post_temp[j, -1], y.rstruct[-1]
            records[code]["days"].append(record)
            print(code, index + 1, "max source difference", max(v["scaled"] for v in checks.values()), flush=True)
            if timing is None and code == "109":
                timing = _timings(*args[:-1], args[-1], physical, source)
    return dict(records=records, performance=timing)


def _development_grad(base):
    import numpy as np

    def candidate(site, plant, air, tide, rows, change):
        y, _, z = _physical_inputs(site, plant, air, tide, rows, change)
        return _projection(y, z)

    def reference(site, plant, air, tide, rows, change):
        y, _, z = _source(site, plant, air, tide, rows, change)
        return _projection(y, z)

    def jvp(fn):
        def evaluate_direction(site, plant, air, tide, rows, change):
            return jax.jvp(lambda x: fn(site, plant, air, tide, rows, x), (change,), (_direction(change),))

        return jax.jit(evaluate_direction)

    ca, sr = jvp(candidate), jvp(reference)
    reverse = jax.jit(jax.grad(lambda site, plant, air, tide, rows, change: candidate(site, plant, air, tide, rows, change).sum(), argnums=5))
    records = {}
    for code, site, initial, days, origin, matrix, _, clock, _, qsat, qair, indices, receipt in _development(base):
        records[code] = dict(case=origin["case"], receipt=receipt, days=[])
        for j, index in enumerate(indices):
            args = _day_args(site, initial, jax.tree.map(lambda x: x[index], days.air), matrix[j], qsat[j], qair[j])
            y, tangent = jax.device_get(ca(*args))
            ref, ref_tangent = jax.device_get(sr(*args))
            grad = jax.device_get(reverse(*args))
            if not all(np.isfinite(v).all() for v in grad):
                raise ValueError("nonfinite bridge VJP")
            dot = sum(np.vdot(a, b) for a, b in zip(grad, _direction(args[-1]), strict=True))
            report = dict(day=int(index) + 1, clock=[int(clock[j, 0]), int(clock[j, -1])],
                          primal=_error(y, ref, atol=1e-9), jvp=_error(tangent, ref_tangent, atol=1e-9, rtol=1e-8),
                          reverse_projection=_error(dot, tangent.sum(), atol=1e-9, rtol=1e-8))
            if not all(report[name]["passed"] for name in ("primal", "jvp", "reverse_projection")):
                raise ValueError((code, report))
            records[code]["days"].append(report)
            print(code, index + 1, report["jvp"], report["reverse_projection"], flush=True)
    return dict(records=records)


def _training_year(site, initial, days, labels):
    """Autonomous boundary memories conditional on one source label year."""
    from .root_replay import day as root_day

    def step(carry, item):
        surface, temperature, store, rstruct, roots, old_humrel = carry
        forcing, z = item
        plant = initial.plant._replace(**{k: z[k] for k in ("lai", "veget", "vcmax", "temp_growth")})
        roots = jnp.where(forcing.new_year, site.initial_roots, roots)
        next_roots, post_humrel, growth = root_day(roots, z["shumdiag"])
        h = entering(old_humrel, post_humrel)
        y = evaluate(site, plant, forcing.air, z["inundation"], z["humrel"], z["qsurf"])
        aero = recover_aero_energy(site, plant, forcing.air, z["qsurf"], surface, temperature, z["temp_sol"])
        store_end, store_in = recover_store(site, plant, forcing.air, store, z["wet"])
        rstruct_in = entering(rstruct, y.rstruct)
        frost = (aero.qsatt < forcing.air.qair) & (forcing.air.temp_air <= df.TP_00)
        xxtemp = jnp.where(frost, 0.0, aero.energy_exchange)

        # The observed bare flux supplies its effective post-COMB beta on
        # nonzero exchange rows. It is a conditional gate input, not a
        # recovery of the actual entering HYDROL evaporation limit. No
        # recorded transpiration is an input to this recovery or prediction.
        observed = recover_effective_betas(xxtemp, z["wet"], z["bare"], jnp.zeros_like(z["bare"]))
        b = boundary_from_state(site, plant, forcing.air, z["humrel"], entering(temperature, z["temp_sol"]),
                                store_in, rstruct_in, aero.speed_drag, observed.bare, aero.energy_exchange)
        result = transpiration(site, plant, forcing.air, z["humrel"], y, b)
        # ENERBIL_FLUX 1486–1492, valpha=1 and no flood (vbeta5=0).
        qsurf_out = jnp.maximum((result.vbeta1 + (1.0 - result.vbeta1) * result.vbeta) * aero.qsol_sat_new, aero.qair_new)
        output = dict(
            gpp=y.gpp, gsmean=y.gsmean, assimilate=y.assimilate, rveget=y.rveget, rstruct=y.rstruct,
            resistance=y.resistance, rstruct_in=rstruct_in, speed_drag=aero.speed_drag, qsatt=aero.qsatt,
            qsol_sat_new=aero.qsol_sat_new, qair_new=aero.qair_new, energy_exchange=aero.energy_exchange,
            xxtemp=result.xxtemp, zqsvegrap=b.zqsvegrap, vbeta23=b.vbeta23, vbeta2_before_comb=b.vbeta2,
            effective_bare=observed.bare, effective_wet=observed.wet, identifiable=observed.identifiable,
            store_in=store_in, store=store_end, humrel=h, growth=growth, roots=next_roots,
            transpir=result.transpir, wet=result.wet, bare=result.bare, qsurf_out=qsurf_out,
        )
        return (aero.final_surface, z["temp_sol"][-1], store_end, y.rstruct[-1], next_roots, post_humrel[-1]), output

    start = (initial.fast.surface, initial.fast.ground_temperature, initial.fast.soil.store,
             initial.fast.rstruct, initial.fast.soil.soil.roots, initial.fast.humrel)
    return jax.lax.scan(step, start, (days, labels))[1]


def _training_check(base, output):
    import json
    from time import perf_counter, process_time

    import numpy as np
    from jax.experimental import checkify

    from .compact_package import read_npz, save_npz
    from .live_summary import hash_file

    panel = base / "compact_20261219" / "panel"
    selection = panel / "selection.json"
    code = json.loads(selection.read_text())["groups"]["train"][0]
    site, initial, days, origin = _case(panel / "cases" / code)
    folder = panel / "labels" / code
    manifest = json.loads((folder / "run.json").read_text())
    if manifest["origin"]["case"] != origin["case"] or manifest["days"] < 365:
        raise ValueError("training labels do not match the numeric case")
    source = read_npz(folder / "base.npz", manifest["arms"]["base"]["sha"])
    source = {k: v[:365] for k, v in source.items()}
    required = ("lai", "veget", "vcmax", "temp_growth", "inundation", "shumdiag", "humrel", "qsurf", "temp_sol", "wet", "bare")
    labels = {k: jnp.asarray(source[k]) for k in required}
    days = jax.tree.map(lambda x: x[:365], days)
    np.testing.assert_array_equal(days.end_clock, source["clock"])
    np.testing.assert_array_equal(source["humrel"][1:, 0], source["next_humrel"][:-1])
    np.testing.assert_array_equal(source["qsurf"][1:, 0], source["next_qsurf"][:-1])
    np.testing.assert_array_equal(source["humrel"][0, 0], initial.fast.humrel)
    np.testing.assert_array_equal(source["qsurf"][0, 0], initial.fast.qsurf)
    start = perf_counter()
    exe = jax.jit(checkify.checkify(_training_year)).lower(site, initial, days, labels).compile()
    compile_s = perf_counter() - start
    start, cpu = perf_counter(), process_time()
    error, result = jax.block_until_ready(exe(site, initial, days, labels))
    error.throw()
    execution = dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu)
    values = jax.device_get(result)
    target = {k: source[k] for k in ("gpp", "gsmean", "humrel", "growth", "roots", "transpir", "wet", "bare", "store")}
    target.update(assimilate=source["active"], qsurf_out=np.concatenate((source["qsurf"][:, 1:], source["next_qsurf"][:, None]), axis=1))
    comparison = {k: _error(values[k], v, atol=1e-8, rtol=1e-10) for k, v in target.items()}
    gates = {k: int(np.count_nonzero(mask(target[k]) != mask(values[k]))) for k, mask in (
        ("humrel", lambda x: x > df.MIN_SECHIBA), ("gpp", lambda x: x == 0), ("transpir", lambda x: x == 0),
        ("growth", lambda x: x == 0), ("assimilate", lambda x: x),
    )}
    # Retain the conditions for subsequent training supervision without
    # editing any original label or changing the root/canopy API.
    values["clock"] = source["clock"]
    path = output / "boundary.npz"
    digest = save_npz(path, values)
    result = dict(site=code, group="train", selection_sha=hash_file(selection), case=origin["case"],
                  label_manifest=hash_file(folder / "run.json"), arm_sha=manifest["arms"]["base"]["sha"],
                  days=365, compile_s=compile_s, execution=execution, comparison=comparison, gate_changes=gates,
                  identifiable_energy=int(np.count_nonzero(values["identifiable"])), boundary_sha=digest)
    print("training", code, comparison, gates, execution, flush=True)
    return result


def _validate(args):
    import hashlib
    import json
    import subprocess
    import sys

    import psutil

    import jax_orchidee

    proc = psutil.Process()
    if proc.cpu_affinity() != [0] or jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("bridge evidence requires single CPU 0 and JAX CPU x64")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(command=sys.argv, python=sys.executable, module=jax_orchidee.__file__, jax=jax.__version__,
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), cpu=proc.cpu_affinity(),
                  source=hashlib.sha256(__import__("pathlib").Path(__file__).read_bytes()).hexdigest())
    if args.method == "forward":
        result.update(_development_forward(args.base))
    elif args.method == "grad":
        result.update(_development_grad(args.base))
    else:
        result.update(training=_training_check(args.base, args.output))
    result["peak_mib"] = proc.memory_info().peak_wset / 2**20
    (args.output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="monthly_coarse_graining evidence directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("forward", "grad", "training"), required=True)
    _validate(parser.parse_args())
