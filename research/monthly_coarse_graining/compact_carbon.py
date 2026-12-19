"""Differentiable daily carbon and plant repeat state for the static PFT14 column.

The caller owns the half-hour carbon/water/temperature exchanges. All carbon
and season memory in this daily transition is generated from its own state.
"""

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .delivery_capture import sha, verify
from .native_carbon_inputs import (
    DAY,
    DT,
    EPS,
    FIELDS,
    FLOOR,
    PFT,
    SLOW,
    STEPS,
    build_daily_inputs,
    depth_weights,
    initial_state,
    soil_humidity,
    validate_deck,
)
from .paired_cost import pin


class CompactCarbonState(NamedTuple):
    carbon: object      # 12 stocks, internal age, four leaf ages and four fractions
    moiavail_week: object
    tsoil_month: object  # 11 diagnostic layers, Kelvin
    soilhum_month: object
    t2m_month: object    # Kelvin
    lai: object
    vcmax: object
    temp_growth: object  # Celsius
    height: object
    veget: object
    firstcall_season: object


class CompactCarbonForcing(NamedTuple):
    gpp: object           # signed gC m^-2 per half-hour, shape (48,)
    air: object           # Kelvin, shape (48,)
    vegstress: object     # actual growth water availability, shape (48,)
    stempdiag: object     # Kelvin, shape (48, 11)
    shumdiag: object      # source HYDROL diagnostic wetness, shape (48, 11)


class CarbonGeometry(NamedTuple):
    root_weights: object
    nitrogen_weights: object


class CarbonDiagnostics(NamedTuple):
    gpp: object
    npp: object
    agb: object
    bgb: object
    resp_maint: object
    resp_growth: object
    death: object
    turnover: object
    live_carbon: object
    balance: object
    growth_water: object
    limit_w: object
    limit_n: object
    resource: object
    available_carbon: object
    valid: object
    maintenance_uncut: object
    negative_half_hours: object


def geometry_from_diaglev(diaglev):
    """Generate the source root and nitrogen diagnostic-depth quadratures once."""
    import jax.numpy as jnp

    return CarbonGeometry(jnp.asarray(depth_weights(diaglev, .8)),
                          jnp.asarray(depth_weights(diaglev, 1 / .2)))


def from_native_packet(packet):
    """Select an admitted source year-end state, fixing its actual preceding history."""
    import jax.numpy as jnp

    start = initial_state(packet)
    s = packet.fields_by_component[SLOW]
    np.testing.assert_array_equal(np.delete(np.asarray(s["moiavail_week"])[0], PFT), 0)
    np.testing.assert_array_equal(s["frac_nobio"], 0)
    temperature = np.asarray(s["t2m_month"])[0]
    tc = np.asarray(s["temp_growth"])[0]
    verify(np.isfinite(temperature) and np.isfinite(tc), "initial temperature memory")
    np.testing.assert_allclose(tc, temperature - 273.15, atol=1e-12, rtol=0)
    lai = np.asarray(s["lai"])[0, PFT]
    veget = np.asarray(s["veget"])[0, PFT]
    np.testing.assert_allclose(veget, 1 - np.exp(-lai), atol=1e-12, rtol=0)
    vcmax = np.asarray(s["assim_param"])[0, PFT, 0]
    height = np.asarray(s["height"])[0, PFT]
    verify(np.isfinite(vcmax) and vcmax >= 0 and np.isfinite(height) and height > 0, "initial canopy")
    return CompactCarbonState(*map(jnp.asarray, (
        start.carbon, start.weekly, start.soil_temperature, start.soil_humidity,
        temperature, lai, vcmax, tc, height, veget, True,
    )))


def relax(previous, daily, tau, firstcall):
    """The source only initializes an empty memory at annual firstcall."""
    import jax.numpy as jnp

    empty = jnp.abs(jnp.sum(previous)) < FLOOR
    value = jnp.where(firstcall & empty, daily, previous)
    update = (value * (tau - 1) + daily) / tau
    return jnp.where(jnp.abs(update) < EPS, 0., update)


def fold(forcing, slope, root_weights):
    """Source-ordered signed GPP, day means and clipped maintenance coefficients.

    The day-start stock is constant over the half-hours. Accumulating just the
    aboveground and root temperature factors avoids retaining 48×12 demands.
    """
    import jax
    import jax.numpy as jnp

    zero = jnp.zeros((), dtype=forcing.gpp.dtype)
    layers = jnp.zeros(11, dtype=forcing.stempdiag.dtype)
    initial = (zero, zero, zero, layers, layers, zero, zero, jnp.asarray(True))

    def step(i, carry):
        gpp, air, wet, temp, hum, air_coeff, root_coeff, uncut = carry
        root_temp = jnp.sum(forcing.stempdiag[i] * root_weights)
        a = 1 + slope * (forcing.air[i] - 273.15)
        r = 1 + slope * (root_temp - 273.15)
        return (
            gpp + (forcing.gpp[i] * (DAY / DT)) * DT,
            air + forcing.air[i] * DT,
            wet + forcing.vegstress[i] * DT,
            temp + forcing.stempdiag[i] * DT,
            hum + forcing.shumdiag[i] * DT,
            air_coeff + jnp.maximum(a, 0.) * DT,
            root_coeff + jnp.maximum(r, 0.) * DT,
            uncut & (a >= 0) & (r >= 0),
        )

    values = jax.lax.fori_loop(0, STEPS, step, initial)
    return (*tuple(x / DAY for x in values[:-1]), values[-1])


def maintenance_parts(stock, air_factor, root_factor):
    """Actual accumulated clipped coefficient times entry stock and LAI factor."""
    import jax.numpy as jnp

    from .feedback import RATES

    factors = jnp.where(jnp.array([False, False, True, False, True, True, False, False,
                                   False, False, False, False]), root_factor, air_factor)
    raw = stock * jnp.asarray(RATES) * factors
    lai = stock[0] * .0153
    active = (stock[0] > FLOOR) & (lai > FLOOR)
    leaf = (0.3 * lai + 1.4 * (1 - jnp.exp(-.5 * lai))) / jnp.where(active, lai, 1.)
    return raw.at[0].set(jnp.where(active, raw[0] * leaf, 0.))


def _valid_stock(carbon):
    import jax.numpy as jnp

    return (jnp.all(jnp.isfinite(carbon)) & jnp.all(carbon >= 0)
            & (carbon[0] > FLOOR) & (carbon[3] > 0)
            & (jnp.abs(jnp.sum(carbon[17:]) - 1.) < 1e-10))


def carbon_step(state, forcing, params, geometry):
    """One pure JAX daily transition on an occupied, non-DGVM PFT14.

    Physical params are VCMAX25, MAINT_RESP_SLOPE_C, ALLOC_MIN, RESIDENCE_TIME.
    Negative half-hours are retained. The admitted daily NPP branch requires
    nonnegative daily GPP; validity is returned for the caller to monitor.
    Set firstcall_season=True on a subsequent native-compatible annual entry.
    """
    import jax.numpy as jnp

    from .carbon_pilot import biomass, day
    from .feedback import canopy

    vcmax25, slope, alloc_min, residence = params
    gpp, t2m, wet, soil_t, soil_h, air_coeff, root_coeff, uncut = fold(forcing, slope, geometry.root_weights)
    week = relax(state.moiavail_week, wet, 7, state.firstcall_season)
    tsoil_month = relax(state.tsoil_month, soil_t, 20, state.firstcall_season)
    soilhum_month = relax(state.soilhum_month, soil_h, 20, state.firstcall_season)
    t2m_month = relax(state.t2m_month, t2m, 20, state.firstcall_season)
    nitrogen_t = jnp.sum(tsoil_month * geometry.nitrogen_weights)
    nitrogen_h = jnp.sum(soilhum_month * geometry.nitrogen_weights)
    limit_w = jnp.clip(week, .1, 1.)
    limit_n = jnp.clip(
        jnp.clip(nitrogen_h, .5, 1.) * jnp.clip(2 ** ((nitrogen_t - 273.15 - 25.) / 10.), .1, 1.),
        .1, 1.,
    )
    resource = jnp.minimum(limit_w, limit_n)
    parts = maintenance_parts(state.carbon[:12], air_coeff, root_coeff)
    inputs = jnp.concatenate((gpp[None], parts, resource[None]))
    new, budget = day(state.carbon, inputs, jnp.stack((alloc_min, residence)))
    lai, vcmax = canopy(new, vcmax25)
    plant = CompactCarbonState(new, week, tsoil_month, soilhum_month, t2m_month,
                               lai, vcmax, t2m_month - 273.15, state.height,
                               1 - jnp.exp(-lai), jnp.asarray(False))
    agb, bgb = biomass(new)
    dead, turnover = budget.dead.sum(), budget.turnover.sum()
    live = new[:12].sum()
    balance = live - state.carbon[:12].sum() - budget.npp + dead + turnover
    available = gpp - jnp.minimum(jnp.sum(parts), .8 * gpp)
    finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in (*state[:-1], *forcing, params)]))
    # HYDROL reports the dot product of bounded factors and 11 normalized
    # root fractions. Its denominator and weighted sum each round. Allow
    # their x64 reduction error only in this diagnostic, leaving the values
    # used by STOMATE (including the exact zero-GPP test) unchanged.
    upper = 1. + 2 * geometry.root_weights.size * EPS
    valid = (finite & _valid_stock(state.carbon) & _valid_stock(new) & (gpp >= 0)
             & (jnp.min(forcing.vegstress) >= 0) & (jnp.max(forcing.vegstress) <= upper)
             & (jnp.min(forcing.shumdiag) >= 0) & (jnp.max(forcing.shumdiag) <= 1)
             & (vcmax25 >= 0) & (alloc_min >= 0) & (alloc_min <= .8) & (residence > 0)
             & (state.height > 0) & (jnp.abs(state.lai - .0153 * state.carbon[0]) < 1e-10)
             & jnp.all(jnp.isfinite(jnp.stack((agb, bgb, balance, resource, vcmax)))))
    return plant, CarbonDiagnostics(
        gpp, budget.npp, agb, bgb, budget.maintenance, budget.growth, dead, turnover,
        live, balance, wet, limit_w, limit_n, resource, available, valid, uncut,
        jnp.sum(forcing.gpp < 0),
    )


def scan_carbon(initial, forcing, params, geometry):
    """Continuous scan with optional day-end observations for conditioned validation."""
    import jax

    def step(state, inputs):
        end, diag = carbon_step(state, inputs, params, geometry)
        return end, (end, diag)

    return jax.lax.scan(step, initial, forcing)


def load_case(root, site):
    """Read verified staged forcing and the independent native restart."""
    from jax_orchidee.driver.run_def_materialization import read_run_def_values
    from jax_orchidee.parameters.vertical_soil import vertical_soil_init
    from jax_orchidee.runners.run_identity import runtime_identity
    from jax_orchidee.sechiba.hydrol import hydrol_soil_parameters_from_run_def

    base = root / "outputs/research/monthly_coarse_graining"
    teacher = base / ("annual_horizon_20261219/109-boundary" if site == "109" else "stages_20261218/359-boundary")
    bundle = base / "roll_20261219/bundles" / (site + "-control")
    native_carbon = base / "native_carbon_20261219/final" / site
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    info = json.loads((teacher / "run.json").read_bytes())
    native_info = json.loads((native_carbon / "run.json").read_bytes())
    receipt = manifest["start"]
    verify(manifest["package"] == info["runtime"]["source_sha256"] == runtime_identity()["source_sha256"], "physical package")
    verify(manifest["physics"] == info["physics"], "physical tree")
    for name in ("year", "site", "checkpoint_sha256", "forcing_sha256", "initial_clock"):
        verify(receipt[name] == info[name], name)
    raw = (bundle / "start.pkl").read_bytes()
    verify(sha(raw) == receipt["checkpoint_sha256"], "checkpoint")
    packet = pickle.loads(raw)["state"]
    start = initial_state(packet)
    state = from_native_packet(packet)
    verify(start.clock == receipt["initial_clock"], "source clock")
    deck_file = bundle / "used_run.def"
    verify(sha(deck_file.read_bytes()) == manifest["deck"] == info["deck_sha256"], "deck")
    deck = read_run_def_values(deck_file)
    params = validate_deck(deck, receipt)
    verify(float(deck["EXT_COEFF_VEGETFRAC__00014"]) == 1 and float(deck["TAU_T2M_MONTH"]) == 20, "plant interface")
    grid = vertical_soil_init(deck)
    geometry = geometry_from_diaglev(grid.znt[:grid.nslm])
    soil = hydrol_soil_parameters_from_run_def(deck)
    stage_file = teacher / "stages.npz"
    verify(sha(stage_file.read_bytes()) == info["frames"], "stages")
    with np.load(stage_file, allow_pickle=False) as z:
        frames = {k: z[k] for k in (*FIELDS, "temp_growth")}
    daily = build_daily_inputs(frames, start, soil, grid.znt[:grid.nslm], params)
    np.testing.assert_allclose(frames["dz"], np.broadcast_to(grid.dnh * 1000, frames["dz"].shape), atol=1e-9, rtol=0)
    np.testing.assert_allclose(frames["zz"], np.broadcast_to(grid.znh * 1000, frames["zz"].shape), atol=1e-9, rtol=0)
    texture = frames["njsc"] - 1
    mcs, mcf, mcw = (np.asarray(soil[k])[texture] for k in ("mcs_mineral", "mcf_mineral", "mcw_mineral"))
    humidity = soil_humidity(frames["liquid"], frames["dz"], frames["under"], mcs, mcf, mcw)
    forcing = CompactCarbonForcing(frames["gpp"], frames["t2m"], frames["slow_water"], frames["stempdiag"], humidity)
    reference_file = native_carbon / "daily.npz"
    verify(sha(reference_file.read_bytes()) == native_info["result"], "native carbon audit")
    for key, value in (("checkpoint", receipt["checkpoint_sha256"]), ("deck", info["deck_sha256"]),
                       ("frames", info["frames"]), ("ledger", info["daily"])):
        verify(native_info["inputs"][key] == value, key)
    with np.load(reference_file, allow_pickle=False) as z:
        expected = {k: z[k] for k in z.files}
    np.testing.assert_allclose(daily.forcing, expected["forcing"], atol=1e-12, rtol=0)
    verify(len(frames["istp"]) == len(expected["clock"]) == info["days"], "days")
    np.testing.assert_array_equal(frames["istp"][:, -1], expected["clock"])
    return state, forcing, params, geometry, expected, frames, info, native_info


def gradient_probe(initial, forcing, params, geometry):
    """Four physical parameter axes of a short conditional carbon+canopy objective."""
    import jax
    import jax.numpy as jnp

    x = jax.tree.map(lambda a: a[:7], forcing)

    def objective(p):
        state, (_, diag) = scan_carbon(initial, x, p, geometry)
        return jnp.stack((diag.npp.sum(), diag.agb[-1], diag.bgb[-1], state.vcmax))

    forward = jax.jit(objective)
    jvp = jax.jit(lambda p, dp: jax.jvp(objective, (p,), (dp,)))
    center = jnp.asarray(params)
    directions = jnp.eye(4, dtype=center.dtype)
    records = []
    for i, name in enumerate(("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")):
        direction = directions[i]
        primal, derivative = jvp(center, direction)
        np.testing.assert_allclose(primal, forward(center), atol=1e-10, rtol=0)
        values = {}
        for relative in (1e-3, 1e-4, 1e-5):
            h = float(abs(center[i]) * relative)
            finite = (forward(center + h * direction) - forward(center - h * direction)) / (2 * h)
            values[str(relative)] = np.asarray(finite).tolist()
        verify(np.isfinite(derivative).all(), name)
        np.testing.assert_allclose(values["1e-05"], derivative, atol=1e-7, rtol=5e-5, err_msg=name)
        records.append(dict(parameter=name, derivative=np.asarray(derivative).tolist(), finite_differences=values))
    return records


def run(args):
    started = time.perf_counter()
    proc = pin(args.cpu)
    import jax

    import jax_orchidee
    from jax_orchidee.runners.run_identity import runtime_identity

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    args.output.mkdir(parents=True, exist_ok=False)
    executable = jax.jit(scan_carbon)
    for site in ("109", "359"):
        initial, forcing, params, geometry, expected, frames, info, native = load_case(args.root, site)
        end, (states, diag) = jax.device_get(executable(initial, forcing, params, geometry))
        verify(np.all(diag.valid), (site, "invalid carbon domain", np.where(~diag.valid)[0].tolist()))
        state_history = np.concatenate((np.asarray(initial.carbon)[None], states.carbon))
        gaps = {}

        def compare(name, value, truth):
            delta = np.abs(np.asarray(value) - np.asarray(truth))
            np.testing.assert_allclose(value, truth, atol=1e-8, rtol=0, err_msg=name)
            gaps[name] = float(delta.max(initial=0))

        compare("21 carbon states", state_history, expected["state"])
        for key, x in (("moiavail_week", states.moiavail_week), ("tsoil_month", states.tsoil_month),
                       ("soilhum_month", states.soilhum_month), ("resource", diag.resource),
                       ("limit_w", diag.limit_w), ("limit_n", diag.limit_n), ("GPP", diag.gpp),
                       ("NPP", diag.npp), ("AGB", diag.agb), ("BGB", diag.bgb),
                       ("resp_maint", diag.resp_maint), ("resp_growth", diag.resp_growth),
                       ("bm_to_litter", diag.death), ("turnover_daily", diag.turnover),
                       ("biomass", diag.live_carbon)):
            compare(key, x, expected[key])
        for key in ("lai", "vcmax", "temp_growth", "veget"):
            entry = np.r_[np.asarray(getattr(initial, key)), np.asarray(getattr(states, key))[:-1]]
            compare(key + " entry", np.broadcast_to(entry[:, None], frames[key].shape), frames[key])
        compare("height", states.height, np.full(len(states.height), initial.height))
        gradients = gradient_probe(initial, forcing, params, geometry)
        dest = args.output / site
        dest.mkdir()
        out = dest / "daily.npz"
        np.savez_compressed(
            out, carbon=state_history, initial_clock=int(frames["istp"][0, 0]) - 1,
            clock=frames["istp"][:, -1], params=params, initial_t2m_month=initial.t2m_month,
            **{k: v for k, v in states._asdict().items() if k != "carbon"}, **diag._asdict(),
        )
        record = dict(
            command=sys.argv, runtime=runtime_identity(), python=sys.executable, package=jax_orchidee.__file__,
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            site=site, days=len(states.carbon), parameters=params.tolist(), gaps=gaps,
            clock=[int(frames["istp"][0, 0]) - 1, int(frames["istp"][-1, -1])],
            highest_balance=float(np.abs(diag.balance).max()),
            scope=dict(valid_days=int(diag.valid.sum()), uncut_maintenance_days=int(diag.maintenance_uncut.sum()),
                       negative_half_hours=int(diag.negative_half_hours.sum()), zero_gpp_days=int((diag.gpp == 0).sum())),
            gradients=gradients, inputs=dict(frames=info["frames"], checkpoint=info["checkpoint_sha256"],
                                             deck=info["deck_sha256"], native_carbon=native["result"]),
            result=sha(out.read_bytes()), script=sha(Path(__file__).read_bytes()),
            cpu=args.cpu, peak_mib=proc.memory_info().peak_wset / 2**20,
            wall_s=time.perf_counter() - started, cpu_s=time.process_time(),
        )
        (dest / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
        print(site, gaps, record["scope"], record["peak_mib"], flush=True)
        verify(record["peak_mib"] < 1.2 * 1024, "memory limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=14)
    run(parser.parse_args())
