"""Replay the compact PFT14 carbon kernel from native restart and staged physical inputs.

The staged water, heat and GPP inputs are conditional physical trajectories.
No v6 fields, inferred allocations or recorded daily carbon stocks enter the
recurrence. The compact kernel's scope is the occupied evergreen PFT14 branch.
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
from .paired_cost import pin

SLOW = "slowproc_stomate_previous_step_state"
PFT = 13
TILE = 3
STEPS = 48
DT = 1800.0
DAY = 86400.0
FLOOR = 1e-8
EPS = np.finfo(np.float64).eps
FIELDS = (
    "istp", "gpp", "t2m", "stempdiag", "slow_water", "vegstress", "liquid", "under",
    "areas", "mask", "njsc", "mcs", "dz", "zz", "dt_days", "peat_hydro", "doponds",
    "veget_max", "veget", "vegtot", "lai", "vcmax",
)


class NativeStart(NamedTuple):
    carbon: np.ndarray
    weekly: float
    soil_temperature: np.ndarray
    soil_humidity: np.ndarray
    first_week_empty: bool
    clock: int


class CarbonInputs(NamedTuple):
    forcing: np.ndarray
    daily: dict
    memories: dict


def initial_state(packet):
    """Select the source-owned daily state, including the three allocation memories."""
    s = packet.fields_by_component[SLOW]
    biomass = np.asarray(s["biomass"])
    leaf_age = np.asarray(s["leaf_age"])
    leaf_frac = np.asarray(s["leaf_frac"])
    verify(biomass.shape == (1, 14, 12, 1) and leaf_age.shape == leaf_frac.shape == (1, 14, 4), "state axes")
    verify(np.asarray(s["pft_present"])[0, PFT] and not np.asarray(s["senescence"])[0, PFT]
           and not np.asarray(s["begin_leaves"])[0, PFT], "occupied evergreen")
    verify(np.asarray(s["when_growthinit"])[0, PFT] >= 30, "reserve mobilization domain")
    verify(np.asarray(s["veget_max"])[0, PFT] == 1 and np.asarray(s["sla_calc"])[0, PFT] == 0.0153, "cover or SLA")
    np.testing.assert_array_equal(np.delete(np.asarray(s["veget_max"])[0], PFT), 0)
    carbon = np.concatenate((biomass[0, PFT, :, 0], [np.asarray(s["age"])[0, PFT]],
                             leaf_age[0, PFT], leaf_frac[0, PFT]))
    verify(np.isfinite(carbon).all() and (carbon[:12] >= 0).all() and carbon[0] > FLOOR and carbon[3] > 0,
           "live initial stocks")
    np.testing.assert_allclose(carbon[17:].sum(), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(s["lai"])[0, PFT], 0.0153 * carbon[0], rtol=0, atol=1e-12)
    weekly = np.asarray(s["moiavail_week"])
    temperature = np.asarray(s["tsoil_month"])[0]
    humidity = np.asarray(s["soilhum_month"])[0]
    verify(temperature.shape == humidity.shape == (11,), "memory axes")
    verify(int(packet.tstep) == 365 * STEPS - 1, "year-end checkpoint")
    return NativeStart(
        carbon, float(weekly[0, PFT]), temperature.copy(), humidity.copy(),
        bool(abs(weekly[:, 1:].sum()) < FLOOR), int(packet.source_clock_runtime.last_applied_istp),
    )


def validate_deck(deck, receipt):
    """Verify the constants hard-coded in feedback.py and carbon_pilot.py."""
    from jax_orchidee.driver.init import parse_run_def_bool

    from .feedback import PARTS, RATES

    numeric = {
        "F_FRUIT": .025, "MIN_LTOLSR": .2, "MAX_LTOLSR": .5, "Z_NITROGEN": .2,
        "NLIM_TREF": 25, "TAU_HUM_WEEK": 7, "TAU_TSOIL_MONTH": 20, "TAU_SOILHUM_MONTH": 20,
        "TAX_MAX": .8, "MAINT_RESP_MIN_VMAX": .3, "MAINT_RESP_COEFF": 1.4,
    }
    pft = {
        "SLA": .0153, "SLA_MIN": .0153, "SLA_MAX": .0153, "R0": .35, "S0": .35,
        "LAI_MAX": 12, "EXT_COEFF": .5, "ECUREUIL": 0, "ALLOC_AGR_PN": .05,
        "ALLOC_AGR_ST": .25, "ALLOC_MAX": .8, "DEMI_ALLOC": 5, "TAU_FRUIT": 90,
        "LEAFAGECRIT": 730, "TAU_SAP": 730, "FRAC_GROWTHRESP": .28, "HYDROL_HUMCSTE": .8,
        "MAINT_RESP_SLOPE_A": 0, "MAINT_RESP_SLOPE_B": 0, "PREF_SOIL_VEG": 4, "PHENO_TYPE": 1,
        **{"CM_ZERO_" + name: v for name, v in zip(PARTS, RATES, strict=True)},
    }
    numeric.update({name + "__00014": value for name, value in pft.items()})
    for name, expected in numeric.items():
        verify(float(deck[name]) == expected, name)
    # These spellings are the materialized Fortran run.def controls.
    lower = {name.lower(): value for name, value in deck.items()}
    for name, expected in (("STOMATE_OK_DGVM", False), ("LPJ_GAP_CONST_MORT", True), ("FIRE_DISABLE", True),
                           ("GRM_N_LIMITATION", False), ("NATURAL__00014", True), ("PASTURE__00014", False),
                           ("OK_LAIDEV__00014", False), ("use_refSOC_hydrol", False)):
        verify(parse_run_def_bool(lower[name.lower()]) == expected, name)
    verify(deck["SOILTYPE_CLASSIF"].lower() == "usda" and deck["SENESCENCE_TYPE__00014"] == "none", "scope")
    params = np.array([float(deck[k + "__00014"]) for k in
                       ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")])
    np.testing.assert_allclose(params, receipt["parameter_readback"], rtol=0, atol=1e-13)
    return params


def layer_content(nodes, dz):
    """HYDROL node-to-layer integration, hydrol.py:7312–7347."""
    x = np.asarray(nodes)
    d = np.asarray(dz)
    first = d[..., 1:2] * (3 * x[..., :1] + x[..., 1:2]) / 8
    interior = (d[..., 1:-1] * (3 * x[..., 1:-1] + x[..., :-2]) / 8
                + d[..., 2:] * (3 * x[..., 1:-1] + x[..., 2:]) / 8)
    last = d[..., -1:] * (3 * x[..., -1:] + x[..., -2:-1]) / 8
    return np.concatenate((first, interior, last), axis=-1)


def soil_humidity(liquid, dz, under, mcs, mcf, mcw):
    """Exact mineral-column soil wetness and shumdiag aggregation."""
    sm = layer_content(liquid, dz)
    sw = layer_content(np.broadcast_to(mcw[..., None], liquid.shape), dz)
    ss = layer_content(np.broadcast_to(mcs[..., None], liquid.shape), dz)
    wet = np.clip((sm - sw) * (ss - sw) / np.square(ss - sw), 0, 1)
    wet = np.where(under[..., None], 0, wet)
    return np.clip(wet * ((mcs - mcw) / (mcf - mcw))[..., None], 0, 1)


def daily_mean(values):
    """Source order and physical seconds from stomate/daily.py:474–497."""
    values = np.asarray(values, dtype=np.float64)
    verify(values.shape[1] == STEPS, "48 half-hours")
    total = np.zeros(values.shape[:1] + values.shape[2:], dtype=np.float64)
    for i in range(STEPS):
        total += values[:, i] * DT
    return total / DAY


def memory(initial, daily, tau, *, empty):
    """Initial day firstcall and source relaxation; preserve year-end memory."""
    value = np.asarray(initial, dtype=np.float64)
    output = []
    for i, current in enumerate(daily):
        if i == 0 and empty:
            value = current
        value = (value * (tau - 1) + current) / tau
        value = np.where(abs(value) < EPS, 0, value)
        output.append(value)
    return np.asarray(output)


def depth_weights(diaglev, inverse_depth):
    depths = np.r_[0.0, np.asarray(diaglev)]
    verify(len(depths) == 12 and np.all(np.diff(depths) > 0), "root diagnostic depth")
    powers = np.exp(-depths * inverse_depth)
    return (powers[:-1] - powers[1:]) / (1 - powers[-1])


def build_daily_inputs(frames, start, soil, diaglev, params):
    """Return conditional carbon forcing and its three independently updated memories."""
    n = len(frames["istp"])
    expected = np.arange(start.clock + 1, start.clock + n * STEPS + 1).reshape(n, STEPS)
    np.testing.assert_array_equal(frames["istp"], expected)
    for k in FIELDS:
        a = np.asarray(frames[k])
        verify(a.shape[:2] == (n, STEPS) and np.isfinite(a).all(), k)
    areas = np.zeros(6)
    areas[TILE] = 1
    np.testing.assert_array_equal(frames["areas"], np.broadcast_to(areas, (n, STEPS, 6)))
    np.testing.assert_array_equal(frames["mask"], np.broadcast_to(areas, (n, STEPS, 6)))
    for k in ("veget_max", "vegtot"):
        np.testing.assert_array_equal(frames[k], 1)
    verify(not frames["peat_hydro"].any() and not frames["doponds"].any(), "mineral-column scope")
    np.testing.assert_array_equal(frames["slow_water"], frames["vegstress"])
    np.testing.assert_allclose(frames["dt_days"], 1 / STEPS, rtol=0, atol=1e-14)
    verify((frames["lai"] > FLOOR).all(), "occupied leaf scope")
    texture = frames["njsc"] - 1
    verify((texture >= 0).all() and (texture < 12).all(), "USDA texture")
    mcs = np.asarray(soil.mcs_mineral)[texture]
    mcf = np.asarray(soil.mcf_mineral)[texture]
    mcw = np.asarray(soil.mcw_mineral)[texture]
    np.testing.assert_allclose(frames["mcs"], mcs, rtol=0, atol=1e-14)
    humidity = soil_humidity(frames["liquid"], frames["dz"], frames["under"], mcs, mcf, mcw)
    daily = dict(
        gpp=daily_mean(frames["gpp"] * (DAY / DT)), air=daily_mean(frames["t2m"]),
        soil_temperature=daily_mean(frames["stempdiag"]), soil_humidity=daily_mean(humidity),
        growth_water=daily_mean(frames["slow_water"]),
    )
    # DIFFUCO may record negative half-hour assimilation. NPP's debit
    # branches operate on the signed daily fold, so preserve these frames.
    verify((daily["gpp"] >= 0).all(), "daily GPP branch")
    weekly = memory(start.weekly, daily["growth_water"], 7, empty=start.first_week_empty)
    soil_month = memory(start.soil_temperature, daily["soil_temperature"], 20,
                        empty=abs(start.soil_temperature.sum()) < FLOOR)
    wet_month = memory(start.soil_humidity, daily["soil_humidity"], 20,
                       empty=abs(start.soil_humidity.sum()) < FLOOR)
    root_weights = depth_weights(diaglev, .8)
    nitrogen_weights = depth_weights(diaglev, 1 / .2)
    root_stack = frames["stempdiag"] @ root_weights
    slope = params[1]
    # Daily affine maintenance aggregation is exact on the uncrossed
    # half-hour cutoff branch. Verify both temperature classes explicitly.
    verify(np.all(1 + slope * (frames["t2m"] - 273.15) >= 0)
           and np.all(1 + slope * (root_stack - 273.15) >= 0), "maintenance temperature cutoff")
    n_temperature = soil_month @ nitrogen_weights
    n_humidity = wet_month @ nitrogen_weights
    limit_w = np.clip(weekly, .1, 1)
    limit_n = np.clip(np.clip(n_humidity, .5, 1) * np.clip(2 ** ((n_temperature - 273.15 - 25) / 10), .1, 1), .1, 1)
    resource = np.minimum(limit_w, limit_n)
    forcing = np.column_stack((daily["gpp"], daily["air"] - 273.15,
                               daily["soil_temperature"] @ root_weights - 273.15, resource))
    return CarbonInputs(forcing, daily, dict(moiavail_week=weekly, tsoil_month=soil_month, soilhum_month=wet_month,
                                            limit_w=limit_w, limit_n=limit_n, resource=resource))


def replay(initial, forcing, params):
    """One continuous, differentiable 21-state recurrence and observable ledger."""
    import jax
    import jax.numpy as jnp

    from .carbon_pilot import biomass
    from .feedback import canopy, feedback_day

    def run(s, x, p, vcmax25):
        def advance(state, row):
            new, budget = feedback_day(state, row, p)
            return new, (new, budget)

        _, (states, budget) = jax.lax.scan(advance, s, x)
        all_states = jnp.concatenate((s[None], states))
        return all_states, jax.vmap(biomass)(states), jax.vmap(canopy, (0, None))(all_states, vcmax25), budget

    params = jnp.asarray(params)
    p = params[jnp.array([2, 3, 1])]
    return jax.device_get(jax.jit(run)(initial, forcing, p, params[0]))


def run(args):
    start_time = time.perf_counter()
    proc = pin(args.cpu)
    import jax

    import jax_orchidee
    from jax_orchidee.driver.run_def_materialization import read_run_def_values
    from jax_orchidee.parameters.vertical_soil import vertical_soil_init
    from jax_orchidee.runners.run_identity import runtime_identity
    from jax_orchidee.sechiba.hydrol import hydrol_soil_parameters_from_run_def

    ident = runtime_identity()
    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    args.output.mkdir(parents=True, exist_ok=False)
    base = args.root / "outputs/research/monthly_coarse_graining"
    for site, teacher in (("109", base / "annual_horizon_20261219/109-boundary"),
                          ("359", base / "stages_20261218/359-boundary")):
        bundle = base / "roll_20261219/bundles" / (site + "-control")
        info = json.loads((bundle / "manifest.json").read_bytes())
        reference = json.loads((teacher / "run.json").read_bytes())
        receipt = info["start"]
        verify(info["package"] == reference["runtime"]["source_sha256"] == ident["source_sha256"], "physical package")
        verify(info["physics"] == reference["physics"], "physics tree")
        for name in ("year", "site", "checkpoint_sha256", "forcing_sha256", "initial_clock"):
            verify(receipt[name] == reference[name], name)
        raw = (bundle / "start.pkl").read_bytes()
        verify(sha(raw) == receipt["checkpoint_sha256"], "restart hash")
        saved = pickle.loads(raw)
        verify(saved["landpoint_id"] == receipt["site"] and saved["end_year"] == receipt["year"] - 1, "restart")
        initial = initial_state(saved["state"])
        verify(initial.clock == receipt["initial_clock"], "initial source clock")
        deck_path = bundle / "used_run.def"
        verify(sha(deck_path.read_bytes()) == info["deck"] == reference["deck_sha256"], "deck")
        deck = read_run_def_values(deck_path)
        params = validate_deck(deck, receipt)
        np.testing.assert_allclose(params, reference["parameters"], atol=1e-13, rtol=0)
        arjv = float(deck["ARJV__00014"])
        np.testing.assert_allclose(arjv, reference["arjv"], atol=1e-13, rtol=0)
        grid = vertical_soil_init(deck)
        verify(grid.nslm == 11, "eleven soil nodes")
        soil = hydrol_soil_parameters_from_run_def(deck)
        diaglev = grid.znt[:grid.nslm]
        stage_file = teacher / "stages.npz"
        verify(sha(stage_file.read_bytes()) == reference["frames"], "teacher stages")
        with np.load(stage_file, allow_pickle=False) as z:
            verify(len(z.files) == 116, "teacher field set")
            frames = {k: z[k] for k in FIELDS}
        np.testing.assert_allclose(frames["dz"], np.broadcast_to(grid.dnh * 1000, frames["dz"].shape), atol=1e-9, rtol=0)
        np.testing.assert_allclose(frames["zz"], np.broadcast_to(grid.znh * 1000, frames["zz"].shape), atol=1e-9, rtol=0)
        inputs = build_daily_inputs(frames, initial, soil, diaglev, params)
        series, stocks, canopy, budget = replay(initial.carbon, inputs.forcing, params)
        raw_rows = (teacher / "days.jsonl").read_bytes()
        verify(sha(raw_rows) == reference["daily"], "teacher ledger")
        rows = [json.loads(x) for x in raw_rows.splitlines()]
        verify(len(rows) == reference["days"] == len(stocks), "teacher days")
        np.testing.assert_array_equal([x["clock"] for x in rows], frames["istp"][:, -1])
        np.testing.assert_array_equal([x["day"] for x in rows], np.arange(1, len(rows) + 1))
        predicted = dict(
            GPP=inputs.forcing[:, 0], NPP=budget.npp, AGB=stocks[:, 0], BGB=stocks[:, 1],
            resp_maint=budget.maintenance, resp_growth=budget.growth, biomass=series[1:, :12].sum(1),
            previous_carbon=series[:-1, :12].sum(1), co2_to_bm=np.zeros(len(rows)),
            bm_to_litter=budget.dead.sum(1), turnover_daily=budget.turnover.sum(1),
        )
        gaps = {}
        for k, value in predicted.items():
            target = np.asarray([row[k] for row in rows])
            delta = np.abs(value - target)
            verify(np.isfinite(value).all(), k)
            gaps[k] = dict(max_abs=float(delta.max()), day=int(delta.argmax() + 1))
        for i, k in enumerate(("lai", "vcmax")):
            np.testing.assert_allclose(frames[k], np.broadcast_to(frames[k][:, :1], frames[k].shape), rtol=0, atol=1e-10)
            delta = np.abs(canopy[:-1, i] - frames[k][:, 0])
            gaps[k + "_entry"] = dict(max_abs=float(delta.max()), day=int(delta.argmax() + 1))
        closure = predicted["biomass"] - predicted["previous_carbon"] - budget.npp + predicted["bm_to_litter"] + predicted["turnover_daily"]
        verify(np.isfinite(series).all() and (series[:, :12] >= 0).all(), "finite nonnegative live stocks")
        verify((series[:, 0] > FLOOR).all() and (series[:, 3] > 0).all(), "occupied forest during replay")
        verify((series[:, 13:] >= 0).all(), "leaf age and fraction")
        np.testing.assert_allclose(series[:, 17:].sum(1), 1, atol=1e-12, rtol=0)
        dest = args.output / site
        dest.mkdir()
        out = dest / "daily.npz"
        np.savez_compressed(out, forcing=inputs.forcing, parameters=params, state=series, canopy=canopy,
                            clock=frames["istp"][:, -1], initial_clock=initial.clock,
                            **inputs.daily, **inputs.memories, **predicted,
                            allocation=budget.allocation, draw=budget.draw, credit=budget.credit,
                            dead=budget.dead, turnover=budget.turnover, balance=closure)
        max_gap = max(x["max_abs"] for x in gaps.values())
        record = dict(command=sys.argv, site=receipt["site"], year=receipt["year"], days=len(rows),
                      clock=[initial.clock, int(frames["istp"][-1, -1])], runtime=ident,
                      python=sys.executable, module=jax_orchidee.__file__,
                      head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      inputs=dict(checkpoint=sha(raw), deck=info["deck"], frames=reference["frames"],
                                  ledger=reference["daily"], bundle=sha((bundle / "manifest.json").read_bytes()),
                                  forcing=reference["forcing_sha256"]),
                      parameters=params.tolist(), arjv=arjv, diaglev=diaglev.tolist(), gaps=gaps,
                      max_abs=max_gap, balance=float(abs(closure).max()),
                      status="matched" if max_gap < 1e-8 else "needs_diagnosis",
                      result=sha(out.read_bytes()), script=sha(Path(__file__).read_bytes()),
                      scripts={p: sha(Path(__file__).with_name(p).read_bytes())
                               for p in ("feedback.py", "carbon_pilot.py")},
                      scope=dict(negative_half_hours=int((frames["gpp"] < 0).sum()),
                                 zero_gpp_days=int((inputs.forcing[:, 0] == 0).sum()),
                                 low_water_half_hours=int(frames["under"].sum()),
                                 resource_range=[float(inputs.forcing[:, -1].min()), float(inputs.forcing[:, -1].max())],
                                 leaf_stock_min=float(series[:, 0].min())),
                      cpu=args.cpu, peak_mib=proc.memory_info().peak_wset / 2**20,
                      wall_s=time.perf_counter() - start_time, cpu_s=time.process_time())
        (dest / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
        print(site, record["status"], gaps, record["peak_mib"], flush=True)
        del frames, inputs, series, budget


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=14)
    run(cli.parse_args())
