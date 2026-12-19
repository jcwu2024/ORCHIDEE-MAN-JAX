"""Audit flux_day against the one preselected training-year boundary."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import enerbil as en

from . import canopy_bridge as bridge
from . import compact_package as package
from . import compact_safe_c3, compact_water, flux_day, shared_data
from .compact_exchange import ExchangeInputs
from .delivery_capture import verify
from .fit_water import identity, scripts
from .memory_inputs import runtime


def source(site, plant, air, z, initial_store, boundary):
    """Independent source exchange on recorded entry stores, followed by HYDROL."""
    n = jnp.ones_like(z["humrel"])
    rho = en.sechiba_air_density_from_pb_temp_air(air.pb, air.temp_air)
    cap = site.water.interception_capacity * plant.veget * plant.lai
    args = ExchangeInputs(
        air.swdown,
        air.qair,
        z["qsurf"],
        air.temp_air,
        n * plant.temp_growth,
        air.pb,
        n,
        jnp.zeros_like(n),
        z["old_temp"],
        air.ccanopy,
        n * plant.vcmax,
        n * site.arjv,
        n * site.salt,
        n * z["inundation"],
        z["humrel"],
        n * plant.veget,
        n * site.heat.veget_max[0, 1],
        n * plant.lai,
        boundary["store_in"],
        n * cap,
        boundary["rstruct_in"],
        boundary["effective_bare"],
        boundary["speed_drag"],
        rho,
        n * (1.0 - plant.veget),
    )
    x = jax.vmap(compact_safe_c3.exchange, in_axes=(None, 0))(site.exchange, args)
    exchange = (1.0 - x.vbeta1) * boundary["energy_exchange"]
    wet, bare, transp = x.vbeta2 * exchange, x.vbeta4 * exchange, x.vbeta3 * exchange

    def soil(store, rain, wet_step):
        water = compact_water.WaterState(None, store, None, None)
        flux = compact_water.WaterExchange(rain, wet_step, None, None, None, None, plant.veget, plant.lai)
        end, _, ground = compact_water.interception(site.water, water, flux)
        return end, ground

    end, ground = jax.vmap(soil)(boundary["store_in"], air.precip_rain, wet)
    return dict(
        transpir=transp,
        wet=wet,
        bare=bare,
        ground=ground,
        store=end,
        gpp=x.gpp,
        active=x.assimilate,
        rstruct=x.rstruct,
        vbeta1=x.vbeta1,
        vbeta2=x.vbeta2,
        vbeta3=x.vbeta3,
        vbeta4=x.vbeta4,
    )


def autonomous(site, initial, days, labels, boundary):
    """The sole prognostic water input is the original scalar store."""

    def step(carry, row):
        store, prior = carry
        day, z, b = row
        plant = initial.plant._replace(**{k: z[k] for k in ("lai", "veget", "vcmax", "temp_growth")})
        canopy = bridge.Canopy(*(b[k] for k in ("gpp", "gsmean", "assimilate", "resistance", "rveget", "rstruct")))
        out = flux_day.exchange(
            site,
            plant,
            day.air,
            z["humrel"],
            canopy,
            store,
            prior,
            z["old_temp"],
            b["speed_drag"],
            b["effective_bare"],
            b["energy_exchange"],
        )
        return (out.store[-1], canopy.rstruct[-1]), out

    return jax.lax.scan(step, (initial.fast.soil.store, initial.fast.rstruct), (days, labels, boundary))


def error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    verify(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "invalid comparison")
    return dict(max_abs=float(np.abs(a - b).max()), zeros_changed=int(np.count_nonzero((a == 0) != (b == 0))))


def run(args):
    t = time.perf_counter()
    proc, ident = runtime(args)
    meta = identity(args)
    roster = shared_data.roster(args.panel, "train")
    row = next(r for r in roster["rows"] if r["site"] == "021.0-111.0")
    verify(row["status"] == "admitted", "training site")
    case = shared_data.load_case(args.panel, ident, meta["physics"], row)
    _, z = shared_data.reference(args.panel, row, case, "base")
    info = json.loads((args.boundary / "run.json").read_bytes())
    proof = info["training"]
    verify(
        proof["site"] == row["site"]
        and proof["arm_sha"] == row["arms"]["base"]
        and proof["case"] == row["case"]
        and proof["days"] == 365,
        "boundary provenance",
    )
    verify(scripts(("canopy_bridge",))["canopy_bridge"] == info["source"], "boundary source")
    raw = package.read_npz(args.boundary / "boundary.npz", proof["boundary_sha"])
    np.testing.assert_array_equal(raw["clock"], z["clock"][:365])
    labels = {
        k: np.asarray(z[k][:365])
        for k in (
            "lai",
            "veget",
            "vcmax",
            "temp_growth",
            "humrel",
            "qsurf",
            "inundation",
            "temp_sol",
            "wet",
            "bare",
            "transpir",
            "store",
        )
    }
    labels["old_temp"] = np.r_[float(case.state.fast.ground_temperature), labels["temp_sol"].ravel()[:-1]].reshape(
        365, 48
    )
    bd = {
        k: raw[k]
        for k in (
            "gpp",
            "gsmean",
            "assimilate",
            "resistance",
            "rveget",
            "rstruct",
            "speed_drag",
            "effective_bare",
            "energy_exchange",
            "store_in",
            "rstruct_in",
        )
    }
    days = jax.tree.map(lambda x: x[:365], case.days)
    inputs = jax.device_put((case.site, case.state, days, labels, bd))
    tick = time.perf_counter()
    exe = jax.jit(autonomous).lower(*inputs).compile()
    compile_s = time.perf_counter() - tick
    tick, cpu = time.perf_counter(), time.process_time()
    _, prediction = jax.block_until_ready(exe(*inputs))
    elapsed = dict(wall_s=time.perf_counter() - tick, cpu_s=time.process_time() - cpu)
    pred = jax.device_get(prediction)
    label_checks = {k: error(getattr(pred, k), labels[k]) for k in ("transpir", "wet", "bare")}
    label_checks["store"] = error(np.asarray(pred.store)[:, -1], labels["store"])
    label_checks["store_in"] = error(
        np.r_[float(case.state.fast.soil.store), np.asarray(pred.store).ravel()[:-1]].reshape(365, 48), raw["store_in"]
    )
    verify(
        max(v["max_abs"] for v in label_checks.values()) < 1e-8
        and not any(v["zeros_changed"] for v in label_checks.values()),
        ("autonomous reference", label_checks),
    )
    ref = jax.jit(source)
    source_checks = {
        k: 0.0 for k in ("transpir", "wet", "bare", "ground", "store", "vbeta1", "vbeta2", "vbeta3", "vbeta4")
    }
    zero_changes = dict.fromkeys(("transpir", "wet", "bare"), 0)
    wet_gate_cases = []
    pred_enter = np.r_[float(case.state.fast.soil.store), np.asarray(pred.store).ravel()[:-1]].reshape(365, 48)
    first_args = None
    source_time = 0.0
    for i in range(365):
        site, init, ds, ls, bs = inputs
        plant = init.plant._replace(**{k: ls[k][i] for k in ("lai", "veget", "vcmax", "temp_growth")})
        daily = jax.tree.map(lambda a: a[i], ds.air)
        one_z = {k: v[i] for k, v in ls.items()}
        one_b = {k: v[i] for k, v in bs.items()}
        a = (site, plant, daily, one_z, one_b["store_in"][0], one_b)
        start = time.perf_counter()
        observed = jax.device_get(ref(*a))
        source_time += time.perf_counter() - start
        for j in np.flatnonzero((np.asarray(pred.wet[i]) == 0) != (np.asarray(observed["wet"]) == 0)):
            wet_gate_cases.append(
                dict(
                    day=i + 1,
                    half_hour=int(j) + 1,
                    predicted_store=float(pred_enter[i, j]),
                    recorded_store=float(raw["store_in"][i, j]),
                    predicted_wet=float(pred.wet[i, j]),
                    source_wet=float(observed["wet"][j]),
                    rain=float(daily.precip_rain[j]),
                    energy=float(one_b["energy_exchange"][j]),
                )
            )
        for k in source_checks:
            e = error(getattr(pred, k)[i], observed[k])
            source_checks[k] = max(source_checks[k], e["max_abs"])
            if k in zero_changes:
                zero_changes[k] += e["zeros_changed"]
        if first_args is None:
            first_args = site, plant, daily, one_z, one_b
    verify(max(source_checks.values()) < 1e-8, ("source mismatch", source_checks, zero_changes))
    # Fixed boundaries and initial storage, directional JVP versus VJP dot product.
    site, plant, air, zz, bb = first_args
    canopy = bridge.Canopy(*(bb[k] for k in ("gpp", "gsmean", "assimilate", "resistance", "rveget", "rstruct")))

    def f(s):
        v = flux_day.exchange(
            site,
            plant,
            air,
            zz["humrel"],
            canopy,
            s,
            bb["rstruct_in"][0],
            zz["old_temp"],
            bb["speed_drag"],
            bb["effective_bare"],
            bb["energy_exchange"],
        )
        return jnp.stack((v.transpir, v.wet, v.bare, v.store), axis=-1)

    fwd = jax.jit(lambda s: jax.jvp(f, (s,), (jnp.ones_like(s),)))
    value, tangent = jax.device_get(fwd(bb["store_in"][0]))
    grad = float(jax.jit(jax.grad(lambda s: jnp.sum(f(s))))(bb["store_in"][0]))
    verify(np.isfinite(tangent).all() and np.isfinite(grad), "nonfinite derivative")
    gap = abs(grad - float(tangent.sum()))
    verify(gap < 1e-8, ("AD dot mismatch", gap))
    fast_exe = jax.jit(flux_day.exchange)
    ref_exe = jax.jit(source)
    fast_args = (
        site,
        plant,
        air,
        zz["humrel"],
        canopy,
        bb["store_in"][0],
        bb["rstruct_in"][0],
        zz["old_temp"],
        bb["speed_drag"],
        bb["effective_bare"],
        bb["energy_exchange"],
    )
    ref_args = (site, plant, air, zz, bb["store_in"][0], bb)

    def fast_call():
        return fast_exe(*fast_args)

    def reference_call():
        return ref_exe(*ref_args)

    jax.block_until_ready((fast_call(), reference_call()))
    timings = {"flux_day": [], "full_source_c3": []}
    for repeat in range(5):
        order = (("flux_day", fast_call), ("full_source_c3", reference_call))
        for key, call in order if repeat % 2 == 0 else reversed(order):
            start = time.perf_counter()
            for _ in range(100):
                jax.block_until_ready(call())
            timings[key].append((time.perf_counter() - start) * 10)
    timing_ms = {
        key: dict(samples_ms_per_day=sample, median_ms_per_day=statistics.median(sample))
        for key, sample in timings.items()
    }
    report = dict(
        **meta,
        runtime=ident,
        selection=roster["selection"],
        site=row["site"],
        receipt=row,
        boundary=proof,
        source=scripts(
            ("canopy_bridge", "flux_day", "flux_day_check", "compact_safe_c3", "compact_exchange", "compact_water")
        ),
        compile_s=compile_s,
        execution=elapsed,
        source_conditional_wall_s=source_time,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        label=label_checks,
        source_max_abs=source_checks,
        zero_changes=zero_changes,
        wet_gate_cases=wet_gate_cases,
        max_balance=float(np.max(abs(pred.balance))),
        jvp_vjp_gap=gap,
        jvp_norm=float(np.linalg.norm(tangent)),
        vjp=grad,
        benchmark=timing_ms,
        store_zero_steps=int(np.count_nonzero(raw["store_in"] == 0)),
        wet_negative=int(np.count_nonzero(labels["wet"] < 0)),
        transp_zero_steps=int(np.count_nonzero(labels["transpir"] == 0)),
        environment={
            k: os.getenv(k) for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        wall_s=time.perf_counter() - t,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "label",
                    "source_max_abs",
                    "zero_changes",
                    "max_balance",
                    "execution",
                    "peak_mib",
                    "jvp_vjp_gap",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "panel", "cache", "boundary", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--cpu", type=int, default=14)
    run(p.parse_args())
