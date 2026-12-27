"""Local conditioning of the HYDROL bare-soil evaporation diagnosis.

The source budget is observed, never replaced by the imposed flux. Its
residual relative to that flux is informative on a no-retry, ice-free step.
See hydrol.f90, hydrol_soil 6863-7174 and 7348-7356, and diffuco.f90,
diffuco_bare 1676. All experimental changes below are tangent probes only.
"""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import hydrol
from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_water as water
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import eco_gain, eco_probes, experiment, native_check
from . import eco_round as day


def observe(site, air, path, cover):
    """Read the actual normal and diagnostic solves at each unmodified inlet."""
    dummy = hydrol.hydrol_alt_residual_solve_step
    budget = water._bare_limit
    exchange = model.exchange_step
    coef = hydrol.hydrol_soil_coef_mineral_profile_from_tables
    alternate = hydrol.hydrol_alt_residual_all_tiles_from_results

    def step(_, row):
        met, fast = row
        values = {}
        decisions = {}

        def collect_dummy(**kw):
            out = dummy(**kw)
            values.update(top=kw["flux_top"][0], mc_d=out.mc_after[0])
            decisions.update(retry=out.resolv_alt[0], ice=jnp.any(kw["profil_froz"] > 0))
            return out

        def collect_coef(**kw):
            result = coef(**kw)
            decisions.update(dummy_bin=result.bin_i[0])
            return result

        def collect_alternate(*args, **kw):
            with patch.object(hydrol, "hydrol_soil_coef_mineral_profile_from_tables", collect_coef):
                return alternate(*args, **kw)

        def collect_budget(tmc, alt, bottom, potential, bare, litter, wilt, residual, under):
            lim = budget(tmc, alt, bottom, potential, bare, litter, wilt, residual, under)
            values.update(
                tmc=tmc,
                tmc_d=alt,
                bottom=bottom,
                evapot=potential,
                bare=bare,
                litter=litter,
                wilt=wilt,
                residual=residual,
                limit=lim,
            )
            decisions.update(
                under=under,
                evaporates=potential > 1e-8,
                full=litter > wilt,
                above_res=litter > residual,
                zero=lim == 0,
                capped=lim == 1,
            )
            return lim

        def collect_exchange(*args):
            result = exchange(*args)
            _, xx, _ = result
            previous = fast[0].soil.limit
            values.update(inlet=previous, beta4=xx.vbeta4, ceiling=1.0 - (xx.vbeta2 + xx.vbeta3))
            decisions.update(limit_controls=xx.vbeta4 == previous)
            return result

        with (
            patch.object(hydrol, "hydrol_alt_residual_solve_step", collect_dummy),
            patch.object(hydrol, "hydrol_alt_residual_all_tiles_from_results", collect_alternate),
            patch.object(water, "_bare_limit", collect_budget),
            patch.object(model, "exchange_step", collect_exchange),
        ):
            (new, _), gpp = day.hop(site, met, fast, cover)
        values.update(mc=new.soil.soil.mc, gpp=gpp)
        return None, (values, decisions)

    return jax.lax.scan(step, None, (air, path))[1]


def tangent(site, air, path, cover, delta, dc):
    return jax.jvp(lambda x, c: observe(site, air, x, c), (path, cover), (delta, dc), has_aux=True)


def split(raw, site):
    """Two independent budget checks, restricted to the observed interior branch.

    Differences are raw plus-minus differences without division by 2h.
    The layer integral is linear. Contrast integrating the *measured change*
    with subtracting the two stored column totals. Retain the solve remainder
    and bottom flux separately. No higher-precision model is assumed.
    """
    x, lo, hi, j = [raw[k] for k in ("base", "minus", "plus", "linear")]
    m = raw["mask"]

    def delta(k):
        return hi[k] - lo[k]

    def err(k):
        return delta(k) - j[k]

    def integral(a):
        return np.asarray(hydrol.hydrol_total_moisture_content(a, site.water.dz))

    def balance(a):
        return a["tmc"] - a["tmc_d"] - a["bottom"]

    w = balance(x)
    changed = balance(hi) - balance(lo)
    response = balance(j)
    rec = dict(
        water=w,
        delta_water=changed,
        linear_water=response,
        closure=w - x["top"],
        tangent_closure=response - j["top"],
        arm_closure=changed - delta("top"),
    )
    rec["aggregation"] = delta("tmc") - delta("tmc_d") - integral(delta("mc")) + integral(delta("mc_d"))
    rec["layers"] = integral(err("mc")) - integral(err("mc_d"))
    rec["bottom"] = -err("bottom")
    rec["unassigned_water"] = changed - response - (rec["aggregation"] + rec["layers"] + rec["bottom"])
    active = m["evaporates"] & m["above_res"] & ~m["under"] & ~m["zero"] & ~m["capped"]
    multiplier = np.where(active, np.where(m["full"], 1.0, 0.5) / np.where(active, x["evapot"], 1.0), 0.0)
    weight = x["bare"] * multiplier
    rec["sensitivity"] = weight
    rec["budget_part"] = weight * (changed - response)
    rec["top_part"] = weight * err("top")
    rec["closure_part"] = weight * (rec["arm_closure"] - rec["tangent_closure"])
    rec["bare_part"] = w * multiplier * err("bare")
    rec["potential_part"] = -x["limit"] / np.where(active, x["evapot"], 1.0) * active * err("evapot")
    rec["local_limit"] = err("limit")
    rec["unassigned_limit"] = err("limit") - rec["budget_part"] - rec["bare_part"] - rec["potential_part"]
    return rec


def run(args, record):
    _, row, _, start, met = ec.prepare(args, record)
    prior, gain = native_check.linked(args, args.candidate)
    folder, trace = native_check.linked(args, gain["trace"])
    verify(
        row["files"] == trace["files"] == gain["files"] and gain["site"] == trace["site"] == args.case, "bare source"
    )
    site = start["site"]
    invoke = ec.execute(record)
    record.update(trace=gain["trace"], gain=args.candidate, through=1961, first_clock=193, last_clock=720, checks={})

    def call(label, fn, tag, *items):
        return jax.tree.map(np.asarray, invoke(label, fn, tag, *ec.device(*items)))

    def read(name):
        return pkg.read_npz(folder / (name + ".npz"), trace["files_by_call"][name])

    for key, source in gain["checks"].items():
        dd, axis, h = source["day"], source["axis"], source["h"]
        if dd not in (5, 15):
            continue
        r = record["checks"][key] = dict(day=dd, h=h, axis=axis, control={}, changes={})
        arrays = pkg.read_npz(prior / (key + ".npz"), source["file"])
        air = jax.tree.map(lambda a: a[dd - 1], met.air)
        raw = {"dz": np.asarray(site.water.dz)}

        def evaluate(tag, name):
            state, cover = day.opening(eco_probes.packet(read(name), dd))
            y = call("rollout", day.rollout, key + " " + tag, site, air, state, cover)
            path = y[1][0]
            values, masks = call("observe", observe, key + " " + tag, site, air, path, cover)
            want = eco_gain.outgoing(y)[0].soil
            checks = {}
            for field, expected in (("limit", want.limit), ("mc", want.soil.mc), ("gpp", y[1][1])):
                checks[field] = ec.zero(values[field], expected)
                np.testing.assert_allclose(values[field], expected, atol=2e-9, rtol=1e-10)
            r["control"][tag] = checks
            raw[tag] = values
            raw["mask" if tag == "base" else tag + "_mask"] = masks
            return path, cover

        path, cover = evaluate("base", "base")
        low = evaluate("minus", f"{axis}-{h:g}-minus")
        high = evaluate("plus", f"{axis}-{h:g}-plus")
        delta, dcover = jax.tree.map(lambda a, b: b - a, low, high)
        raw["primal"], raw["linear"], raw["jvp_mask"] = call(
            "tangent", tangent, key, site, air, path, cover, delta, dcover
        )
        for tag in ("minus", "plus", "jvp"):
            r["changes"][tag] = eco_probes.changes(raw["mask"], raw[tag + "_mask"])
        r["control"]["jvp"] = {k: ec.zero(v, raw["base"][k]) for k, v in raw["primal"].items()}
        verify("dummy_bin" in raw["mask"], "missing dummy coefficient")
        result = raw["budget"] = split(raw, site)
        r["external"] = ec.zero(result["local_limit"], arrays["error.fast.soil.limit"] * (2 * h))
        zero = jax.tree.map(np.zeros_like, path)
        dc = jax.tree.map(np.zeros_like, cover)
        jac = []
        for i in range(48):
            soil = zero[0].soil._replace(limit=np.eye(48)[i])
            impulse = (zero[0]._replace(soil=soil), zero[1])
            _, response = call(
                "propagate",
                eco_gain.propagate,
                key + " " + str(i + 1),
                site,
                air,
                path,
                cover,
                zero,
                dc,
                impulse,
                False,
            )
            jac.append(response)
        jac = np.stack(jac)
        np.testing.assert_array_equal(np.tril(jac), 0.0)
        raw["response"] = jac
        raw["measured"] = arrays["error.fast.soil.limit"]
        r["contribution"] = {
            k: float(v @ jac.sum(1) / (2 * h)) for k, v in result.items() if k.endswith("_part") or k.endswith("_limit")
        }
        r["by_field"] = float(raw["measured"] @ jac.sum(1))
        r["soil_total"] = source["via"]["soil"]
        r["file"] = store.saved(args.output / (key + ".npz"), pkg.flatten(raw))
        print(key, r["external"], r["changes"], r["by_field"], r["soil_total"], r["contribution"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES[:1], candidate=True)
