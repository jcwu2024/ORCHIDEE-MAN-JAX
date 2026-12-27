"""Drought recovery. Isolate one measured input to DIFFUCO, never to the carry."""

from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from research.monthly_coarse_graining import compact_carbon, compact_run, leaf_tail_check, negative_gpp
from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.compact_carbon import CompactCarbonForcing
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_long, phase_scan
from . import binding, inlet, journal, replicate, source
from .dry_native import SITES, WINDOWS, registered


def inlets(site, previous, params, days):
    def visit(old, day):
        end, (daily, _, _, detail, _) = phase_scan.advance(site, old, params, day, observe=True)
        return end, (daily, detail, old)

    return jax.lax.scan(visit, previous, days)[1]


def isolated(site, batch, humid):
    """Evaluate each measured half-hour on its own. There is no simulated carry."""

    def step(row):
        (plant, level, fast, met), h = row
        _, trial, _ = model.exchange_step(site, plant, fast._replace(humrel=h), met, level)
        return dict(gpp=trial.gpp, active=trial.assimilate)

    return jax.lax.map(step, (batch, humid))


def isolate(operands, record, raw, observed):
    site, days = operands
    tables = {}
    lo, _, days_to_observe = registered(record["site"], record["year"], raw["clock"][0], raw["clock"][-1])
    plant, level, fast, _ = replicate.unpack(observed, observed["old_ae"])
    for d in days_to_observe:
        start = (d - lo) * 48
        j = slice(start, start + 48)
        inputs = (*replicate.select((plant, level, fast), j), replicate.select(days.air, d - 1))

        def apply(h):
            values = jax.device_put((site, inputs, h))
            output, _ = compact_run.execute(exe, *values)
            return jax.device_get(output)

        current = observed["humrel"][j]
        if not tables:
            args = jax.device_put((site, inputs, current))
            exe, record["isolation_build"] = compact_run.compile_checked(physical.bind2(isolated), *args)
        base = apply(current)
        identity = apply(current.copy())
        swap = apply(raw["humrel"][j])
        zero = control.delta(base, identity)
        verify(not zero["bits_different"], "identity exchange intervention")
        observed_diff = control.delta({k: observed[k][j] for k in base}, base)
        # The annual scan remains the bitwise reference. Compare a separately compiled,
        # local-only exchange to that reference and retain every non-identical value.
        np.testing.assert_array_equal(np.sign(base["gpp"]), np.sign(observed["gpp"][j]))
        verify(observed_diff["passed"], "local exchange differs from observed physics")
        ref = raw["gpp"][j]
        active = np.flatnonzero((ref != 0) | (base["gpp"] != 0) | (swap["gpp"] != 0))
        tables[str(d)] = dict(
            original_minus_full=float((observed["gpp"][j] - ref).sum()),
            measured_minus_full=float((base["gpp"] - ref).sum()),
            isolated_minus_full=float((swap["gpp"] - ref).sum()),
            changed_activation=int(np.count_nonzero(base["active"] != swap["active"])),
            zero=zero,
            observed=observed_diff,
            exact_exchange=not observed_diff["bits_different"],
            steps={},
        )
        for k in active:
            a = int(start + k)
            event = tables[str(d)]["steps"][str(k + 1)] = dict(
                clock=int(raw["clock"][a]), trial=float(swap["gpp"][k]), local=float(base["gpp"][k])
            )
            for label, values in (("native", raw), ("unified", observed)):
                h = values["humrel"][a]
                # HYDROL 6637–6669 and 6710 onward. Observe us at the *previous* exit.
                uptake = values["us"][a - 1]
                np.testing.assert_allclose(h, np.sum(uptake), atol=1e-14, rtol=1e-14)
                event[label] = dict(
                    humrel=float(h),
                    gpp=float(values["gpp"][a]),
                    us=uptake.tolist(),
                    roots=values["roots"][a - 1].tolist(),
                    water=values["moisture"][a - 1].tolist(),
                )
    return tables


@jax.jit
def daily_exchange(plant, forcing, params, geometry):
    end, diag = negative_gpp.carbon_step(plant, forcing, params, geometry)
    # Independent full-JAX NPP, age, gap, turnover and VMAX kernels. Like
    # atlas.carbon these are conditional on the same fold and allocation inputs.
    full, stage = leaf_tail_check.native_day(plant, forcing, params, geometry, diag.resource)
    daily = compact_carbon.fold(forcing, params[1], geometry.root_weights)
    parts = compact_carbon.maintenance_parts(plant.carbon[:12], daily[5], daily[6])
    return dict(
        parts=parts,
        before_credit=parts.sum(),
        reserve_after_npp=stage["npp_stock"][7],
        local_source=leaf_tail_check.vector(full),
        local_compact=leaf_tail_check.vector(leaf_tail_check.values(end, diag)),
        carbon=end.carbon,
        gpp=diag.gpp,
        npp=diag.npp,
        maintenance=diag.resp_maint,
        growth=diag.resp_growth,
        agb=diag.agb,
        bgb=diag.bgb,
        balance=diag.balance,
        valid=diag.valid,
    )


def carbon_cross(s, params, boundaries, days, observed, raw, daily, window):
    """Keep the morning pools and measured T/water intact. Replace only the observed GPP vector in a local diagnostic."""
    lo, _, events = window
    report = {}
    for day in events:
        sl = slice((day - lo) * 48, (day - lo + 1) * 48)
        plant = jax.tree.map(lambda v: v[day - 1], boundaries.column.plant)
        f = CompactCarbonForcing(
            observed["gpp"][sl],
            days.air.temp_air[day - 1],
            observed["growth"][sl],
            observed["stempdiag"][sl],
            observed["shumdiag"][sl],
        )

        def compute(met):
            result = jax.device_get(daily_exchange(plant, met, params, s.geometry))
            verify(bool(result["valid"]) and abs(float(result["balance"])) < 1e-8, "invalid isolated carbon result")
            return result

        original = compute(f)
        zero = compute(f._replace(gpp=f.gpp.copy()))
        other = compute(f._replace(gpp=raw["gpp"][sl]))
        verify(not control.delta(original, zero)["bits_different"], "identity GPP substitution")
        keys = ("gpp", "npp", "agb", "bgb", "maintenance", "growth")
        control_obs = np.array([original[k] for k in keys])
        answer = np.array([other[k] for k in keys])
        ref = raw["days"][day - 2, :6]
        delta = control.delta(dict(obs=daily.obs[day - 1 : day]), dict(obs=control_obs[None]))
        verify(
            delta["passed"] and np.sign(control_obs[0]) == np.sign(daily.obs[day - 1, 0]),
            "different local carbon branch",
        )
        np.testing.assert_allclose(answer[0], ref[0], rtol=1e-13, atol=1e-13)
        conditional = []
        for row in (original, other):
            m = control.delta(dict(day=row["local_source"]), dict(day=row["local_compact"]))
            conditional.append(
                dict(
                    vector=m,
                    demand=float(row["before_credit"]),
                    parts=row["parts"].tolist(),
                    implied_credit=float(row["before_credit"] - row["maintenance"]),
                    reserve_after_npp=float(row["reserve_after_npp"]),
                )
            )
        report[str(day)] = dict(
            same_dawn_source=conditional,
            original_reserve_full=float(raw["stocks"][day - 3, 7]),
            final_reserve_full=float(raw["stocks"][day - 2, 7]),
            reserve=float(plant.carbon[7]),
            native=ref.tolist(),
            unified=control_obs.tolist(),
            isolated=answer.tolist(),
            control=delta,
            identity_bits=control.delta(original, zero)["bits_different"],
            reserve_out=[float(row["carbon"][7]) for row in (original, other)],
            post_balance=[float(row["balance"]) for row in (original, other)],
        )
    return report


def run(args, record):
    name, pin = args.candidate
    verify(Path(name).name == name and name.startswith("dry_native-" + args.case + "-"), "dry trace")
    path = args.root / source.OUT / name
    trace = store.sealed(path, pin)[0]
    verify(
        trace["site"] == args.case
        and (args.case, trace["year"]) in WINDOWS
        and not trace["control"]["bits_different"]
        and not trace["delta"]["bits_different"],
        "native observer",
    )
    year = trace["year"]
    window = registered(args.case, year, trace["start"], trace["stop"])
    lo, hi, _ = window
    case = binding.Bound(args.root, args.case, trace["reference"])
    case.annotate(record)
    where, r = binding.sealed(args.root, journal.PINS[args.case], "forward", args.case)
    verify(
        case.weather["njsc"] == 2
        and r["identity"] == case.identity == trace["identity"]
        and not r["control"]["bits_different"]
        and r["sources"]["phase_scan.py"] == record["sources"]["phase_scan.py"],
        "original unified station",
    )
    raw = pkg.read_npz(path / "trace.npz", trace["trace"])
    row = r["runs"]["plain"]
    y = year - 1961
    clock = y * 17520
    previous = phase_long.restore(phase_long.read(where / "plain", row, str(year - 1)), clock)
    start, weather = case.inputs(2010)
    site, params = start["site"], start["params"]
    sl = slice(y * 365, y * 365 + hi)
    days = jax.tree.map(lambda x: x[sl], weather)
    args0 = jax.device_put((site, previous, params, days))
    with patch.object(phase_scan, "interval", inlet.compact(phase_scan.interval)):
        exe, record["build"] = compact_run.compile_checked(physical.bind2(inlets), *args0)
    result, record["call"] = compact_run.execute(exe, *args0)
    daily, detail, states = jax.device_get(result)
    saved = phase_long.read(where / "plain", row, "daily")
    record["daily"] = control.delta({k: v[sl] for k, v in saved.items()}, pkg.flatten(daily))
    lab = phase_long.read(where / "labels", r["runs"]["labels"], "labels-" + str(1965 + 5 * (y // 5)))
    sel = {
        k: lab[k][(y % 5) * 365 : (y % 5) * 365 + hi]
        for k in detail
        if k in lab and lab[k].shape[1:] == detail[k].shape[1:]
    }
    record["half"] = control.delta(sel, {k: detail[k] for k in sel})
    verify(
        len(sel) == 12 and not record["daily"]["bits_different"] and not record["half"]["bits_different"],
        "diagnostic replay changed the original",
    )
    obs = {k: v[lo - 1 :].reshape((-1, *v.shape[2:])) for k, v in detail.items()}
    obs["moisture"] = obs.pop("mc")
    for x in (raw, obs):
        inlet.warm(x)
    prefix = {}
    for k, base, actual in (
        ("roots", raw["end_roots"][: hi - 1], daily.roots[1:]),
        ("mc", raw["end_mc"][: hi - 1], daily.moisture[1:]),
    ):
        diff = abs(base - actual)
        prefix[k] = dict(
            max_abs=float(diff.max()), above_days=(np.flatnonzero(np.any(diff > 1e-8, axis=1)) + 2).tolist()
        )
        if k == "roots":
            prefix["support_days"] = (np.flatnonzero(np.any((base > 0) != (actual > 0), axis=1)) + 2).tolist()
    record["end_of_day_since_day2"] = prefix
    obs["clock"] = np.arange(clock + (lo - 1) * 48 + 1, clock + hi * 48 + 1)
    np.testing.assert_array_equal(obs["clock"], raw["clock"])
    for key in ("humrel", "qsurf"):
        np.testing.assert_array_equal(raw[key][1:], raw["exit_" + key][:-1])
    record.update(
        site=args.case,
        year=year,
        identity=case.identity,
        source=journal.PINS[args.case][1],
        native=args.candidate,
        diagnostic=True,
        usable_for_restart=False,
        positive_gpp_mask_changes=int(np.sum((raw["gpp"] > 0) != (obs["gpp"] > 0))),
        wet_gate_changes=int(np.sum((raw["humrel"] > 1e-8) != (obs["humrel"] > 1e-8))),
        root_active_changes=int(np.sum((raw["roots"] > 0) != (obs["roots"] > 0))),
        active_layers=sorted((np.flatnonzero(np.any(obs["roots"] > 0, axis=0)) + 1).tolist()),
        first_different_wet_clock=next(
            (int(c) for c in raw["clock"][(raw["humrel"] > 1e-8) != (obs["humrel"] > 1e-8)]), None
        ),
        first_different_gpp_clock=next((int(c) for c in raw["clock"][abs(raw["gpp"] - obs["gpp"]) > 1e-8]), None),
        native_active_layers=sorted((np.flatnonzero(np.any(raw["roots"] > 0, axis=0)) + 1).tolist()),
        max_abs={k: float(abs(obs[k].astype(float) - raw[k]).max()) for k in sorted(obs.keys() & raw.keys())},
        trace=store.saved(args.output / "unified.npz", obs),
    )
    record["exchanges"] = isolate((site, days), record, raw, obs)
    record["carbon_cross"] = carbon_cross(site, params, states, days, obs, raw, daily, window)
    case.db.finish()
    for k, v in record["exchanges"].items():
        print(k, v["original_minus_full"], v["isolated_minus_full"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=SITES, candidate=True)
