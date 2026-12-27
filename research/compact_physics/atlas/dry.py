"""Local drought recovery on 273. Isolate one measured input to DIFFUCO, never to the carry."""

from pathlib import Path

import jax
import numpy as np

from research.monthly_coarse_graining import compact_model as model
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, negative_gpp
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.compact_carbon import CompactCarbonForcing
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_long, phase_scan
from . import binding, journal, source
from .dry_native import SITE, WINDOWS


def inlets(site, previous, params, days):
    def visit(old, day):
        end, (daily, _, _, detail, _) = phase_scan.advance(site, old, params, day, observe=True)
        return end, (daily, detail, old)

    return jax.lax.scan(visit, previous, days)[1]


def isolated(site, previous, air, humid):
    col = previous.column

    def step(carry, row):
        met, h = row
        fast = carry[0]
        new, (_, _, _, _, trace) = phase_scan.interval(site, col.plant, col.inundation, carry, met, observe=True)
        # A read-only second exchange. Only the original physical calculation updates the carry.
        _, trial, _ = model.exchange_step(site, col.plant, fast._replace(humrel=h), met, col.inundation)
        return new, dict(gpp=trace["gpp"], humrel=fast.humrel, trial=trial.gpp, active=trial.assimilate)

    return jax.lax.scan(step, (col.fast, previous.liquid), (air, humid))


def isolate(operands, record, raw, observed):
    site, boundaries, days = operands
    tables = {}
    lo, _, days_to_observe = WINDOWS[record["year"]]
    for d in days_to_observe:
        start = (d - lo) * 48
        j = slice(start, start + 48)
        init, met = jax.tree.map(lambda x: x[d - 1], (boundaries, days.air))
        verify(init.frozen.max() == 0 and init.column.fast.thermal.ptn.min() > 274.15, "warm phase only")

        def apply(h):
            values = jax.device_put((site, init, met, h))
            output, _ = compact_run.execute(exe, *values)
            return jax.device_get(output)

        if not tables:
            args = jax.device_put((site, init, met, observed["humrel"][j]))
            exe, record["isolation_build"] = compact_run.compile_checked(physical.bind2(isolated), *args)
        control_state, base = apply(observed["humrel"][j])
        other_state, swap = apply(raw["humrel"][j])

        def pack(state):
            return pkg.flatten(dict(fast=state[0], liquid=state[1]))

        zero = control.delta(
            dict(gpp=observed["gpp"][j], humrel=observed["humrel"][j], trial=observed["gpp"][j]),
            {k: base[k] for k in ("gpp", "humrel", "trial")},
        )
        feedback = control.delta(pack(control_state), pack(other_state))
        verify(not zero["bits_different"] and not feedback["bits_different"], "exchange changed the control")
        np.testing.assert_array_equal(base["gpp"], swap["gpp"])
        ref = raw["gpp"][j]
        active = np.flatnonzero((ref != 0) | (base["gpp"] != 0) | (swap["trial"] != 0))
        # Propagated daily budgets remain the independently evolved values. This is only a sum of local probes.
        tables[str(d)] = dict(
            original_minus_full=float((base["gpp"] - ref).sum()),
            isolated_minus_full=float((swap["trial"] - ref).sum()),
            changed_activation=int(np.count_nonzero(base["active"] != swap["active"])),
            zero=zero,
            feedback=feedback,
            steps={},
        )
        for k in active:
            a = int(start + k)
            event = tables[str(d)]["steps"][str(k + 1)] = dict(
                clock=int(raw["clock"][a]), trial=float(swap["trial"][k])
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
    return dict(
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


def carbon_cross(s, params, boundaries, days, observed, raw, daily, year):
    """Keep the morning pools and measured T/water intact. Replace only the observed GPP vector in a local diagnostic."""
    lo, _, events = WINDOWS[year]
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
        report[str(day)] = dict(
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
    verify(Path(name).name == name and name.startswith("dry_native-" + SITE + "-"), "dry trace")
    path = args.root / source.OUT / name
    trace = store.sealed(path, pin)[0]
    verify(
        trace["site"] == SITE
        and trace["year"] in WINDOWS
        and not trace["control"]["bits_different"]
        and not trace["delta"]["bits_different"],
        "native observer",
    )
    year = trace["year"]
    lo, hi, _ = WINDOWS[year]
    case = binding.Bound(args.root, SITE, trace["reference"])
    case.annotate(record)
    where, r = binding.sealed(args.root, journal.PINS[SITE], "forward", SITE)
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
    obs["clock"] = np.arange(clock + (lo - 1) * 48 + 1, clock + hi * 48 + 1)
    np.testing.assert_array_equal(obs["clock"], raw["clock"])
    for key in ("humrel", "qsurf"):
        np.testing.assert_array_equal(raw[key][1:], raw["exit_" + key][:-1])
    record.update(
        site=SITE,
        year=year,
        identity=case.identity,
        source=journal.PINS[SITE][1],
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
        max_abs={k: float(abs(obs[k] - raw[k]).max()) for k in sorted(obs.keys() & raw.keys())},
        trace=store.saved(args.output / "unified.npz", obs),
    )
    record["exchanges"] = isolate((site, states, days), record, raw, obs)
    record["carbon_cross"] = carbon_cross(site, params, states, days, obs, raw, daily, year)
    case.db.finish()
    for k, v in record["exchanges"].items():
        print(k, v["original_minus_full"], v["isolated_minus_full"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=(SITE,), candidate=True)
