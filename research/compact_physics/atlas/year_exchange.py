"""One bounded 1974 factorial control on the historical warm-site gate, never a replacement simulation."""

from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_long, phase_scan, phase_window
from .. import transition as tr
from . import replay, source

SITE = "101.0-117.0"
YEAR = 1974
START = (YEAR - 1961) * 365
SCANS = {
    "prior": "c034fa722686a73294691f2a4624ba63352f965fb1572bd7bce78757fc4ee481",
    "signed": "41650903fe013555b6e177473df74ae8190f1ccab835c11f5ce275b48b16c0bb",
}
PIN = "f76ee64c35bf6a0e68cad9739a0a60a07f9c29ceb1b8fc1449b7118925ebb3db"
MC = "column.fast.soil.soil.mc"
CAP = "column.fast.thermal.soilcap"


def window(v):
    return {k: x[START : START + 365] for k, x in v.items()}


def observe(original):
    """Tap the actual entrance of the heat call. Do not treat the final packet as a previous temperature."""

    def step(site, plant, inundation, carry, air, *, observe):
        info = dict(thermal=carry[0].thermal, roots=carry[0].soil.soil.roots, pb=air.pb)
        solve = tr.diagnostics

        def read(s, mc, liquid, roots, under):
            info["under"] = under
            return solve(s, mc, liquid, roots, under)

        with patch.object(tr, "diagnostics", read):
            nxt, (forcing, ledger, ice, stats, _) = original(site, plant, inundation, carry, air, observe=False)
        info["surface"] = nxt[0].ground_temperature
        return nxt, (forcing, ledger, ice, stats, info)

    return step


def local(site, before, water):
    """HYDROL diagnostics and THERMOSOIL from one measured water profile, without any subsequent step."""
    _, _, moist = tr.diagnostics(site, *water, before["roots"], before["under"])
    out, _ = tr.heat(site, before["thermal"], moist, before["surface"], before["pb"])
    return dict(soilcap=out.soilcap, soilcap_pft=out.soilcap_pft)


def nominal(case, root, record, version):
    prior = version == "prior"
    folder = (root.parent / "20261226-unified" if prior else root) / ("station-" + SITE + "-01")
    pin = replay.PANEL[SITE] if prior else PIN
    report = store.sealed(folder, pin)[0]
    path, run = replay.physical(folder, report)
    verify(
        report["passed"] == prior
        and report["reference"] == case.pins["native"]
        and run["site"] == SITE
        and run["arm"] == "base"
        and run["identity"] == case.identity
        and run["runtime"] == record["runtime"]
        and run["physics"] == record["physics"]
        and all(run["sources"][k] == record["sources"][k] for k in ("transition.py", "phase_long.py"))
        and run["sources"]["phase_scan.py"] == SCANS[version],
        "different warm control",
    )
    plain = run["runs"]["plain"]

    def load(k):
        return phase_long.read(path / "plain", plain, k)

    d = load("daily")
    verify(len(d["obs"]) == 18250 and np.min(d["obs"][:, 0]) >= 0, "negative branch exercised")
    entry = phase_long.restore(load(str(YEAR - 1)), 48 * START)
    end = load(str(YEAR))
    phase_long.restore(end, 48 * (START + 365))
    record["archives"][version] = dict(
        station=pin,
        physical=report["physical"][1],
        commit=run["commit"],
        start=plain["files"][str(YEAR - 1)],
        end=plain["files"][str(YEAR)],
        negative_days=int((d["obs"][:, 0] < 0).sum()),
    )
    return entry, end, window(d)


def control_year(actual, expected):
    changes = {k: control.delta(a, b) for k, a, b in zip(("end", "daily"), expected, actual, strict=True)}
    total = control.summary(changes)
    verify(not total["bits_different"], "1974 identity intervention")
    return total


def run(args, record):
    db = source.Snapshot(args.root, record)
    case, start, weather = phase_window.prepare(args.root, SITE, record, last=1975)
    verify(
        SITE in db.train and case.weather["njsc"] == 2 and record["sources"]["phase_scan.py"] == SCANS["signed"],
        "scope",
    )
    root = args.root / source.OUT
    met = compact_run.interval(weather, START * 48, START, 365)
    record.update(
        first_clock=START * 48 + 1,
        last_clock=(START + 365) * 48,
        through=YEAR,
        diagnostic=True,
        usable_for_restart=False,
        archives={},
        builds={},
        matrix={},
        heat={},
        scans=SCANS,
    )
    refs = {k: nominal(case, root, record, k) for k in SCANS}
    complete = case.full().days
    folder = case.paths["native"] / str(YEAR)
    pins = case.ref["years"]
    row, annual, _, full = pairs.native_year(
        folder, YEAR, case.weather, pins[str(YEAR)], pins[str(YEAR - 1)], complete[START - 1, 6]
    )
    np.testing.assert_array_equal(annual, complete[START : START + 365])
    packet = pairs.checkpoint(folder, "final", row["final"], record["last_clock"], 17519, 2)
    hydro = packet.fields_by_component["hydrol_previous_step_state"]
    waters = {"native": (hydro["mc"][0, :, 3], hydro["mcl"][0, :, 3])}
    np.testing.assert_array_equal(waters["native"][0], full[MC])
    targets = {"native": full}
    for tag, (_, end, _) in refs.items():
        waters[tag] = (end[MC], end["liquid"])
        targets[tag] = end
    for water in waters.values():
        np.testing.assert_array_equal(*water)
    record.update(
        native_end=row["final"],
        profiles={k: x.tolist() for k, (x, _) in waters.items()},
        recorded_cap={k: float(v[CAP][0]) for k, v in targets.items()},
    )
    record["start_difference"] = control.delta(*[pkg.flatten(x[0]) for x in refs.values()])
    executables = {}

    def call(name, fn, *values):
        values = jax.device_put(values)
        if name not in executables:
            executables[name], record["builds"][name] = compact_run.compile_checked(physical.bind2(fn), *values)
        result, cost = compact_run.execute(executables[name], *values)
        return jax.device_get(result), cost

    site = start["site"]
    for origin, (entry, end, days) in refs.items():
        args_year = site, entry, start["params"], met
        outputs = {}
        for version in SCANS:
            # The only historical scan change is the carbon call. Restore it at trace time in this isolated process.
            edit = (
                patch.object(phase_scan.negative_gpp, "carbon_step", phase_scan.cp.c.carbon_step)
                if version == "prior"
                else nullcontext()
            )
            with edit:
                (state, (daily, *_)), cost = call(version, partial(phase_scan.integrate, labels=False), *args_year)
            trial, d = pkg.flatten(state), pkg.flatten(daily)
            outputs[version] = (trial, d)
            verify(np.min(d["obs"][:, 0]) >= 0, "nonnegative control required")
            item = record["matrix"][origin + "_" + version] = dict(
                call=cost,
                soilcap=float(trial[CAP][0]),
                delta_native=float(trial[CAP][0] - full[CAP][0]),
                profile=trial[MC].tolist(),
                cap_score=pairs.state_score({CAP: full[CAP]}, {CAP: trial[CAP]}),
            )
            if version == origin:
                item["zero"] = control_year((trial, d), (end, days))
        record["matrix"][origin + "_contrast"] = {
            k: control.delta(a, b) for k, a, b in zip(("end", "daily"), *outputs.values(), strict=True)
        }
        # Reobserve the last heat inlet on each original path, with the unedited day and year as controls.
        edit = (
            patch.object(phase_scan.negative_gpp, "carbon_step", phase_scan.cp.c.carbon_step)
            if origin == "prior"
            else nullcontext()
        )
        with edit, patch.object(phase_scan, "interval", observe(phase_scan.interval)):
            (state, (daily, _, _, detail, _)), cost = call(
                "observe-" + origin, partial(phase_scan.integrate, observe=True), *args_year
            )
        measured = record["heat"][origin] = dict(
            call=cost, zero=control_year((pkg.flatten(state), pkg.flatten(daily)), outputs[origin])
        )
        last = jax.tree.map(lambda x: x[-1, -1], detail)
        verify(
            last["pb"] == met.air.pb[-1, -1] and last["surface"] == state.column.fast.ground_temperature, "heat clock"
        )
        profiles = {**waters, "identity": (state.column.fast.soil.soil.mc, state.liquid)}
        for name, water in profiles.items():
            values, _ = call("heat", local, site, last, water)
            cap = float(values["soilcap"][0])
            target = pkg.flatten(state) if name == "identity" else targets[name]
            result = pairs.state_score(
                {k: target[k] for k in (CAP, CAP + "_pft")},
                {CAP: values["soilcap"], CAP + "_pft": values["soilcap_pft"]},
            )
            measured[name] = dict(soilcap=cap, delta_native=cap - float(full[CAP][0]), score=result)
        print(
            origin,
            record["matrix"][origin + "_contrast"]["daily"]["max_abs"],
            measured["identity"]["score"]["max_scaled"],
            flush=True,
        )
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=[SITE])
