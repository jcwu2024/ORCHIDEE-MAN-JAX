"""Audit only: compare D5 native packets and autonomous compact ledgers.

Only this reader and the native worker load pickle, from hash-checked files
in the program's own authorised station tree. Neither simulation reads results
from the other. A prefix report cannot be interpreted as 50-year acceptance.
"""

import io
import json
import pickle

import numpy as np

from . import bridge_cold_audit as check
from . import bridge_cold_run as cold
from . import hybrid_run as ledger
from . import multisoil_common as common
from . import multisoil_control as control
from . import multisoil_labels as labels
from . import multisoil_native as native
from . import multisoil_physical as physical
from . import teacher50_store as store
from .delivery_capture import SLOW, digest_state, sha, verify
from .fit_water import scripts

SOURCES = tuple(dict.fromkeys((*control.SOURCES, *native.SOURCES, "multisoil_pairs")))
AE = "column.fast.soil.ae"


def projection(reference, candidate, frac):
    """The native handoff stores grid AE. The compact water solver carries tile AE."""
    verify(1.0e-8 < frac <= 1.0, "dawn bare area fraction")
    grid, tile = float(reference[AE]), float(candidate[AE])
    area = dict(native_grid=grid, tile=tile, bare_fraction=frac, raw=tile - grid, projected=tile * frac - grid)
    return {**candidate, AE: np.asarray(tile * frac)}, area


def january(packet):
    """All nine hydrology, energy and plant fields also retained in the daily teacher."""
    return {
        "moisture": packet["column.fast.soil.soil.mc"],
        "roots": packet["column.fast.soil.soil.roots"],
        "temperature": packet["column.fast.thermal.ptn"][0, :, 1],
        "store": packet["column.fast.soil.store"],
        "us": packet["column.fast.soil.soil.us"],
        "next_humrel": packet["column.fast.humrel"],
        "next_qsurf": packet["column.fast.qsurf"],
        "carbon": packet["column.plant.carbon"],
        "inundation": packet["column.inundation"],
    }


def state_score(ref, candidate):
    result = check.fields_match(ref, candidate)
    rows = result.pop("metrics")
    result["worst"] = max(rows, key=lambda k: rows[k]["max_scaled"])
    result["failed"] = {k: v for k, v in rows.items() if v["beyond"]}
    result["absolute"] = {k: v["max_abs"] for k, v in rows.items()}
    return result


def checkpoint(folder, name, pin, clock, tstep, cls):
    state = pickle.loads(check.checked(folder / (name + ".pkl"), pin))
    verify(int(state.source_clock_runtime.last_applied_istp) == clock and int(state.tstep) == tstep, "checkpoint clock")
    np.testing.assert_array_equal(np.ravel(state.fields_by_component["hydrol_previous_step_state"]["njsc"]), [cls])
    return state


def origin(folder, row, weather, files, day):
    info = row["cold"]
    verify(
        info["mode"] == "cold_start_no_restart"
        and info["initial_carbon"] == row["initial"] == 0
        and info["pre_main_lai"] == 0
        and info["pre_main_veget"] == 1
        and info["first_istp"] == 1,
        "cold origin",
    )
    packet = checkpoint(folder, "step1", info["first_half_hour_sha"], 1, 0, row["njsc"])
    clock = packet.source_clock_runtime.binding
    verify(clock.dt == 1800 and clock.date0 == weather["date0"] and clock.calendar == "noleap", "paper time")
    np.testing.assert_array_equal(packet.fields_by_component[SLOW]["biomass"], 0)
    return dict(
        step1=state_score(check.packet_fields(packet, step=True), files["step1"]),
        day1=state_score(day, check.carried(files["day1"])),
        source=info,
    )


def native_year(folder, year, weather, expected, previous, previous_stock):
    i = year - 1961
    start = 17520 * i
    link = json.loads((folder / "link.json").read_bytes())
    verify(link["year"] == year and link["previous"] == previous and link["annual"] == expected, "annual hash chain")
    row = json.loads(check.checked(folder / "year.json", expected))
    paper = weather["paper"]
    verify(
        row["year"] == year
        and row["site"] == paper["site"]
        and row["njsc"] == weather["njsc"]
        and row["deck_sha256"] == paper["deck"]
        and row["before"] == row["after"] == weather["effective"]
        and row["parameters"] == paper["parameter_readback"]
        and row["arjv"] == paper["arjv"]
        and row["initial_clock"] == start
        and row["last_clock"] == start + 17520
        and row["fields"] == list(ledger.FIELDS)
        and [r["days"] for r in row["calls"]] == [28] * 13,
        "native configuration",
    )
    check.checked(folder / "used_run.def", paper["deck"])
    verify(
        all(row[k] == weather["years"][i][k] for k in ("year", "forcing_sha256", "co2", "first_forcing")),
        "weather identity",
    )
    daily = np.load(io.BytesIO(check.checked(folder / "days.npy", row["daily"])), allow_pickle=False)
    verify(daily.shape == (365, 10), "native daily schema")
    np.testing.assert_array_equal(daily[0], [row["first"][k] for k in ledger.FIELDS])
    np.testing.assert_allclose(row["initial"], previous_stock, rtol=0, atol=1e-10)
    verify(all(row[k] == v for k, v in ledger.audit(daily, row["initial"]).items()), "native carbon replay")
    first = checkpoint(folder, "day1", row["first_sha"], start + 48, 47, row["njsc"])
    end = checkpoint(folder, "final", row["final"], start + 17520, 17519, row["njsc"])
    verify(digest_state(end) == row["final_state"], "native payload")
    first, end = check.packet_fields(first), check.packet_fields(end)
    for state, index in ((first, 0), (end, -1)):
        np.testing.assert_allclose(check.stocks(state), daily[index, 2:4], rtol=0, atol=1e-10)
    return row, daily, first, end


# Complete sorted manifests of the first Windows pilot (ecd47e8e). The first
# inputs were reused unchanged, including for the corrected USDA 2 regression.
V1 = {
    "input": "af5ee6e64c07d28dfbeda34c5d89fcab8e6bfaf9263710e97231745091aa5a77",
    "physical": "39741ee391fbc645b5b1b030c20c90a174b42cff27fd2fe2d71bf85d826f6d21",
    "labels": "ff471dab4cfdda37734cfb8b26bba8eff306321953330a83f7d7c6d8cd560980",
    "control": "ff03bc9c3fd29cef3e501664201c1d7861b72a8971f2429a35e3636f21d018ac",
}


def check_sources(weather, compact, teacher, ctrl):
    """Accept the complete first or current triplet, never a mixture."""

    def pinned(stage, report):
        return sha(json.dumps(report["source"], sort_keys=True).encode()) == V1[stage]

    verify(pinned("input", weather) or weather["source"] == scripts(control.inputs.SOURCES), "input source")
    stages = (("physical", compact, physical), ("labels", teacher, labels), ("control", ctrl, control))
    if all(pinned(key, r) for key, r, _ in stages):
        return "ecd47e8e"
    verify(all(r["source"] == scripts(mod.SOURCES) for _, r, mod in stages), "compact sources")
    expected = "legacy2" if weather["njsc"] == 2 else "indexed"
    verify(teacher["water_thresholds"] == compact["water_thresholds"] == expected, "physical binding")
    return "host_checked"


def evidence(parent, args, report):
    site = args.site
    path = parent / args.native
    weather, pin = common.verified(parent / args.inputs, site, "input")
    ctrl, rep = common.verified(parent / args.control, site, "control")
    compact, ctl, daily, snapshots = physical.load(parent / args.physical, site, pin, pin=ctrl["physical"])
    teacher, lab = common.verified(parent / args.labels, site, "labels", ctrl["labels"])
    verify(ctrl["inputs"] == teacher["inputs"] == pin and ctrl["trace"]["passed"], "instrumented control")
    report["compact_version"] = check_sources(weather, compact, teacher, ctrl)
    if args.through == 2010:
        full, ref = common.verified(path, site, "native")
        verify(full["last_clock"] == 876000 and len(full["years"]) == 50, "native release")
    else:
        raw = (path / "progress.json").read_bytes()
        full, ref = json.loads(raw), sha(raw)
        verify(full["stage"] == "native" and full["site"] == site and full["plan"] == common.PLAN, "prefix site")
    verify(
        full["paper"] == weather["paper"] == compact["paper"]
        and full["source"] == scripts(native.SOURCES)
        and full["runtime"] == weather["runtime"] == compact["runtime"] == teacher["runtime"]
        and full["physics"] == common.native.PHYSICS
        and full["njsc"] == weather["njsc"],
        "matched source",
    )
    report.update(
        inputs=pin, physical=ctl, labels=lab, control=rep, native=ref, full=args.through == 2010, through=args.through
    )
    return weather, ctrl, compact, daily, snapshots, teacher, full


def first_days(path, info, parameters, through):
    cutoff = next(end for end in store.ENDS if end >= through)
    result = {}
    for end, _, fields, _, _ in labels.read(path, info, parameters, through=cutoff):
        for i, year in enumerate(range(end - 4, end + 1)):
            if year <= through:
                result[year] = {k: v[365 * i].copy() for k, v in fields.items()}
    return result


def run(args, report):
    parent = args.output.parent
    weather, ctrl, compact, daily, snapshots, teacher, full = evidence(parent, args, report)
    verify(compact["audit"]["amount"] == weather["seed_gC"], "single establishment amount")
    first = first_days(parent / args.labels, teacher, weather["paper"]["parameter_readback"], args.through)
    n = (args.through - 1960) * 365
    candidate = cold.ledger(daily, weather["seed_gC"])[:n]
    annual = report["annual"] = {}
    previous, stock, chunks = "-", 0.0, []
    year_end, jan1 = [], []
    for i, year in enumerate(range(1961, args.through + 1)):
        key = str(year)
        folder = parent / args.native / key
        pin = full["years"][key]
        row, days, start, end = native_year(folder, year, weather, pin, previous, stock)
        if i == 0:
            report["origin"] = origin(folder, row, weather, snapshots, start)
        previous, stock = pin, days[-1, 6]
        chunks.append(days)
        part = candidate[i * 365 : (i + 1) * 365]
        cropped = check.carried(snapshots[key])
        projected, area = projection(end, cropped, ctrl["area"][key])
        y = state_score(end, projected)
        dawn = january(start)
        x = state_score(dawn, {k: first[year][k] for k in dawn})
        jan1.append(x)
        year_end.append(y)
        comparison = check.ten(days, part)
        annual[key] = dict(
            pin=pin,
            native=days[-1, 2:4].tolist(),
            compact=part[-1, 2:4].tolist(),
            biomass_delta=(part[-1, 2:4] - days[-1, 2:4]).tolist(),
            gpp_npp_native=days[:, :2].sum(0).tolist(),
            gpp_npp_compact=part[:, :2].sum(0).tolist(),
            state=y,
            january=x,
            ae=area,
            daily=comparison,
            passed=not (y["beyond"] or x["beyond"]) and comparison["passed"],
        )
        if i <= 1 or year % 10 == 0:
            print(args.site, year, comparison["max_abs"], y["max_scaled"], x["max_scaled"], flush=True)
    native_days = np.concatenate(chunks)
    np.testing.assert_array_equal(native_days[1:, 7], 0)
    np.testing.assert_allclose(native_days[0, 7], weather["seed_gC"], rtol=0, atol=1.0e-12)
    end_delta = (candidate - native_days)[364::365, 2:4]
    pairs = check.ten(native_days, candidate)
    report.update(
        native_carbon=ledger.audit(native_days, 0.0),
        compact_carbon=ledger.audit(candidate, 0.0),
        compact_closure={
            k: float(abs(daily["ledger." + k][:n]).max()) for k in ("soil", "canopy", "evaporation", "energy")
        },
        daily=pairs,
        max_abs_year_end=np.abs(end_delta).max(0).tolist(),
        mean_abs_year_end=np.abs(end_delta).mean(0).tolist(),
        end_difference=end_delta[-1].tolist(),
        max_abs_ae_raw=max(abs(v["ae"]["raw"]) for v in annual.values()),
        max_abs_ae_projected=max(abs(v["ae"]["projected"]) for v in annual.values()),
        invalid_years=[int(y) for y, v in annual.items() if not v["passed"]],
    )
    for k, series in (("january", jan1), ("december", year_end)):
        report[k] = dict(
            fields=series[0]["fields"],
            beyond=sum(v["beyond"] for v in series),
            peak_scaled=max(v["max_scaled"] for v in series),
            max_abs={name: max(v["absolute"][name] for v in series) for name in series[0]["absolute"]},
        )
    report["native_match"] = bool(
        pairs["passed"]
        and not report["invalid_years"]
        and not any(report["origin"][k]["beyond"] for k in ("step1", "day1"))
    )
    report["trace_and_regression"] = ctrl["passed"]
    report["passed"] = report["native_match"] and ctrl["passed"]
    print("pair checked", args.site, args.through, report["passed"], pairs["by_field"], flush=True)


if __name__ == "__main__":
    parser = control.options()
    for stage in ("native", "control"):
        parser.add_argument("--" + stage, default=stage + "-01", choices=[stage + f"-{i:02}" for i in range(1, 5)])
    parser.add_argument("--through", type=int, default=2010, choices=range(1962, 2011))
    common.job(parser.parse_args(), "pairs", SOURCES, run)
