"""Bounded snowwater, heat and restart diagnostics on two independent columns and an actual snow tap."""

import argparse
import re

import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import verify

from ..winter import compare, paired, snow_check
from ..winter import records as winter
from . import judge, qualification, records

TRACE = "1bff61bd02d5773afc2d6fe8c7ff05ad5de894e4e8460819cb9ea94ec89dd534"


def event(x, weights):
    k = x["clock"]
    # A restart can reinitialize the THERMOSOIL temperature reference.
    chunks = [np.flatnonzero((k - 1) // 17520 == y) for y in np.unique((k - 1) // 17520)]
    thermal = {}
    for select in chunks:
        part = {key: v[select] for key, v in x.items() if len(v) == len(k)}
        _, energy = snow_check.references(part)
        thermal[str(k[select[0]])] = energy
    swe = x["snow_mass"]
    n = x["snowdz"]
    snow = n.max(1) > 0
    water = compare.balance(x, weights)
    # Distinguish phase change inside snow from water entering HYDROL.
    measured = {
        name: float(x[name].sum())
        for name in (
            "precip_snow",
            "rain",
            "melt",
            "melt_by_layer",
            "refreeze_by_layer",
            "vevapsno",
            "subsinksoil",
            "transpir",
        )
    }
    transfers = {}
    for entry, exit_key in (
        ("previous_snow", "snow_mass"),
        ("previous_snowdz", "snowdz"),
        ("previous_mc", "mc" if "mc" in x else "moisture"),
        ("previous_liquid", "liquid"),
        ("skin_in", "surface"),
        ("us_in", "us"),
        ("humrel", "exit_humrel"),
        ("cover_in", "cover"),
        ("albedo_in", "albedo"),
        ("gtemp_in", "gtemp"),
    ):
        d = x[entry][1:] - x[exit_key][:-1]
        jumps = np.any(d.reshape(len(k) - 1, -1) != 0, axis=1)
        transfers[entry] = dict(
            peak=compare.peak(d), jumps=int(jumps.sum()), first=int(k[1:][jumps][0]) if jumps.any() else None
        )
    delta = swe[-1] - x["previous_snow"][0]
    result = dict(
        water=water,
        energy=thermal,
        transfers=transfers,
        total=measured,
        first_layer=int(k[snow][0]) if snow.any() else None,
        steps=int(snow.sum()),
        snow_input=int((x["precip_snow"] > 0).sum()),
        water_peak=float(swe.max()),
        last_swe=float(swe[-1]),
        mass_delta_mm=float(delta),
        actual_gap_steps=int(((x["mc"] if "mc" in x else x["moisture"]) > x["liquid"]).any(1).sum()),
        refreeze_steps=int((x["refreeze_by_layer"] > 0).any(1).sum()),
        max_clamp_K=compare.peak(x["skin_energy"] - x["surface"]),
    )
    if 17520 in k and 17521 in k:
        i = int(np.flatnonzero(k == 17520)[0])
        result["boundary"] = dict(
            inbound=float(swe[i]),
            entering=float(x["previous_snow"][i + 1]),
            after=float(swe[i + 1]),
            depth_m=n[i].tolist(),
            next_in=x["previous_snowdz"][i + 1].tolist(),
            layer_in_both=bool(snow[i] and x["previous_snowdz"][i + 1].max() > 0),
            supply_in=float(x["humrel"][i + 1]),
            first_supply=float(x["exit_humrel"][i + 1]),
            liquid_m=x["snowliq"][i].tolist(),
            temp_K=x["snowtemp"][i].tolist(),
        )
    return result


def checked(folder, key, code, job):
    arm = folder / key
    m = records.data(arm / "run.json", (arm / "receipt").read_text().strip())
    verify(m["code"] == code and m["arm"] == key and m["finished"] and not m["release"], "identity")
    for stem, pin in m["files"].items():
        verify(re.fullmatch("[a-z0-9-]+", stem), "unsafe name")
        values = pkg.read_npz(arm / (stem + ".npz"), pin)
        verify(all(x.dtype.kind in "biuf" and np.isfinite(x).all() for x in values.values()), "archive")
    if "restart" in m:
        pkg.read_npz(arm / "restart.npz", m["restart"]["file"])
    verify(m["job"] == job and m["ctrl_exact"] and m["folder"].endswith("/" + folder.name + "/" + key), "trial")
    return m, lambda name: pkg.read_npz(arm / (name + ".npz"), m["files"][name])


def december(folder, code, job, archive, *, compact_sample=None):
    if compact_sample is None:
        cm, c = checked(folder, "shift089", code, job)
    else:
        cm, c = checked(compact_sample, "shift089", code, None)
        verify(cm["input"]["repeat_d11"] and cm["ctrl_exact"], "real sample binding")
    fm, f = checked(folder, "full-shift089", code, job)
    verify(
        cm["input"] == fm["input"]
        and cm["input"]["intervention"]
        and cm["input"]["site"] == "089.0-119.0"
        and cm["storm_input"] == fm["storm_input"]
        and cm["january"] == fm["january"],
        "different forcing",
    )
    _, grid = winter.checked_deck(archive, cm)
    end = c("before-365")
    check = control.delta(end, {k.removeprefix("y1961."): v for k, v in c("years").items()})
    verify(
        not check["bits_different"]
        and all(not a[k]["bits_different"] for a in cm["controls"] for k in ("reload", "watch")),
        "restart",
    )
    verify(
        fm["restart"]["clock"] == 17520 and fm["1962"]["annual"]["identical"] and fm["1962"]["first_weather_exact"],
        "native restart",
    )
    x = c("window")
    full = winter.join([f("steps-" + str(y)) for y in (1961, 1962)])
    lo, hi = 17233, 19104
    for a in (x, full):
        np.testing.assert_array_equal(a["clock"], np.arange(lo, hi + 1))
    for name in ("temp_air", "rain", "precip_snow"):
        np.testing.assert_array_equal(full[name], x[name])
    saved = np.flatnonzero(x["clock"] == 17520)[0]
    for k in ("snowdz", "snowliq", "snowtemp", "snowgrain", "snowheat"):
        np.testing.assert_array_equal(end["pack." + k][0], x[k][saved])
    a, b = c("daily"), f("daily")
    daily = compare.daily(b["days"], a["days"], 1)
    verify(daily["n"] == 421, "scope")
    steps = compare.half_hours(full, x)
    d = x["clock"] % 48 == 0
    k = x["clock"][d]
    alt = compare.compare(b["altmax"][k // 48 - 1], x["active_layer.altmax"][d, 0], k)
    flags = dict(
        restart=check,
        driver=cm["storm_input"],
        daily=daily,
        steps=steps,
        altmax=alt,
        compact=event(x, grid.dlh * 1000.0),
        native=event(full, grid.dlh * 1000.0),
    )
    flags["observed_trigger"] = all(flags[key]["boundary"]["layer_in_both"] for key in ("compact", "native"))
    flags["strict_observed"] = not (
        daily["signs"]
        or daily["over"]
        or daily["zero_gpp_errors"]
        or steps["over"]
        or any(steps["events"].values())
        or alt["over"]
    )
    flags["water_ok"] = all(abs(v) < 1e-8 for key in ("compact", "native") for v in flags[key]["water"].values())
    return flags


def storm_tap(folder, code, job, archive):
    m, read = checked(folder, "full-snow319", code, job)
    s = qualification.sources(archive)["column-full-snow319"]
    verify(m["input"] == s.meta["input"] and not m["input"]["intervention"], "source weather")
    w = read("window")
    orig = s.read("window")
    delta = control.delta(orig, {k: w[k] for k in orig})
    previous = control.delta(s.read("daily"), read("daily"))
    h = judge.ROOT / "results" / "trace-02"
    trace = records.data(h / "trace.json", TRACE)
    verify(
        trace["input"] == m["input"]
        and not any(
            trace[k]["bits_different"] for k in ("observe", "continuous", "zero", "repeat", "separate", "separate_zero")
        ),
        "changed compact observation",
    )
    x = pkg.read_npz(h / "trace.npz", trace["data"])
    idx = np.searchsorted(w["clock"], x["clock"])
    np.testing.assert_array_equal(w["clock"][idx], x["clock"])
    b = {k.removeprefix("tap_"): v[idx] for k, v in w.items() if k.startswith("tap_")}
    for k in ("snowliq", "snowgrain", "snowtemp", "snowheat", "percolation", "vevapsno", "excess", "melt_by_layer"):
        b[k] = w[k][idx]
    a = {k: x[k] for k in b}
    for y in (a, b):
        np.testing.assert_array_equal(y["read_liq"], y["post_liq"])
    steps = []
    for j, k in enumerate(x["clock"]):
        rec = dict(k=int(k))
        for field in (
            "transferred",
            "diagnosed",
            "pre_snowrho",
            "pre_snowdz",
            "pre_snowtemp",
            "pre_snowliq",
            "post_liq",
            "post_q",
            "read_liq",
            "theta",
            "read_grain",
            "snowgrain",
        ):
            rec["compact_" + field] = float(a[field][j, 0])
            rec["full_" + field] = float(b[field][j, 0])
        steps.append(rec)
    diff = {}
    for key in b:
        y = a[key]
        z = b[key]
        masks = (y > 0) != (z > 0)
        hits = np.flatnonzero(masks.reshape(len(steps), -1).any(1))
        diff[key] = dict(
            compare.compare(z, y, x["clock"]),
            mask_count=int(masks.sum()),
            first_positive_mismatch=int(x["clock"][hits[0]]) if len(hits) else None,
        )
    report = dict(
        previous_full_steps=delta,
        previous_full_days=previous,
        identical_controls=m["ctrl_exact"],
        compact_tap=TRACE,
        fields=diff,
        trace_file=trace["data"],
    )
    return report, steps


def main(args):
    folder = judge.ROOT / "results" / args.batch
    verify(
        re.fullmatch("storm-[0-9]{2}", args.batch)
        and re.fullmatch("[0-9a-f]{40}", args.code)
        and args.job.isdigit()
        and folder.resolve() == folder,
        "bound storm",
    )
    arc = winter.Records(paired.ROOT)
    report = dict(code=args.code, job=args.job, release=False)
    rows = []
    if all((folder / k / "receipt").is_file() for k in ("shift089", "full-shift089")):
        report["boundary"] = d = december(folder, args.code, args.job, arc)
        print("089", d["observed_trigger"], d["strict_observed"], d["water_ok"], d["steps"]["over"], d["daily"]["over"])
    if (folder / "full-snow319" / "receipt").is_file():
        report["tap"], rows = storm_tap(folder, args.code, args.job, arc)
        print("319", report["tap"]["fields"]["read_liq"])
    verify(rows or "boundary" in report, "no observation")
    report["prior"] = arc.pins
    report["inputs"] = {
        k.name: (k / "receipt").read_text().strip() for k in folder.iterdir() if (k / "receipt").is_file()
    }
    if args.write:
        verify(re.fullmatch("snow-[0-9]{2}", args.write), "label")
        out = judge.ROOT / args.write
        out.mkdir()
        judge.table(out / "trace.tsv", rows)
        print("snow", records.write(out / "report.json", records.encode(report)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch")
    cli.add_argument("code")
    cli.add_argument("job")
    cli.add_argument("--write")
    main(cli.parse_args())
