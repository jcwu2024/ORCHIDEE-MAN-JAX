"""Recheck the five bounded research readouts against authenticated, independent native windows.

No simulator, registration or network training. The available label extent and
the numerical result on that extent are separate. Unobserved fields stay absent.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import native_cycle, native_targets
from ..supply import observe, portable
from ..winter import compare, paired, review
from ..winter import records as winter
from . import alignment, cohort, evidence, judge, records

SNOW = {"319.0-057.0": "column-full-snow319", "329.0-053.0": "column-full-snow329"}
BASE = {cohort.WARM: "column-warm", cohort.NATURAL: "column-natural", **SNOW}
LIMITS = {cohort.WARM: (1, 35040), cohort.NATURAL: (1, 35040), "319.0-057.0": (9457, 9600), "329.0-053.0": (6001, 6144)}
LEAF = "221.0-107.0"


def sources(archive):
    manifest = Path(paired.__file__).with_name("RECORDS.json").read_bytes()
    verify(sha(manifest) == paired.OLD, "prior campaign index")
    index = json.loads(manifest)
    return review.load(archive, dict(index, runs={k: index["runs"][k] for k in BASE.values()}))


def paired_source(site, prior):
    """Use frozen daily records as identity evidence; never append to a shorter native trace."""
    f = prior[BASE[site]]
    verify(f.site == site and not f.meta["input"]["intervention"] and f.meta["ctrl_exact"], "physical input")
    if site in winter.CYCLE:
        home = winter.U / f"cycle-{site}-01"
        archive = f.archive
        meta = archive.run(home, winter.CYCLE[site])
        z, _, ref = alignment.independent(site)
        verify(
            meta["reference"] == z["pin"]
            and meta["deck"]["original"] == z["deck"]
            and meta["flags"] == f.meta["input"]["flags"]
            and meta["arm"] == "base",
            "cycle source",
        )
        verify(
            native_cycle.controls(archive.folder / home, meta) == meta["checks"]
            and all(v["passed"] for v in meta["checks"].values()),
            "observer controls",
        )
        daily, trace, k = f.windows()
        np.testing.assert_array_equal(daily, ref[:730])
        verify(k == 1 and trace["clock"][0] == 1, "cycle origin")
        source = dict(pin=winter.CYCLE[site], code=meta["commit"], platform=z["platform"], restarted=True)
    else:
        daily = f.read("daily")["days"]
        trace = f.read("window")
        source = dict(
            pin=f.archive.pins[(f.home / "run.json").as_posix()], code=f.meta["code"], platform="Linux", restarted=None
        )
    lo, hi = LIMITS[site]
    np.testing.assert_array_equal(trace["clock"], np.arange(lo, hi + 1))
    verify((lo - 1) % 48 == hi % 48 == 0 and len(daily) * 48 >= hi, "whole days")
    return daily, trace, f.meta["input"], source


def select_targets(trace, days, *, start_day=0):
    """Source-phase projection of observed channels only, with no filling of a missing canopy."""
    idx = trace["clock"]
    first, stop = int(idx[0] - 1), int(idx[-1])
    np.testing.assert_array_equal(idx, np.arange(first + 1, stop + 1))
    verify(
        first % 48 == stop % 48 == 0 and 0 <= start_day * 48 <= first < stop <= (start_day + len(days)) * 48,
        "unaligned clock",
    )
    n = (stop - first) // 48
    select = slice(first // 48 - start_day, stop // 48 - start_day)

    def shaped(k):
        v = trace[k]
        verify(len(v) == n * 48, "trace length")
        return v.reshape(n, 48, *v.shape[1:])

    out = dict(obs=days[select, :6])
    for k in native_targets.INLET:
        before, after = trace[k], trace["exit_" + k]
        np.testing.assert_array_equal(before[1:], after[:-1])
        out[k] = shaped(k)
        out["next_" + k] = after[47::48]
    for k in native_targets.DAWN:
        if k in trace:
            v = shaped(k)
            np.testing.assert_array_equal(v, np.broadcast_to(v[:, :1], v.shape))
            out[k] = v[:, 0]
    for k in ("growth", *native_targets.PROFILE):
        out[k] = shaped(k)
    for k in ("moisture", "roots"):
        out[k] = trace[k][47::48]
    verify(
        set(out) <= set(cache.TARGETS)
        and all(
            v.dtype == np.float64 and v.shape == native_targets.shape(k, n) and np.isfinite(v).all()
            for k, v in out.items()
        ),
        "source projection",
    )
    np.testing.assert_allclose(shaped("gpp").sum(1), out["obs"][:, 0], atol=1e-13, rtol=1e-13)
    return out, select


def identity(left, right):
    for k in (
        "site",
        "initial",
        "njsc",
        "date0",
        "seed_gC",
        "plan",
        "columns",
        "effective",
        "executed",
        "parameters",
        "arjv",
        "flags",
        "deck",
        "controls",
        "materials",
        "salinity",
        "tide",
        "optics",
        "dz_mm",
        "znh_m",
    ):
        verify(left[k] == right[k], "changed input " + k)
    for i, row in enumerate(right["weather"]):
        verify(all(v == left["weather"][i][k] for k, v in row.items()), "changed weather")


def half(z, x):
    a = {k: observe.flat(v) for k, v in x.items() if k != "precip_rain"}
    a.update(
        {
            k: observe.flat(z[k])
            for k in ("humrel", "qsurf", "growth", "stempdiag", "shumdiag", "gpp", "transpir", "wet", "bare")
        }
    )
    a.update(
        clock=np.arange(1, len(z["clock"]) * 48 + 1),
        surface=observe.flat(z["temp_sol"]),
        rain=observe.flat(x["precip_rain"]),
    )
    for k in native_targets.DAWN:
        a["vegetation" if k == "veget" else k] = np.repeat(z[k], 48)
    return a


def heat_detail(native, actual):
    k = native["clock"]
    a = native["soilflx"]
    b = actual["soilflx"][k - 1]
    diff = b - a
    tol = 1e-8 + 1e-10 * abs(a)
    exceeded = abs(diff) > tol
    return dict(
        over=int(exceeded.sum()),
        clocks=k[exceeded].tolist(),
        after_establishment=int(exceeded[k > 48].sum()),
        original_pair=[
            dict(k=i, delta=float(diff[i - 1]), tol=float(tol[i - 1]), over=bool(exceeded[i - 1]))
            for i in (18791, 18792)
            if k[0] == 1 and i <= len(k)
        ],
    )


def reference_window(site, entry, mother, side, prior):
    daily, trace, source, pin = paired_source(site, prior)
    identity(entry["input"], source)
    targets, choose = select_targets(trace, daily)
    count = 10 if site in SNOW else 15
    verify(len(targets) == count, "observed coverage")
    supervision = audit.fields_match(targets, {k: mother[k][choose] for k in targets})
    actual = half(mother, side)
    step = compare.half_hours(trace, actual)
    fields = step["fields"]
    verify(step["n"] == len(trace["clock"]) and "soilflx" in fields, "time or heat")
    if site in SNOW:
        verify(
            set(("transpir", "rootsink", "snowliq", "snowgrain", "refreeze_by_layer", "surfheat_incr"))
            <= fields.keys(),
            "missing snow diagnostics",
        )
    flux = heat_detail(trace, actual)
    verify(flux["over"] == fields["soilflx"]["over"], "heat threshold")
    return dict(
        reference=pin,
        span=list(LIMITS[site]),
        missing=sorted(set(cache.TARGETS) - targets.keys()),
        supervision=supervision,
        process=step,
        soilflx=flux,
    ), daily


def water_input(met, weather, side):
    """Check the recovered conditional view. Raw Days used by joint still has Snowf."""
    rain, snow = (side["precip_" + k] for k in ("rain", "snow"))
    np.testing.assert_array_equal(met[..., 7], rain / 1800.0)
    np.testing.assert_array_equal(met[..., 8], snow / 1800.0)
    # daily_boundary.atmosphere maps Rainf alone through log1p. Measure the
    # inverse transform independently, including mixed and solid-only steps.
    implied = np.expm1(weather[..., 7])
    np.testing.assert_array_equal(implied == 0, rain == 0)
    np.testing.assert_allclose(implied, rain, rtol=1e-13, atol=1e-13)
    only = (snow > 0) & (rain == 0)
    return dict(
        raw_snow_steps=int((snow > 0).sum()),
        snow_only_steps=int(only.sum()),
        rain_mm=float(rain.sum()),
        snow_mm=float(snow.sum()),
        snow_only_mm=float(snow[only].sum()),
        rain_decode_peak_mm=float(np.max(abs(implied - rain))),
        network_snow_channel=False,
    )


def exchanged(ex, z, side):
    """Audit the actual D10 arrays without invoking a network or loading any teacher."""
    d = ex.case.days
    sample = ex.sample
    np.testing.assert_array_equal(d.end_clock, z["clock"])
    np.testing.assert_array_equal(ex.obs, z["obs"])
    for name in ("humrel", "qsurf"):
        v = getattr(sample.target, name)
        np.testing.assert_array_equal(v[:, :-1], z[name][:, 1:])
        np.testing.assert_array_equal(v[:, -1], z["next_" + name])
        np.testing.assert_array_equal(v[:-1, -1], z[name][1:, 0])
    for name in ("growth", "shumdiag", "stempdiag"):
        np.testing.assert_array_equal(getattr(sample.target, name), z[name])
    for name in ("moisture", "roots"):
        np.testing.assert_array_equal(getattr(sample, name), z[name])
    np.testing.assert_array_equal(sample.plant[:, 0], z["lai"] / 4.0)
    np.testing.assert_array_equal(sample.plant[:, 1], z["veget"])
    np.testing.assert_array_equal(sample.plant[:, 2], z["vcmax"] / 60.0)
    np.testing.assert_array_equal(sample.plant[:, 3], (z["temp_growth"] - 25.0) / 10.0)
    np.testing.assert_array_equal(sample.plant[:, 6], z["inundation"])
    np.testing.assert_array_equal(sample.plant[:, 7], d.new_year)
    # The archive has original precipitation. daily_boundary.atmosphere
    # drops met[..., 8] and appends canopy CO2, keeping the same shape.
    np.testing.assert_array_equal(sample.weather[..., :7], d.met[..., :7])
    np.testing.assert_array_equal(sample.weather[..., 8:-1], d.met[..., 9:])
    np.testing.assert_array_equal(sample.weather[..., -1], d.air.ccanopy)
    return dict(
        days=len(ex.obs),
        fields=len(cache.TARGETS),
        samples=sum(z[k].size for k in cache.TARGETS),
        **water_input(d.met, sample.weather, side),
        first_clock=int(d.end_clock[0]) - 47,
        last_clock=int(d.end_clock[-1]),
    )


def transported(home, prefix, z, side):
    """Read the *returned* cold cache with the same three pinned D10 sources."""
    code = portable.codec(judge.ROOT.parent / "20261228-compact-grace/rebind-01/payload/data")
    ex = code["unpack"](home / "prefix.npz", prefix["pin"])
    modes = ("conditional", "joint")
    checks = {k: code["fingerprint"](net.item(ex, k)) for k in modes}
    verify(checks == prefix["fingerprints"], "changed training views after transfer")
    return dict(**exchanged(ex, z, side), fingerprints=checks, source={k: v[0] for k, v in portable.BLOBS.items()})


def readout(site, data, prior):
    home, m, receipt, received = data
    verify(
        site in cohort.WITNESSES
        and m["input"]["role"] == "train"
        and not m["release"]
        and m["key"] == site
        and m["scope"] == "probes",
        "readout boundary",
    )
    q = m.get("witness", {})
    ret = dict(
        receipt=receipt,
        rank_check=received,
        complete=m["status"] == "complete",
        read=bool(q.get("read_ok")),
        switch_exact=bool(q.get("unchanged")),
        prefix_exact=q.get("vs_panel", {}).get("bits_different") == 0,
        observation_error=m.get("observation_failure"),
        teacher=False,
    )
    if "mother" not in m["files"] or "side" not in m["files"]:
        return ret
    z, x, h = [records.load(home, m, k) for k in ("mother", "side", "history")]
    for i, entry in enumerate(m["input"]["weather"][:2]):
        for name in ("rain", "snow"):
            verify(entry[name] == x["precip_" + name][365 * i : 365 * (i + 1)].sum(), "unaligned annual forcing")
    verify(
        len(z) == 54 and z["clock"].shape == (730,) and all(v.shape[:2] == (730, 48) for v in x.values()),
        "witness schema",
    )
    np.testing.assert_array_equal(z["clock"], np.arange(1, 731) * 48)
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(z[k][1:, 0], z["next_" + k][:-1])
    ret.update(
        days=730,
        melt_mm=float(x["melt"].sum()),
        sublimation_mm=float(x["vevapsno"].sum()),
        max_swe_mm=float(x["snow_mass"].max()),
        end_swe_mm=float(x["snow_mass"][-1, -1]),
        values=sum(z[k].size for k in cache.TARGETS),
        measurement=judge.label_status(home, m),
        returned_cache=transported(home, q["prefix"], z, x) if q.get("read_ok") else None,
        snow_input=int((x["precip_snow"] > 0).sum()),
        snow_layer=int((x["snowdz"] > 0).any(-1).sum()),
        ice=evidence.phase_check(x["mc"], x["liquid"], x["frozen"], m["input"]["materials"]["mcr"]),
        min_leaf=float(z["carbon"][:, 0].min()),
    )
    if site in BASE:
        ret["independent"], daily = reference_window(site, m, z, x, prior)
        ret["days_vs_native"] = audit.ten(daily, h["days"][: len(daily)])
    elif site == LEAF:
        ref = alignment.independent(site)[-1]
        ret.update(days_vs_native=audit.ten(ref[:730], h["days"][:730]), late={})
        for label, checks in m.get("late", {}).items():
            y = int(label)
            a = (y - 1961) * 365
            data = records.load(home, m, "late-" + label)
            np.testing.assert_array_equal(data["clock"], 48 * np.arange(a + 1, a + 366))
            verify(
                len(data) == 54 and checks["year"] == y and checks["schema"] and not checks["registered"], "late block"
            )
            source = h["days"][a : a + 365, 7]
            np.testing.assert_array_equal(source, 0)
            values = np.column_stack(
                (data["obs"], data["carbon.live_carbon"], source, data["carbon.death"], data["carbon.turnover"])
            )
            ret["late"][label] = dict(checks, daily=audit.ten(ref[a : a + 365], values))
    return ret


def main(args):
    label, token = args.batch.split(":")
    verify(label.startswith("probes-") and re.fullmatch("[a-f0-9]{64}", token), "research probes")
    cases = dict(judge.receipts(label, token))
    archive = winter.Records(paired.ROOT)
    prior = sources(archive)
    output = {}
    lines = []
    for site in cohort.WITNESSES:
        if site not in cases:
            continue
        z = output[site] = readout(site, cases[site], prior)
        comp = z.get("independent", {})
        vals = comp.get("supervision", {})
        proc = comp.get("process", {})
        row = dict(
            site=site,
            forward=z["complete"],
            read=z["read"],
            exact=z["switch_exact"] and z["prefix_exact"],
            returned_cache=bool(z.get("returned_cache")),
            days=z.get("days"),
            snow_input=z.get("snow_input"),
            snow_layer=z.get("snow_layer"),
            gap_steps=z.get("ice", {}).get("raw"),
            joint_steps=z.get("ice", {}).get("same_layer"),
            corroborated=z.get("ice", {}).get("corroborated"),
            ref_start=proc.get("first"),
            ref_end=proc.get("last"),
            fields=vals.get("fields"),
            samples=vals.get("samples"),
            over=vals.get("beyond"),
            diagnostic_over=proc.get("over"),
            teacher=False,
        )
        print(row)
        lines.append(row)
    if args.write:
        verify(re.fullmatch("labels-[0-9]{2}", args.write), "folder")
        folder = judge.ROOT / args.write
        verify(folder.resolve() == folder, "output")
        folder.mkdir()
        judge.table(folder / "evidence.tsv", lines)
        info = dict(trial=token, checks=output, sources=archive.pins, release=False, training=False)
        print("labels", records.write(folder / "report.json", records.encode(info)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch")
    cli.add_argument("--write")
    main(cli.parse_args())
