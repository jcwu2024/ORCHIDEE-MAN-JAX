"""Recreate the bounded winter comparison from immutable numeric files only."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import require
from . import clocks, effects, findings, radiation, thermal
from .compare import balance, peak, strict
from .records import WINTER, FileSet, Records, join

KEY_CLOCKS = {
    "warm": [17520, 17521],
    "natural": [17520, 17521, 18482, 18483, 18528, 18534, 18535],
    "neighbor": [18483, 18485, 18534, 18535, 18536],
    "cross": [17516, 17519, 17520, 17521, 17522, 17523, 17525, 17528],
    "repeat": [17516, 17519, 17520, 17521, 17522, 17523, 17525, 17526, 17527, 17528, 17567, 17568, 17574, 17575, 17616],
    "plus": [525600, 525601, 525605, 525606],
    "snow319": [9528, 9529, 9530, 9551, 9552, 9553],
    "snow329": [6072, 6073, 6074, 6090, 6091, 6092],
}


def encode(data):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    return (
        json.dumps(data, allow_nan=False, default=scalar, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode()


def load(archive, meta):
    sims = {}
    checked = set()
    for label, (arm, pin, ok, code) in meta["runs"].items():
        run = FileSet(archive, (label, pin), incomplete=not ok)
        require(run.arm == arm and run.meta["code"] == code and re.fullmatch("[0-9a-f]{40}", code), "unknown execution")
        if code not in checked:
            for path, tree in meta["fixed_trees"].items():
                sha = subprocess.check_output(
                    ["git", "rev-parse", code + ":" + path], cwd=Path(__file__).parent, text=True
                ).strip()
                require(sha == tree, "shared tree changed")
            checked.add(code)
        sims[label] = run
    return sims


def incomplete(archive, metadata):
    """A loader failure has no validated deck, thus cannot be a FileSet."""
    out = {}
    for name, (arm, pin, ok, code) in metadata["pre_input_errors"].items():
        require(re.fullmatch("[a-z][a-z0-9-]+", name) and not ok, "invalid failure")
        folder = WINTER / "results" / name
        m = json.loads(archive.read(folder / "run.json", pin))
        require(
            not m["finished"]
            and not m["release"]
            and not m["files"]
            and not (archive.folder / folder / "receipt").exists()
            and m["arm"] == arm
            and m["code"] == code
            and "failure" in m,
            "not a pre-input failure",
        )
        out[name] = dict(arm=arm, problem=m["failure"], release=False)
    return out


def probe(before, after, native, compact):
    """The free test uses the first 29 days, prior to the displaced cold event."""
    require(before.arm == after.arm == "full-probe" and native.arm == "full-cross", "pilot")
    for other in (after, native, compact):
        before.match(other)
    d, x = before.read("sample"), after.read("sample")
    np.testing.assert_array_equal(x["clock"], np.arange(49, 97))
    old = findings.bits(d, {k: x[k] for k in d})
    ref = x["daily"][:, :10]
    return dict(
        common=old,
        extra=sorted(x.keys() - d.keys()),
        plain_native=peak(ref - native.read("daily")["days"][1:29]),
        plain_compact=peak(ref - compact.read("daily")["days"][1:29]),
        energy=thermal.heat(x),
        carry=clocks.handoff(x),
        water=balance(x, after.grid.dlh * 1000),
    )


def edge(x, name):
    keys = (
        "skin_in",
        "skin_energy",
        "cover",
        "cover_in",
        "vbeta1",
        "melt",
        "potential_sub",
        "vevapsno",
        "subsinksoil",
        "ground",
        "precip_snow",
        "snow_mass",
        "soilflx",
        "soilcap",
        "swnet",
    )
    out = []
    for at in KEY_CLOCKS[name]:
        row = clocks.at(x, at)
        j = np.searchsorted(x["clock"], at)
        if "thermal_ice" in x:
            row.update(
                thermal_ice=float(x["thermal_ice"][j].max()),
                hydro_enter=float(x["entering"][j].max()),
                alt=float(x["active_layer.alt"][j, 0, 1]),
                altmax=float(x["active_layer.altmax"][j, 0, 1]),
            )
        for key in keys:
            if key in x:
                row[key] = float(x[key][j])
        out.append(row)
    return out


def native(run):
    """Verify raw control and budgets before considering differences between engines."""
    result = dict(
        controls=findings.controls(run),
        timings=findings.timings(run.meta),
        budget=findings.budget(run.read("daily")["days"]),
    )
    tag = run.arm.removeprefix("full-")
    if tag in ("cross", "repeat", "neighbor", "warm"):
        w = join([run.read("steps-1961"), run.read("steps-1962")])
    else:
        w = run.read("window")
        result["thermal"] = thermal.heat(w)
        result["disappearance"] = thermal.disappearance(w)
    return dict(
        **result,
        clocks=edge(w, tag),
        events=clocks.events(w),
        carry=clocks.handoff(w),
        ice=effects.ice(w, run.grid),
        water_access=effects.water_access(w, run.grid, run.meta["input"]["njsc"]),
    )


def diagnose(run, prior, full):
    tag = run.meta["input"]["name"]
    reference = strict(run, full)
    x = run.read("window")
    analysis = findings.describe(run)
    analysis["retained_liquid"] = effects.retained_liquid(x, run.meta["input"]["njsc"])
    analysis["water_access"] = effects.water_access(x, run.grid, run.meta["input"]["njsc"])
    checks = {
        "daily_and_steps": reference["paired_values_ok"],
        "water": reference["water_ok"],
        "liquid": analysis["retained_liquid"]["ok"],
        "root_access": analysis["water_access"]["ok"],
        "active_depth": analysis["activity"]["all_ok"],
        "carbon": analysis["budget"]["all_ok"],
        "carry": analysis["carry"]["all_ok"],
        "ledger": all(abs(v) < (1e-7 if name == "energy" else 1e-8) for name, v in reference["closure"].items()),
    }
    analysis.update(
        pair=reference,
        milestones=edge(x, tag),
        ice=effects.ice(x, run.grid),
        original_forcing=run.meta.get("original_forcing"),
        original_soil_intervals=run.meta.get("original_soil_intervals"),
        in_block_other_snow=run.meta.get("other_snow_steps_in_block", []),
        baseline=run.meta.get("old_vs_new"),
        earlier={old.label: findings.previous(old, run) for old in prior},
    )
    if "snow_mass" in x:
        analysis["thermal"] = t = thermal.heat(x)
        analysis["maxima"] = m = run.meta["snow_maxima_after_first_day"]
        checks.update(
            energy_stages=t["energy_checks"],
            snow_mass=t["snow_mass_residual"] < 1e-8,
            snow_water=m["snow_balance"] < 1e-8,
            combined=m["total_balance"] < 1e-8,
        )
        if tag.startswith("snow"):
            analysis["disappearance"] = thermal.disappearance(x)
            checks["removal"] = analysis["disappearance"]["ok"]
            analysis["transfer"] = thermal.transfer(x)
            checks["snow_exchange"] = analysis["transfer"]["ok"]
    if full:
        analysis["reference"] = b = native(full)
        checks.update(
            reference_carbon=b["budget"]["all_ok"],
            reference_carry=b["carry"]["all_ok"],
            reference_access=b["water_access"]["ok"],
            event_times=all(analysis["events"].get(name) == spans for name, spans in b["events"].items()),
            all_native_fields=not reference["steps"]["unpaired"],
        )
        if tag in ("cross", "repeat"):
            # Do not accept two unfrozen trajectories as a successful carry test.
            checks["actual_ice"] = all(
                any(
                    z["source_step"] == 17520 and z["joint"] and z["carried_mm"] > 0 and z["following_exit_mm"] > 0
                    for z in track["ice"]["boundaries"]
                )
                for track in (analysis, b)
            )
        if "thermal" in b:
            checks.update(
                reference_energy=b["thermal"]["energy_checks"],
                reference_removal=b["disappearance"]["ok"],
                snow_clock=b["thermal"]["spans"] == analysis["thermal"]["spans"],
            )
            analysis["windows_snow_diagnostic"] = strict(run)
            analysis["surface_storage"] = thermal.storage_comparison(x, full.read("window"))
        if tag == "neighbor":
            analysis["windows_to_first_crossing"] = strict(run)
    if run.arm == "natural":
        analysis["root_trial"] = findings.isolated(run)
    if "old_vs_new" in run.meta:
        checks.update(unchanged=not run.meta["old_vs_new"]["bits_different"])
    return dict(**analysis, checks=checks, observed_checks=all(checks.values()), release=False)


def cost(archive, metadata):
    """One allocation record per job. Store exit state even on a partial failure."""
    out = {}
    for job, pin in metadata["jobs"].items():
        raw = archive.read(WINTER / "site" / f"account-{job}.log", pin)
        (line,) = [s for s in raw.decode().splitlines() if s.startswith(job + "|")]
        _, group, state, wall, rc, cpus, _, cpu, start, end = line.split("|")
        hours = int(wall) * int(cpus) / 3600.0
        out[job] = dict(
            name=group,
            state=state,
            wall=int(wall),
            cpus=int(cpus),
            cpu=cpu,
            exit=rc,
            start=start,
            end=end,
            hours=hours,
            estimated_CNY=hours * 0.05,
        )
    total = sum(v["hours"] for v in out.values())
    return dict(jobs=out, hours=total, estimated_CNY=total * 0.05)


def row(tag, record):
    d = record["pair"]["days"]
    h = record["pair"]["steps"]
    worst = h["largest"]
    water = record["pair"]["water"]
    return dict(
        site=record["pair"]["site"],
        arm=tag,
        compact_days=record["pair"]["window_scope"]["compact_days"],
        first_day=d["first"],
        last_day=d["last"],
        daily_peak=max(d["max_abs"]),
        zero_differences=d["zero_gpp_errors"],
        agb_peak=d["max_abs"][2],
        bgb_peak=d["max_abs"][3],
        start=h["first"],
        end=h["last"],
        steps=h["n"],
        count=h["values"],
        over=h["over"],
        worst=worst,
        scaled=h["fields"][worst]["scaled"],
        max_uptake_gap=water["uptake"],
        max_soil=water["soil"],
        max_energy=record["pair"]["closure"]["energy"],
        controls=len(record["controls"]["blocks"]),
        snow_cuts=len(record["controls"]["cuts"]),
        overlap_only=record["pair"]["overlap_only"],
        legacy_forcing=",".join(t["reason"] + "@" + str(t["clock"]) for t in record["original_forcing"]),
        legacy_cold_days=len(record["original_soil_intervals"]),
        legacy_year_rejections=len(record["pair"]["original_rejections"]),
        platform=record["pair"]["platform"],
        independent_values=record["pair"]["paired_values_ok"],
        carbon_check=record["checks"]["carbon"],
        water_check=record["checks"]["water"],
        liquid_check=record["checks"]["liquid"],
        carry_check=record["checks"]["carry"],
        local_heat_stages=record["checks"]["energy_stages"],
        snow_events=record["checks"].get("snow_clock", ""),
        old_column_bitwise=record["checks"].get("unchanged", ""),
        observed_checks=record["observed_checks"],
        release=False,
    )


def additional(sims, metadata):
    """No failed or missing run contributes a successful result."""
    result = {}

    def get(tag, key="case"):
        return sims[metadata["arms"][tag][key]]

    if "matched" in metadata:
        result["warm"] = effects.fixed(get("warm"), sims[metadata["matched"]])
    result["radiation"] = {
        arm: radiation.check(get(arm), sims.get(metadata.get("tails", {}).get(arm)))
        for arm in ("warm", "natural", "plus")
        if arm in metadata["arms"]
    }
    if "grain" in metadata:
        result["grain"] = effects.grain(get("snow319"), sims[metadata["grain"]], get("snow319", "full"))
    if "repeat" in metadata["arms"]:
        result["january"] = effects.continuity(get("cross"), get("repeat"), get("cross", "full"), get("repeat", "full"))
    if "tails" in metadata:
        from . import contrast, longterm

        data, report = {}, {}
        rows = []
        for name, label in metadata["tails"].items():
            run = sims[label]
            parent = get(run.meta["input"]["name"])
            data[name], report[name] = longterm.evaluate(parent, run)
            if name != "resume":
                rows.extend(longterm.yearly(name, data[name]))
        result.update(long=report, yearly=rows)
        if "natural" in data:
            for alt in ("cross", "repeat", "plus"):
                if alt in data:
                    result["response_" + alt] = longterm.effect(data["natural"], data[alt], reference=alt == "plus")
        if "sun" in metadata:
            sun = result["sun"] = {}
            for label in metadata["sun"]:
                run = sims[label]
                arm = run.arm
                base = run.meta["input"]["name"]
                original = get("warm") if base == "warm" else sims[metadata["tails"][base]]
                comparison = sun[arm] = dict(inputs=contrast.sunlight(run, original))
                if arm == "sun-cross":
                    require(metadata["tails"][arm] == label, "cross reference")
                    comparison["within_column"] = longterm.effect(data["cross"], data[arm])
                    comparison["before_radiation_change"] = findings.bits(
                        *[{k: a[:730] for k, a in data[t]["daily"].items()} for t in ("cross", arm)]
                    )
                    require(not comparison["before_radiation_change"]["differences"], "prefix changed")
                    continue
                comparison["window"] = diagnose(run, [], None)
                if arm == "sun-warm":
                    comparison["within_column"] = findings.bits(original.read("daily"), run.read("daily"))
                    continue
                data[arm], report[arm] = contrast.aligned(run)
                comparison["within_column"] = contrast.control(data[arm], data[base])
                if arm != "sun-check":
                    rows.extend(longterm.yearly(arm, data[arm]))
        family = {sims[label].arm.removeprefix("tail-"): sims[label] for label in metadata["tails"].values()}
        for label in metadata.get("sun", []):
            family[sims[label].arm] = sims[label]
        result["matched_design"] = contrast.verify_history(family)
        experiments = (
            ("natural", "cross", 365),
            ("natural", "repeat", 365 + 4),
            ("cross", "repeat", 365 + 4),
            ("cross", "sun-cross", 730),
            ("sun-natural", "sun-plus", 0),
        )
        result["feedback"] = {
            left + "__" + right: contrast.feedback(data[left], data[right], begin=d, reference=right == "sun-plus")
            for left, right, d in experiments
            if left in data and right in data
        }
        if "sun-check" in data and "sun-natural" in data:
            result["radiation_pilot_overlap"] = contrast.compare_prefix(data["sun-check"], data["sun-natural"])
        if "resume" in data:
            base = data[metadata["resume_parent"]]
            n = len(data["resume"]["table"])
            result["pilot_overlap"] = findings.bits(
                {k: v[:n] for k, v in base["daily"].items()}, data["resume"]["daily"]
            )
    return result


def summarize(archive, metadata, *, sims=None):
    if sims is None:
        sims = load(archive, metadata)
    reports = {}
    for tag, entry in metadata["arms"].items():
        run = sims[entry["case"]]
        require(run.arm == tag, "mislabeled case")
        reports[tag] = diagnose(run, [sims[k] for k in entry["prior"]], sims.get(entry.get("full")))
    effects = findings.climate(sims[metadata["arms"]["natural"]["case"]], sims[metadata["arms"]["cross"]["case"]])
    partial = {
        k: dict(
            arm=s.arm, problem=s.meta["failure"].strip().splitlines()[-1], midday=s.meta.get("in_snow"), release=False
        )
        for k, s in sims.items()
        if not s.meta["finished"]
    }
    partial.update(incomplete(archive, metadata))
    return dict(
        runs=reports,
        failures=partial,
        pilot=probe(*(sims[k] for k in metadata["pilot"])),
        timings={label: findings.timings(run.meta) for label, run in sims.items()},
        weather_effect=effects,
        contrasts=additional(sims, metadata),
        cost=cost(archive, metadata),
        pins=archive.pins,
        release=False,
        training=False,
        assimilation=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write", help="New review-NN folder under the winter campaign")
    args = parser.parse_args()
    record = Path(__file__).with_name("RECORDS.json").read_bytes()
    metadata = json.loads(record)
    archive = Records(args.compact_outputs.resolve(strict=True))
    sims = load(archive, metadata)
    evidence = summarize(archive, metadata, sims=sims)
    evidence["index_sha256"] = hashlib.sha256(record).hexdigest()
    data = encode(evidence)
    rows = [row(tag, report) for tag, report in evidence["runs"].items()]
    rows.extend(
        row(tag, report["window"]) for tag, report in evidence["contrasts"].get("sun", {}).items() if "window" in report
    )
    if args.write:
        from . import viewer

        require(re.fullmatch(r"review-[0-9]{2}", args.write), "output name")
        page = viewer.build(sims, metadata, evidence, encode)
        folder = archive.folder / WINTER / args.write
        require(folder.resolve() == folder and folder.parent.is_dir(), "invalid destination")
        folder.mkdir()
        with (folder / "report.json").open("xb") as f:
            f.write(data)
        with (folder / "events.html").open("xb") as f:
            f.write(page)
        with (folder / "cases.tsv").open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        if annual := evidence["contrasts"].get("yearly"):
            with (folder / "yearly.tsv").open("x", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(annual[0]), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(annual)
    print("SHA256", hashlib.sha256(data).hexdigest())
    print("research only", len(rows), "cases", evidence["cost"])
    for tag, report in evidence["runs"].items():
        print(tag, [k for k, v in report["checks"].items() if not v], "release=False")


if __name__ == "__main__":
    main()
