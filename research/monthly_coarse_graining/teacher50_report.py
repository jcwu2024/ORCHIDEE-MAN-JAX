"""Verify the D2 release, measure each local job, and project production cost.

Read-only by default. This module does not run a trajectory, train a network,
submit a job or deserialize the native driver's first-step pickle.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from . import teacher50_accept as accept
from . import teacher50_data as data
from . import teacher50_inventory as inventory
from . import teacher50_reference as reference
from . import teacher50_replay as replay
from . import teacher50_run as production
from . import teacher50_smoke as smoke
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import verify

HERE = Path(__file__).parent
STAGES = dict(
    files=store,
    input=source,
    generate=production,
    replay=replay,
    native=reference,
    physical=reference,
    accept=accept,
    reader=smoke,
)
SITE_A, SITE_B = store.SITES
ATTEMPTS = {
    SITE_A: ("input01", "generate01", "generate02", "replay01", "accept01", "reader01"),
    SITE_B: ("input01", "generate01", "native01", "physical01", "accept01", "reader01"),
}
# Historical C1 *training* wall times. An illustrative time ratio only.
CN_RATIO = 30457.50 / 14660.01
CN_PRICE = 0.05


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset(path, expected):
    verify(sha(path) == expected, f"changed asset: {path}")


def size(folder):
    entries = list(folder.rglob("*"))
    files = [p for p in entries if p.is_file()]
    return dict(files=len(files), directories=len(entries) - len(files), bytes=sum(p.stat().st_size for p in files))


def stage_cost(folder, r):
    build = sum(b[k]["cpu_s"] for b in r.get("builds", {}).values() for k in ("lower", "compile"))
    return dict(
        site=r["site"] or "shared",
        item=folder.name,
        cpu=r["cpu"],
        cpu_s=r["cpu_s"],
        wall_s=round(r["wall_s"], 6),
        build_cpu_s=build,
        peak_mib=round(r["peak_mib"], 4),
        **size(folder),
    )


def read_stage(folder, site, stage, manifest, costs):
    r, digest = store.receipt(folder, stage, site, STAGES[stage].SOURCES)
    operation = json.loads((folder / "inputs.json").read_bytes())
    verify(
        operation["site"] == site and operation["stage"] == stage and all(r[k] == v for k, v in operation.items()),
        "unmatched launch metadata",
    )
    baseline = manifest.setdefault("runtime", r["runtime"])
    verify(baseline == r["runtime"], "changed runtime")
    key = f"{site}/{folder.name}" if site else folder.name
    manifest["jobs"][key] = dict(report=digest, git=r["git"], launch=sha(folder / "inputs.json"))
    costs.append(stage_cost(folder, r))
    if stage in ("input", "native"):
        asset(folder / "used_run.def", r["checks"]["deck_sha256"])
    if stage == "input":
        asset(folder / "initial.npz", r["initial"])
        verify(r["initial_clock"] == 0 and list(r["blocks"]) == list(map(str, store.ENDS)), "forcing range")
        for end, record in r["blocks"].items():
            for name in ("raw", "half"):
                asset(folder / f"{name}-{end}.npz", record[name])
    if stage == "native":
        asset(folder / "day1.npz", r["state"])
        asset(folder / "step1.pkl", r["trace"]["first_half_hour_sha"])
    if stage == "physical":
        for name, value in r["files"].items():
            asset(folder / f"{name}.npz", value)
    return r, digest


def verify_arm(archive, arm, site, info, inputs):
    audit = info["audit"]
    verify((info["fields"], audit["days"], audit["last_clock"]) == (54, 18250, 876000), "full 50 years")
    verify(info["first"]["fields"] == 78 and info["first"]["max_abs"] <= 1e-8, "day one")
    verify((arm == "base") == ("daily" in info) and (site == SITE_A) == ("prefix" in info), "control scope")
    for key, fields, days in (("daily", 33, 18250), ("prefix", 54, 9125)):
        if key in info:
            ref = info[key]
            verify(
                (ref["fields"], ref["days"], ref["zero_mismatches"]) == (fields, days, 0) and ref["max_abs"] <= 1e-8,
                "reference mismatch",
            )
    verify(production.prefix(archive / arm) == store.ENDS, "unexpected trajectory files")
    previous = inputs
    for end in store.ENDS:
        folder = archive / arm / str(end)
        block, digest = store.sealed(folder, info["blocks"][str(end)])
        verify(block["header"] == production.header(info["link"], end, previous), "checkpoint predecessor")
        for name, key in (("labels", "labels"), ("end", "state")):
            asset(folder / f"{name}.npz", block[key])
        if end == store.ENDS[0]:
            asset(folder / "day1.npz", block["day1"])
        previous = digest
    return dict(
        site=site,
        arm=arm,
        days=audit["days"],
        fields=info["fields"],
        last_clock=audit["last_clock"],
        first_max_abs=info["first"]["max_abs"],
        base50_max_abs=info.get("daily", {}).get("max_abs", "NA"),
        D1_25y_max_abs=info.get("prefix", {}).get("max_abs", "NA"),
        **audit["closure"],
        min_soil_K=audit["min_soil_K"],
        **size(archive / arm),
    )


def verify_split(folder, last, release, reader):
    key = str(last)
    idx, pin = store.sealed(folder / f"train-{last}", release["indexes"][key])
    data.check_index(idx, release["site"], last)
    result = reader["checks"][key]
    verify(
        idx["inputs"] == release["inputs"]
        and all(
            idx["blocks"][arm] == {k: v for k, v in entry["blocks"].items() if int(k) <= last}
            for arm, entry in release["arms"].items()
        ),
        "split content",
    )
    verify(
        result["index"] == pin
        and result["last_clock"] == idx["last_clock"]
        and result["days"] == (last - 1960) * 365
        and result["arms"] == len(store.ARMS)
        and result["files"] == 6 + 12 * ((last - 1960) // 5)
        and result["later_arrays"] == 0
        and result["norm_values"] == 50,
        "reader scope",
    )
    return result


def site_evidence(folder, site, manifest, costs, checks):
    names = ATTEMPTS[site]
    verify({p.name for p in folder.iterdir()} == {*names, "labels01"}, "unexpected site files")
    jobs, pins = {}, {}
    for name in names:
        jobs[name], pins[name] = read_stage(folder / name, site, name[:-2], manifest, costs)
    release, reader, initial = jobs["accept01"], jobs["reader01"], jobs["input01"]
    verify(
        initial["files"] == manifest["jobs"]["files01"]["report"]
        and release["inputs"] == pins["input01"]
        and reader["accept"] == pins["accept01"],
        "input or release pin",
    )
    attempts = [folder / name for name in names if name.startswith("generate")]
    index, runs = accept.lineage(attempts, site, pins["input01"])
    verify(release["attempts"] == runs and index == {k: v["blocks"] for k, v in release["arms"].items()}, "lineage")
    archive = folder / "labels01"
    verify({p.name for p in archive.iterdir()} == set(store.ARMS), "unregistered arm")
    for arm in store.ARMS:
        checks.append(verify_arm(archive, arm, site, release["arms"][arm], pins["input01"]))
    costs.append(
        dict(site=site, item="labels01", cpu="NA", cpu_s=0, wall_s=0, build_cpu_s=0, peak_mib="NA", **size(archive))
    )
    row = manifest["sites"][site] = dict(
        accept=pins["accept01"],
        initial=initial["initial"],
        inputs=pins["input01"],
        weather=initial["path"],
        input_cpu_s=initial["cpu_s"],
        weather_cpu_s=initial["weather"]["cpu_s"],
        split={str(last): verify_split(folder / "accept01", last, release, reader) for last in accept.CUTOFFS},
    )
    if site == SITE_A:
        control = jobs["replay01"]
        verify(
            release["comparison"] == pins["replay01"]
            and control["bitwise"]
            and release["replayed_elements"] == control["elements"]
            and initial["initial_exact"] == 136,
            "replay",
        )
        row.update(replayed_elements=control["elements"], initial_exact=136)
    else:
        physical = jobs["physical01"]
        verify(
            release["comparison"] == pins["physical01"]
            and release["native"] == physical["native"] == pins["native01"]
            and physical["ten"]["passed"]
            and not physical["end"]["beyond"]
            and initial["suffix_exact"] == 16,
            "native",
        )
        row.update(
            native_day1_max_abs=physical["ten"]["max_abs"],
            suffix_exact=16,
            carry={k: v for k, v in physical["end"].items() if k != "metrics"},
        )


def cost_inputs(costs):
    """Charge one input, generation and acceptance per site. Exclude pilot-only controls."""
    rates, builds, arm_bytes, site_bytes = [], [], [], []
    used = 0
    for site in store.SITES:
        items = {r["item"]: r for r in costs if r["site"] == site}
        runs = [v for k, v in items.items() if k.startswith("generate")]
        builds.extend(r["build_cpu_s"] for r in runs)
        rates.append((sum(r["cpu_s"] - r["build_cpu_s"] for r in runs) + items["accept01"]["cpu_s"]) / len(store.ARMS))
        overhead = sum(r["bytes"] for r in (*runs, items["accept01"], items["input01"]))
        used += overhead + items["labels01"]["bytes"]
        site_bytes.append(overhead)
        arm_bytes.append(items["labels01"]["bytes"] / len(store.ARMS))
    return dict(
        arm_cpu_s=sorted(rates),
        build_cpu_s=sorted(builds),
        site_bytes=sorted(site_bytes),
        arm_bytes=sorted(arm_bytes),
        retained_pilot_bytes=used,
        full_check_cpu_s=sum(
            r["cpu_s"] for r in costs if r["site"] == SITE_B and r["item"] in ("physical01", "native01", "reader01")
        ),
        full_check_bytes=sum(
            r["bytes"] for r in costs if r["site"] == SITE_B and r["item"] in ("physical01", "native01", "reader01")
        ),
    )


def projection(sites, arms, cached, full, rates, fresh, reuse, weather, shared):
    """Remaining production. Cache sensitivity is separate from the main, all-fresh estimate."""
    verify(2 <= full + 1 <= cached <= sites and arms >= sites * 5, "scenario dimensions")
    n, a = sites - 2, arms - 10
    # Both pilot sites have overlapping 48y records. Only A had the 50y cache before D2.
    complete = full - 1
    suffix = cached - 2 - complete
    saving = complete * (fresh - reuse) + suffix * (fresh - reuse - 2 * weather / 50)
    result = dict(
        sites=sites,
        trajectories=arms,
        train_years=35 * arms,
        dev_years=15 * arms,
        remaining_sites=n,
        remaining_trajectories=a,
        complete_cache=complete,
        suffix_cache=suffix,
        savings_core_h=round(saving / 3600, 3),
    )
    for key, i in (("lo", 0), ("hi", -1)):
        hours = (shared + n * (fresh + rates["build_cpu_s"][i]) + a * rates["arm_cpu_s"][i]) / 3600
        added = n * rates["site_bytes"][i] + a * rates["arm_bytes"][i]
        result[f"remaining_core_h_{key}"] = round(hours, 3)
        result[f"if_cache_core_h_{key}"] = round(hours - saving / 3600, 3)
        result[f"illustrative_CNY_{key}"] = round(hours * CN_RATIO * CN_PRICE, 3)
        thorough = hours + n * rates["full_check_cpu_s"] / 3600
        result[f"with_controls_core_h_{key}"] = round(thorough, 3)
        result[f"with_controls_CNY_{key}"] = round(thorough * CN_RATIO * CN_PRICE, 3)
        result[f"additional_GB_{key}"] = round(added / 1e9, 3)
        result[f"dataset_GB_{key}"] = round((added + rates["retained_pilot_bytes"]) / 1e9, 3)
        result[f"additional_with_controls_GB_{key}"] = round((added + n * rates["full_check_bytes"]) / 1e9, 3)
    return result


def scenarios(manifest, rows):
    sites = manifest["sites"]
    inputs = [
        manifest["cost_inputs"],
        sites[SITE_B]["input_cpu_s"],
        sites[SITE_A]["input_cpu_s"],
        sites[SITE_B]["weather_cpu_s"],
        manifest["shared_cpu_s"],
    ]
    lookup = {r["site"]: r for r in rows}
    order = inventory.candidate_sites(rows)
    verify(set(store.SITES) <= set(order[:35]) and len(order) == 84, "pilot outside production cohort")
    for size in (35, 58, 84):
        group = [lookup[key] for key in order[:size]]
        cached = sum(r["base48_c108"] == "admitted" for r in group)
        full = sum(r["cold50"] == "base_physical_and_hybrid_50y" for r in group)
        options = {"base5": 0}
        if size >= 58:
            options.update(add20x4=80, all_except8x4=(size - 8) * 4, all_except8x6=(size - 8) * 6)
        for variant, extra in options.items():
            yield dict(design=variant, **projection(size, 5 * size + extra, cached, full, *inputs))


def table(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def collect(folder):
    verify({p.name for p in folder.iterdir()} == {"files01", *store.SITES}, "unexpected pilot files")
    rows = inventory.load_inventory()
    manifest = dict(
        contract=store.contract(),
        roster=inventory.TABLE_SHA256,
        coverage=sha(HERE / "TEACHER50_PARAMETER_COVERAGE.tsv"),
        jobs={},
        sites={},
        cn_price=CN_PRICE,
        cn_training_ratio=CN_RATIO,
    )
    costs, checks = [], []
    shared, _ = read_stage(folder / "files01", None, "files", manifest, costs)
    manifest["shared_cpu_s"] = shared["cpu_s"]
    for site in store.SITES:
        site_evidence(folder / site, site, manifest, costs, checks)
    totals = manifest["totals"] = dict(
        **size(folder),
        cpu_s=sum(r["cpu_s"] for r in costs),
        production_cpu_s=sum(
            r["cpu_s"] for r in costs if r["item"].startswith(("files", "input", "generate", "accept"))
        ),
        trajectories=len(checks),
        station_parameter_years=sum(r["days"] for r in checks) // 365,
    )
    verify(all(totals[k] == sum(r[k] for r in costs) for k in ("files", "bytes")), "unattributed pilot files")
    verify(
        len(manifest["jobs"]) == 13 and len(checks) == 10 and totals["station_parameter_years"] == 500, "pilot coverage"
    )
    manifest["cost_inputs"] = cost_inputs(costs)
    rendered = {
        "COST.tsv": table(costs),
        "CHECKS.tsv": table(checks),
        "BUDGET.tsv": table(list(scenarios(manifest, rows))),
    }
    manifest["tables"] = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in rendered.items()}
    rendered["MANIFEST.json"] = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return rendered


def publish(directory, rendered, create):
    files = {directory / f"TEACHER50_{k}": v.encode("utf8") for k, v in rendered.items()}
    if create:
        verify(not any(p.exists() for p in files), "release already exists")
        for path, raw in files.items():
            with path.open("xb") as stream:
                stream.write(raw)
    for path, raw in files.items():
        verify(path.read_bytes() == raw, f"release changed: {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="create a new release without overwriting any file")
    args = parser.parse_args()
    records = collect(args.pilot)
    publish(HERE, records, args.write)
    print("Verified D2", json.loads(records["MANIFEST.json"])["totals"])
