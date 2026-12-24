"""Read-only checks on sealed D5 teacher packages, their recovered copies and their training caches."""

import json

import numpy as np

from . import multisoil_common as common
from . import multisoil_labels as labels
from . import multisoil_recover as recover
from . import teacher50_store as store
from .delivery_capture import sha, verify

YEARS = tuple(range(1961, 2011))
SITES = tuple(common.SITES)
PRODUCTION = ("input", "physical", "labels", "control", "cache")
BALANCES = ("soil", "canopy", "evaporation", "energy", "live_gC", "npp_gC")


def stages(site):
    """Versions selected by run purpose and registered station, never by final error."""
    i = SITES.index(site)
    return {
        "input": "input-01",
        "physical": "physical-02",
        "labels": "labels-03" if i == 3 else "labels-02",
        "control": "control-03" if i == 3 else "control-02",
        "cache": "cache-03" if i == 0 else "cache-04",
        "recover": "recover-01",
        "native": "native-02" if i < 3 else "native-01",
        "pairs": "pairs-02",
        "gradient": "gradient-02" if i == 0 else "gradient-01",
        "gradient-native": "gradient-native-03" if i == 0 else "gradient-native-01",
        **({"gradient-static": "gradient-static-01"} if i == 3 else {}),
        **({"sweep": "sweep-01"} if i in (1, 3, 4) else {}),
        **({"localize": "localize-01", "localize_late": "localize-02"} if i == 0 else {}),
        **({"roundoff": "roundoff-01"} if i in (0, 3) else {}),
    }


def links(receipt, pins, *keys):
    verify(
        all(receipt[k] == pins["input" if k in ("inputs", "input_report") else k] for k in keys), "mismatched stages"
    )


def file_counts(folder):
    files = [p for p in folder.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def prefix_cost(path, report):
    """Charge recovered complete years once. Interrupted years have no sealed elapsed record."""
    if not report.get("prior"):
        return 0.0
    cpu = wall = 0.0
    for year, digest in sorted(report["years"].items()):
        payload = (path / year / "year.json").read_bytes()
        verify(sha(payload) == digest, "retained year")
        item = json.loads(payload)
        cpu += item["cpu_s"]
        wall += item["wall_s"]
        if digest == report["prefix_pin"]:
            verify(cpu == report["retained_sum_year_cpu_s"], "retained CPU")
            return wall
    raise ValueError("missing retained boundary")


def receipts(folder, site, names):
    runs, pins, rows = {}, {}, []
    for role, tag in names.items():
        row, token = common.verified(folder / tag, site, "localize" if role == "localize_late" else role)
        runs[role], pins[role] = row, token
        files, size = file_counts(folder / tag)
        cpu = row["cpu_s"] + row.get("child_cpu_s", 0) + row.get("retained_sum_year_cpu_s", 0)
        retained = prefix_cost(folder / tag, row) if role == "native" else 0.0
        rss = max(row["peak_mib"], row.get("child_peak_mib", 0))
        rows.append(
            dict(
                site=site,
                usda=row["njsc"],
                stage=tag,
                receipt=token,
                script_manifest=sha(json.dumps(row["source"], sort_keys=True).encode()),
                head_at_start=row["git"],
                worker=row["cpu"],
                cpu_s=cpu,
                wall_s=row["wall_s"] + retained,
                retained_wall_s=retained,
                retained_cpu_s=row.get("retained_sum_year_cpu_s", 0),
                peak_single_mib=rss,
                files=files,
                bytes=size,
            )
        )
    first = runs["input"]
    verify(all(x["runtime"] == first["runtime"] for x in runs.values()), "physical runtime mismatch")
    for r in runs.values():
        if "paper" in r:
            verify(r["paper"] == first["paper"], "mismatched station configuration")
    return runs, pins, rows


def clock(weather):
    verify(weather["initial_clock"] == 0 and set(weather["paper"]["restart"].values()) == {"NONE"}, "cold start")
    for year, part in zip(YEARS, weather["years"], strict=True):
        last = (year - 1960) * 17520
        verify([part[k] for k in ("year", "days", "first", "last")] == [year, 365, last - 17519, last], "annual clock")
    verify(weather["materials"]["mcs_mineral"] == weather["materials"]["porosity"], "porosity")


def archive(root, site, receipt, sizes):
    n = SITES.index(site) + 5
    batch = f"batch-{n:03}"
    pack, audit, copy = (
        json.loads((root / "storage" / f"{batch}-{mode}.json").read_bytes()) for mode in ("pack", "verify", "restore")
    )
    verify(pack["pin"] == audit["pin"] and copy["pin"] == receipt["restored"], "archive or restore pin")
    names = {site + "/" + k for k in receipt["phases"]}
    for run in (pack, audit, copy):
        verify(run["target_batch"].replace("\\", "/").split("/")[-1] == batch, "archive target")
        verify(set(run["stages"]) == names and run["stage_bytes"] == sizes, "archive stage list")
        verify(run["bytes"] == sum(sizes.values()) and run["files"] == pack["files"], "archive totals")
    return dict(
        batch=batch,
        package_pin=pack["pin"],
        restore_pin=copy["pin"],
        raw_bytes=pack["bytes"],
        source_files=pack["files"],
        source_dirs=pack["directories"],
        pack_s=pack["elapsed_s"],
        verify_s=audit["elapsed_s"],
        restore_s=copy["elapsed_s"],
    )


def cache_proof(folder, cache, teacher, names):
    verify(cache["format"] == "D5-cache-2" and cache["label_sources"] == teacher["source"], "training cache provenance")
    verify(list(cache["arms"]) == names and teacher["materials"] == cache["materials"], "cached arms or soil")
    verify(
        len(cache["properties"]) == 9 and cache["properties"]["mcs"] == teacher["materials"]["porosity"],
        "soil features",
    )
    files = {"initial.npz": cache["initial"], **{f"forcing-{y}.npz": v for y, v in cache["drivers"].items()}}
    for name, part in cache["arms"].items():
        link = labels.binding(
            cache["site"], name, cache["inputs"], cache["paper"]["parameter_readback"], teacher["source"]
        )
        verify(part["link"] == link, "cached parameters")
        for end in ("1995", "2010"):
            files[f"{name}-{end}.npz"] = part["files"][end]
            actual = part["checks"][end]
            verify(actual["days"] == (int(end) - 1960) * 365, "cache span")
            verify(actual["conditional"]["fields"] == 16 and actual["joint"]["fields"] == 158, "example contract")
    verify(files.keys() == cache["bytes"].keys() and len(files) == 13, "cache entries")
    for f, pin in files.items():
        path = folder / f
        verify(path.stat().st_size == cache["bytes"][f] and sha(path.read_bytes()) == pin, "training cache file")


def teacher_rows(site, teacher, recovered):
    rows = []
    for name, data in recovered["arms"].items():
        parts = teacher["arms"][name]
        verify(sorted(parts) == list(map(str, store.ENDS)) and data["blocks"] == 10, "missing labels")
        for end, row in parts.items():
            verify(row["checks"]["last_clock"] == (int(end) - 1960) * 17520, "label clock")
        totals = np.asarray(data["annual_carbon"])
        stocks = np.asarray(data["endpoint"])
        verify(totals.shape == (50, 4) and stocks.shape == (50, 2) and data["daily_values"] == 109500, "integral")
        verify(np.isfinite(totals).all() and np.isfinite(stocks).all(), "nonfinite recovered values")
        np.testing.assert_array_equal(data["scales"], labels.ARMS[name])
        for key in BALANCES:
            verify(
                data["closure"][key] == max(v["checks"]["closure"][key] for v in parts.values()), "recovered closure"
            )
        rows.append(
            dict(
                site=site,
                usda=common.SITES[site],
                arm=name,
                **dict(zip(labels.AXES, data["scales"], strict=True)),
                **{f"{key}_sum": v for key, v in zip(("GPP", "NPP", "maint", "growth"), totals.sum(0), strict=True)},
                AGB_2010=stocks[-1, 0],
                BGB_2010=stocks[-1, 1],
                **data["counts"],
                **data["closure"],
                block_cpu_s=sum(v["cpu_s"] for v in parts.values()),
                block_wall_s=sum(v["wall_s"] for v in parts.values()),
            )
        )
    return rows


def check_teacher(root, site, runs, pins, rows):
    trial = stages(site)
    weather, physical, lab, ctl, cache = (runs[k] for k in PRODUCTION)
    recovered = runs["recover"]
    names = recover.design(root / "params-final" / "core_plan.tsv", site)
    clock(weather)
    verify(recovered["design"] == recover.DESIGN and list(recovered["arms"]) == list(lab["arms"]) == names, "five arms")
    for role in ("labels", "physical"):
        links(runs[role], pins, "inputs")
        verify(runs[role]["materials"] == weather["materials"], "changed soil")
        verify(runs[role]["water_thresholds"] == ("legacy2" if common.SITES[site] == 2 else "indexed"), "wrong kernel")
    links(ctl, pins, "inputs", "labels", "physical")
    links(cache, pins, "inputs", "labels", "control")
    links(recovered, pins, "inputs", "labels", "control", "physical")
    verify(ctl["passed"] and recovered["passed"] and ctl["trace"]["bits_different"] == 0, "instrumentation")
    verify(ctl["trace"]["values"] == 1629134 and physical["audit"]["last_clock"] == 876000, "base coverage")
    if common.SITES[site] == 2:
        old = ctl["legacy"]
        verify(old["passed"] and old["bits_different"] == 0 and old["values"] == 30372884, "USDA2 regression")
    cache_proof(root / "sites" / site / trial["cache"], cache, lab, names)
    info = {k: next(r for r in rows if r["stage"] == trial[k]) for k in PRODUCTION}
    sizes = {site + "/" + info[k]["stage"]: info[k]["bytes"] for k in PRODUCTION[:-1]}
    storage = archive(root, site, recovered, sizes)
    verify(storage["source_files"] == sum(info[k]["files"] for k in PRODUCTION[:-1]), "source entries")
    sizes = cache["bytes"]
    storage.update(
        cache_files=info["cache"]["files"],
        cache_bytes=info["cache"]["bytes"],
        cache_payload=sum(sizes.values()),
        cache35_payload=sum(v for f, v in sizes.items() if not f.endswith("-2010.npz")),
        cache_shared=sum(v for f, v in sizes.items() if f.startswith(("forcing-", "initial."))),
        label_bytes=info["labels"]["bytes"],
        core_cpu_s=sum(info[k]["cpu_s"] for k in PRODUCTION),
        core_wall_s=sum(info[k]["wall_s"] for k in PRODUCTION),
        trace_values=ctl["trace"]["values"],
        d2_values=ctl.get("legacy", {}).get("values", ""),
    )
    arms = teacher_rows(site, lab, recovered)
    np.testing.assert_array_equal(
        [arms[0]["AGB_2010"], arms[0]["BGB_2010"]], [physical["audit"]["endpoint"][k] for k in ("AGB", "BGB")]
    )
    return arms, storage
