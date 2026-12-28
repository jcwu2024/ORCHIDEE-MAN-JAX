"""Non-submitting estimates from old CPU receipts, gauges, and actual array headers."""

import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import baseline, evidence, ledger, references, secondary, synthesis
from . import inventory as inv

PRICE = 0.05
PROBE = "2d261963a5a8de62e05ab1050c4dcf521142020dd2f92697b8b0f38d28e48c38"
MEASURED = "7f93141ed7ccb4d1642935fe03f1aff18c360b6e314931078b3e9d34135424b0"
INTERFACE = "5c67967bc4563d05bbdf6023ca59e270472647f4d010fdad53aef50a0d8f6f5e"
CYCLES = {
    "141.0-075.0": "0679feaf84587d444f84121b2cbdb71e52127cde579c31fe793ce884538c2706",
    "249.0-113.0": "60add7cd77ffc2a2f6d3b94f16cbcb4a6fe0a2704764268e607e95ff2d975e8c",
}
FIRST_WINDOWS = ("247.0-113.0", "253.0-111.0", "261.0-105.0", "273.0-101.0")


def daily_inputs(root, batch):
    stations, _ = secondary.sources(root)
    meta = json.loads(inv.pinned(batch / "review/native/index.json", baseline.INDEX))
    linux = {s: x["accounting"] for s, x in meta.items() if x["platform"] == "Linux" and x["schema"] == "28d"}
    verify(
        len(linux) == 35 and all(x["allocation"]["SLURM_CPUS_PER_TASK"] == "1" for x in linux.values()), "Linux sample"
    )
    kept = []
    for z in stations:
        s = z["site"]
        if s not in linux or z["secondary"] != "0":
            continue
        verify(z["access"] == "compare_only" and z["record_sha256"] == meta[s]["pin"], "reference scope")
        folder = root / z["folder"]
        files = [folder / "run.json", folder / "complete.json", folder / "1961/step1.pkl"]
        for y in range(1961, 2011):
            files.extend(
                folder / str(y) / k
                for k in ("day1.pkl", "final.pkl", "days.npy", "year.json", "link.json", "used_run.def")
            )
        kept.append(sum(f.stat().st_size for f in files))
    verify(len(kept) == 35 and len(files) == 303, "file scope")
    return dict(
        sample={
            k: synthesis.quantiles([r[k] for r in linux.values()])
            for k in ("child_cpu", "parent_cpu", "wall", "sum_year_wall", "peak_mib")
        },
        counted_bytes=synthesis.quantiles(kept),
        entries_per_site=354,
        uncompressed_ten_days=18250 * 10 * 8,
        historical_windows={s: meta[s]["accounting"] for s in FIRST_WINDOWS},
    )


def compact_fields(root, batch):
    """Use a versioned physical archive (not a D9 tensor) to count actual 54-array payloads."""
    p = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    site = "141.0-075.0"
    info = p["sites"][site]["reuse"]
    case = root / info["path"]
    owner = inv.checked(case, info["pin"])
    rec = inv.checked(case / "physical", owner["physical"][1])
    name = "labels-1965"
    pin = rec["runs"]["labels"]["files"][name]
    raw = inv.pinned(case / "physical/labels" / (name + ".npz"), pin)
    out = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in z.infolist():
            with z.open(f) as source:
                verify(np.lib.format.read_magic(source) == (1, 0), "NPY version")
                shape, _, dtype = np.lib.format.read_array_header_1_0(source)
                size = math.prod(shape) * dtype.itemsize
                verify(shape[0] == 1825 and source.tell() + size == f.file_size and not dtype.hasobject, "header")
                out[f.filename.removesuffix(".npy")] = dict(dtype=str(dtype), shape=list(shape[1:]), raw50=size * 10)
    verify(len(out) == 54 and "transpir" in out, "native format")
    return dict(fields=out, site=site, name=name, pin=pin, bytes=sum(r["raw50"] for r in out.values()))


def windows(root):
    interface = root / inv.MAIN_REF / "interface"
    inv.pinned(interface / "FIELDS.md", INTERFACE)
    proof = json.loads(inv.pinned(interface / "probe/verified.json", PROBE))
    cycles = json.loads(inv.pinned(interface / "existing-fields.json", MEASURED))["existing"]
    verify(proof["k"] == [17521, 18912] and set(cycles) == set(CYCLES), "pilot span")
    reports = []
    recorded = {}
    for site, pin in CYCLES.items():
        run = inv.checked(root / inv.ROOT / "20261226-unified" / ("cycle-" + site + "-01"), pin)
        verify(
            run["site"] == site and run["passed"] and run["arm"] == "base" and run["physics"] == references.ENGINE,
            "cycle",
        )
        recorded[site] = dict(wall=run["wall_s"], cpu=run["cpu_s"], peak=run["peak_mib"], pin=pin)
        for y, r in cycles[site]["years"].items():
            a = r["timing_receipts"]
            stages = a["observe"]
            verify(r["target_values"] == 365 * 1235 and r["target_raw_bytes"] == 365 * 1235 * 8, "15-field count")
            observed = run["observe"][y]
            init = observed["init"]
            build = observed["build"]
            hot = sum(c["wall_s"] for c in observed["calls"])
            verify(
                abs(stages["later_364_days_wall"] - hot) < 1.0e-8
                and stages["initialization"] == init["wall_s"]
                and build["lower_s"] == stages["lower"]
                and build["compile_s"] == stages["compile_load"],
                "timing match",
            )
            reports.append(
                dict(
                    site=site,
                    year=int(y),
                    observe=stages,
                    plain=a["plain"],
                    hot_ratio=hot / a["plain"]["later_364_days_wall"],
                    visible_wall=hot + init["wall_s"] + build["lower_s"] + build["compile_s"],
                    visible_cpu=stages["later_364_days_cpu"] + init["cpu_s"] + build["prepare_cpu_s"],
                )
            )
    core = (6 + 5 + 2 + 22 + 48 * (3 + 22)) * 18250 * 8
    add = 14 * 876000 * 8
    # The other six auxiliary fields are five FP64 half-hour values and one Boolean per step.
    aux = 876000 * (5 * 8 + 1)
    verify(
        core == proof["old15"]["raw_365x50"] == 180310000
        and add == proof["plus4"]["raw_365x50"] == 98112000
        and aux == 35916000,
        "interface",
    )
    return dict(
        core=core,
        water_increment=add,
        aux_increment=aux,
        union=core + add + aux,
        windows=reports,
        combined_experiments=recorded,
        wall=synthesis.quantiles([x["visible_wall"] for x in reports]),
        hot=synthesis.quantiles([x["hot_ratio"] for x in reports]),
        ratio_29=1 + proof["hot_overhead_pct"] / 100,
        visible_cpu=synthesis.quantiles([x["visible_cpu"] for x in reports]),
    )


def quote(n, hours, concurrent):
    verify(n >= 0 and hours > 0 and concurrent > 0, "scope")
    return dict(
        allocated_core_hours=n * hours,
        cny=n * hours * PRICE,
        ideal_hours=n * hours / concurrent,
        equal_waves_hours=math.ceil(n / concurrent) * hours,
        equal_waves_core_hours=math.ceil(n / concurrent) * hours * concurrent,
        equal_waves_cny=math.ceil(n / concurrent) * hours * concurrent * PRICE,
    )


def size(n, bytes_per_station):
    return round(n * bytes_per_station / 2**30, 5)


def project(n, daily, captures, compact, slots=24):
    wall = daily["sample"]["wall"]
    core = wall["p50"] / 3600
    # These two historical windows are different implementations, hosts and years.
    # Do not turn a short hot timing into an asserted cluster production rate.
    warm = core * captures["ratio_29"]
    cold = captures["wall"]["p100"] * 50 / 3600
    return dict(
        stations=n,
        parallel=slots,
        daily_scenarios={k: quote(n, wall[k] / 3600, slots) for k in ("p0", "p50", "p90", "p100")},
        observed_process_hours_p50=n * daily["sample"]["child_cpu"]["p50"] / 3600,
        daily_bytes_p50_GiB=size(n, daily["counted_bytes"]["p50"]),
        unpacked_entries=n * daily["entries_per_site"],
        ten_arrays_only_GiB=size(n, daily["uncompressed_ten_days"]),
        full_capture_if_cached=quote(n, warm, slots),
        full_capture_if_rebuilding=quote(n, cold, slots),
        full_pair_if_no_prior=quote(n, core + warm, slots),
        full_pair_if_rebuilding=quote(n, core + cold, slots),
        full15_uncompressed_GiB=size(n, captures["core"]),
        full19_uncompressed_GiB=size(n, captures["core"] + captures["water_increment"]),
        full25_uncompressed_GiB=size(n, captures["union"]),
        compact54_uncompressed_GiB=size(n, compact["bytes"]),
        compact54_plus3_uncompressed_GiB=size(n, compact["bytes"] + 13 * 876000 * 8),
    )


def measure(root, batch):
    daily = daily_inputs(root, batch)
    compact = compact_fields(root, batch)
    captures = windows(root)
    return dict(
        daily=daily,
        compact=compact,
        windows=captures,
        unit_price=PRICE,
        inputs=dict(
            interface=INTERFACE,
            probe=PROBE,
            old=MEASURED,
            plan=inv.PLAN,
            full=baseline.INDEX,
            primary=secondary.DIRECTORY,
        ),
    )


def budgets(result, summary):
    manifest = json.loads((summary / "summary.json").read_bytes())
    rows = list(
        csv.DictReader(
            inv.pinned(summary / "stations-669.tsv", manifest["files"]["stations-669.tsv"]).decode().splitlines(),
            delimiter="\t",
        )
    )
    verify(len(rows) == 669 and manifest["plan"] == inv.PLAN, "roster")
    missing = [r for r in rows if r["full_fields"] == "0"]
    needed = [r for r in rows if r["needs_daily_state_10"] == "True"]
    complete = [r for r in rows if r["status"] == "completed"]
    verify(len(missing) == 604 and len(needed) == 606, "reference union")
    groups = dict(
        linux_pilot=1,
        missing_any=len(missing),
        two_partial=2,
        missing_ten=len(needed),
        main_available=65,
        active_paper_outside_missing=sum(r["paper_annual"] == "False" for r in needed),
        sealed_role_separate=sum(r["role"] == "test" for r in needed),
        training_role=sum(r["role"] == "train" for r in needed),
        audit_train_dev=sum(r["role"] != "test" for r in needed),
        completed=len(complete),
        completed_no_ten=sum(r["integrated"] == "True" for r in needed),
        boundary_no_ten=sum(r["status"] in ("forcing_excluded", "physical_exit") for r in needed),
        within_strict=manifest["decisions"]["counts"]["strict"],
        outputs_only=manifest["decisions"]["full_strict_pass"],
        recheck_inputs_only=sum(r["needs_driver_resolution"] == "True" for r in rows),
        recheck_with_control=sum(r["cross_platform_review"] == "True" for r in rows),
        all=669,
    )
    return {k: project(n, result["daily"], result["windows"], result["compact"]) for k, n in groups.items()}


def run(root, batch, summary, measure_pin=None):
    path = batch / "review/scenarios.json"
    if measure_pin:
        r = json.loads(inv.pinned(path, measure_pin))
    else:
        r = measure(root, batch)
        print(path, evidence.write_once(path, ledger.dump(r)))
    out = budgets(r, summary)
    receipt = dict(
        measurement=sha(path.read_bytes()),
        summary=sha((summary / "summary.json").read_bytes()),
        scopes=out,
        authorization=False,
    )
    print("budget", evidence.write_once(summary / "budget.json", ledger.dump(receipt)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "batch", "summary"):
        p.add_argument(k, type=Path)
    p.add_argument("--measure-pin")
    a = p.parse_args()
    run(a.root, a.batch, a.summary, a.measure_pin)
