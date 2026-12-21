"""Read the sealed B8 training teachers and audit their *daily* water balance."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter, process_time

import psutil

CPU = 20
ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "output", "cache", "tables"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(CPU,), required=True)
    parser.add_argument("--readback", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])


# ruff: noqa: E402
import numpy as np

from . import bridge_soil_archive as archive
from . import bridge_trace as trace
from . import bridge_train as train
from . import daily_boundary, daily_labels, shared_data, water_ledger
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = train.BASE / "water_balance"
SOURCES = tuple(
    dict.fromkeys(
        archive.SOURCES
        + (
            "compact_water",
            "compact_prepare",
            "compact_model",
            "water_ledger",
            "decoder_weather",
            "compact_driver",
            "bridge_water_balance",
        )
    )
)
ARMS = archive.ARMS
DAYS = archive.DAYS
N_SITES = archive.N_SITES
CLOCK = archive.CLOCK
ATOL = 1e-8
MC_MAX = 0.41
MC_RESIDUAL = 0.057
FIELDS = (
    "store_start",
    "store_end",
    "soil_start",
    "soil_end",
    "wet",
    "bare",
    "transpir",
    "runoff",
    "drainage",
    "effective_ground",
    "effective_outflow",
    "residual",
    "store_capacity",
)
SCHEMA = dict(rain=(N_SITES, DAYS), daily=(N_SITES, len(ARMS), DAYS, len(FIELDS)))
QUANTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
B8_KEYS = ("initial_mc", "mc", "weather")
FLUXES = ("wet", "bare", "transpir", "runoff", "drainage", "effective_outflow", "residual")


def numeric(name, value, shape):
    return archive.numeric(name, value, shape)


def fields_of(array):
    verify(array.shape[-1] == len(FIELDS), "daily fields")
    return {k: array[..., j] for j, k in enumerate(FIELDS)}


def daily_rows(initial_store, initial_mc, thickness, rain, store, mc, wet, bare, transpir, runoff, drainage, capacity):
    """Source mm/step inputs, no clipping; reconstruct the effective ground/outflow and independent residual.

    The trailing axis of wet, bare, transpir is the 48 source intervals. Rain,
    runoff, drainage and store are already daily amounts/state. The independent
    supplied runoff and drainage never enter either effective-flux expression.
    """
    n = len(rain)
    verify(n > 0, "nonempty daily interval")
    for k, a in (("rain", rain), ("store", store), ("runoff", runoff), ("drainage", drainage), ("capacity", capacity)):
        numeric(k, a, (n,))
    for k, a in (("wet", wet), ("bare", bare), ("transpir", transpir)):
        numeric(k, a, (n, 48))
    numeric("mc", mc, (n, 11))
    numeric("initial_mc", initial_mc, (11,))
    numeric("thickness", thickness, (11,))
    verify(np.isfinite(initial_store) and (thickness > 0).all(), "initial store or thickness")
    soil_end = mc @ thickness
    soil_start = np.r_[np.dot(initial_mc, thickness), soil_end[:-1]]
    store_start = np.r_[initial_store, store[:-1]]
    wet, bare, transpir = (a.sum(axis=-1) for a in (wet, bare, transpir))
    ground = rain - wet - (store - store_start)
    effective = ground - bare - transpir - (soil_end - soil_start)
    residual = (runoff + drainage) - effective
    return np.column_stack(
        (
            store_start,
            store,
            soil_start,
            soil_end,
            wet,
            bare,
            transpir,
            runoff,
            drainage,
            ground,
            effective,
            residual,
            capacity,
        )
    )


def counts(a, *, lower=0.0, upper=None, atol=ATOL):
    x = np.asarray(a)
    result = dict(
        n=int(x.size),
        minimum=float(x.min()),
        maximum=float(x.max()),
        zero=int((x == 0.0).sum()),
        below=int((x < lower).sum()),
        below_tol=int((x < lower - atol).sum()),
    )
    if upper is not None:
        result.update(above=int((x > upper).sum()), above_tol=int((x > upper + atol).sum()))
    return result


def distribution(values):
    a = np.asarray(values).ravel()
    verify(len(a) > 0 and np.isfinite(a).all(), "finite distribution")
    return dict(
        n=int(a.size),
        mean=float(a.mean()),
        mean_abs=float(np.abs(a).mean()),
        **{f"p{i:02}": float(v) for i, v in zip(QUANTILES, np.percentile(a, QUANTILES), strict=True)},
        negative=int((a < 0).sum()),
        negative_tol=int((a < -ATOL).sum()),
        zero=int((a == 0).sum()),
        positive=int((a > 0).sum()),
        abs_gt_atol=int((np.abs(a) > ATOL).sum()),
    )


def check_daily(rows, rain, z, initial_store, initial_mc, thickness):
    f = fields_of(rows)
    np.testing.assert_array_equal(f["store_start"][0], initial_store)
    np.testing.assert_array_equal(f["store_start"][1:], f["store_end"][:-1])
    np.testing.assert_array_equal(f["soil_start"][0], np.dot(initial_mc, thickness))
    np.testing.assert_array_equal(f["soil_start"][1:], f["soil_end"][:-1])
    ds = f["soil_end"] - f["soil_start"]
    dc = f["store_end"] - f["store_start"]
    residual = f["residual"]
    soil_drift = f["soil_end"][-1] - f["soil_start"][0]
    store_drift = f["store_end"][-1] - f["store_start"][0]
    tol = 1e-8
    np.testing.assert_allclose((ds.sum(), dc.sum()), (soil_drift, store_drift), atol=tol, rtol=0.0)
    # Distinct from the archived per-step peak: compare daily total of independently recorded R + D
    # with the effective amount reconstructed only from states and ENERBIL fluxes.
    annual = np.arange(len(rain)) % 365 == 0
    ledger = {k: float(np.abs(z["ledger." + k]).max()) for k in ("soil", "canopy", "evaporation", "energy")}
    np.testing.assert_array_less(list(ledger.values()), [1e-8, 1e-8, 1e-8, 1e-7])
    # Each peak bounds the *sum* of 48 raw per-step ledger residuals. The ENERBIL
    # bare/T fields may differ from the actual soil split in corner branches.
    local_envelope = 48 * (np.abs(z["ledger.soil"]) + np.abs(z["ledger.canopy"]))
    soil_cap = MC_MAX * thickness.sum()
    physical_min = MC_RESIDUAL * thickness.sum()
    h = z["humrel"]
    dry = h <= 1e-8
    return dict(
        daily=int(len(rain)),
        steps=int(z["wet"].size),
        year_boundaries=int(annual.sum()),
        half_hour={k: counts(z[k]) for k in ("wet", "bare", "transpir")},
        dry_steps=int(dry.sum()),
        dry_transpir_nonzero=int((dry & (z["transpir"] != 0)).sum()),
        dry_transpir_max_abs=float(np.max(np.abs(z["transpir"][dry]), initial=0.0)),
        mc=counts(z["moisture"], upper=MC_MAX, atol=1e-12),
        mc_below_residual=int((z["moisture"] < MC_RESIDUAL).sum()),
        soil_below_residual=int((f["soil_end"] < physical_min).sum()),
        soil=counts(f["soil_end"], upper=soil_cap),
        store_start=counts(f["store_start"], upper=f["store_capacity"]),
        store_end=counts(f["store_end"], upper=f["store_capacity"]),
        store_start_over_capacity=int((f["store_start"] > f["store_capacity"] + ATOL).sum()),
        rain=counts(rain),
        ground=counts(f["effective_ground"]),
        effective_outflow=counts(f["effective_outflow"]),
        runoff=counts(f["runoff"]),
        drainage=counts(f["drainage"]),
        residual_max_abs=float(np.abs(residual).max()),
        residual_over=int((np.abs(residual) > ATOL).sum()),
        residual_sum=float(residual.sum()),
        residual_year_max_abs=float(np.abs(residual[annual]).max()),
        residual_else_max_abs=float(np.abs(residual[~annual]).max(initial=0.0)),
        residual_over_ledger_envelope=int((np.abs(residual) > local_envelope + ATOL).sum()),
        source_peak=ledger,
        soil_drift=float(soil_drift),
        store_drift=float(store_drift),
    )


def b8_array(path, manifest, key, *, authenticate=False):
    file = path / (key + ".npy")
    r = manifest["files"][key]
    verify(
        r["file"] == file.name
        and r["shape"] == list(archive.SCHEMA[key])
        and r["dtype"] == "float64"
        and file.stat().st_size == r["bytes"],
        (key, "B8 input identity"),
    )
    if authenticate:
        verify(sha(file) == r["sha"], (key, "B8 input hash"))
    value = np.load(file, mmap_mode="r", allow_pickle=False)
    verify(value.shape == archive.SCHEMA[key] and value.dtype == np.float64 and not value.flags.writeable, key)
    return value


def files(path):
    return {
        k: dict(
            file=k + ".npy",
            sha=sha(path / (k + ".npy")),
            shape=list(shape),
            dtype="float64",
            bytes=(path / (k + ".npy")).stat().st_size,
        )
        for k, shape in SCHEMA.items()
    }


def initialize(path):
    for k, shape in SCHEMA.items():
        mapping = np.lib.format.open_memmap(path / (k + ".npy"), mode="w+", dtype=np.float64, shape=shape)
        archive.close_mapping(mapping)


def save_site(path, i, rain, daily):
    for k, payload in (("rain", rain), ("daily", daily)):
        numeric(k, payload, SCHEMA[k][1:])
        mapping = np.load(path / (k + ".npy"), mmap_mode="r+", allow_pickle=False)
        try:
            mapping[i] = payload
            mapping.flush()
        finally:
            archive.close_mapping(mapping)


def site_payload(data, site, index, proof, b8):
    case = data.case(site, 6)
    _, _, label_folder, row = data.paths[(site, 6)]
    verify(
        row["case"] == proof["case"] and row["report"] == proof["report"] and row["arms"] == proof["reference"],
        "B8 label receipts",
    )
    verify(int(case.state.clock) == CLOCK and int(np.asarray(case.site.heat.njsc).item()) == 2, "C108 USDA2 restart")
    np.testing.assert_array_equal(case.days.end_clock, CLOCK + 48 * np.arange(1, DAYS + 1))
    np.testing.assert_array_equal(case.days.new_year, np.arange(DAYS) % 365 == 0)
    initial_mc = numeric("initial_mc", case.state.fast.soil.soil.mc, (11,))
    np.testing.assert_array_equal(initial_mc, b8["initial_mc"][index])
    initial_store = float(case.state.fast.soil.store)
    # Source interception does not truncate a negative store. Diagnose its
    # recorded range and use the original carry exactly in the water ledger.
    verify(np.isfinite(initial_store), "finite initial store")
    dz = numeric("nodal spacing", case.site.water.dz, (11,))
    thickness = numeric("thickness", water_ledger.weights(dz), (11,))
    np.testing.assert_array_equal(thickness, (dz + np.r_[dz[1:], 0.0]) / 2.0)
    verify(thickness.min() > 0 and np.isclose(thickness.sum(), 2000.0), "2 m physical grid")
    weather = numeric("weather", daily_boundary.atmosphere(case.days), (DAYS, 48, 13))
    np.testing.assert_array_equal(weather, b8["weather"][index])
    rain_steps = numeric("rain", case.days.air.precip_rain, (DAYS, 48))
    verify((rain_steps >= 0).all(), "nonnegative rain")
    np.testing.assert_allclose(rain_steps, np.asarray(case.days.met[..., 7]) * 1800.0, atol=1e-12, rtol=1e-13)
    np.testing.assert_allclose(rain_steps, np.expm1(weather[..., 7]), atol=1e-12, rtol=1e-13)
    rain = rain_steps.sum(axis=1)
    payload, receipts = [], {}
    for arm_i, arm in enumerate(ARMS):
        params, z = shared_data.reference(label_folder, row, case, arm)
        daily_labels.validate(z, case.days.end_clock, case.state)
        verify(row["arms"][arm] == proof["arms"][arm]["label"], "B8 label")
        np.testing.assert_array_equal(params, proof["arms"][arm]["params"])
        np.testing.assert_array_equal(z["moisture"], b8["mc"][index, arm_i])
        for k in ("lai", "veget"):
            np.testing.assert_array_equal(z[k][0], getattr(case.state.plant, k))
        capacity = float(case.site.water.interception_capacity) * z["veget"] * z["lai"]
        arrays = [z[k] for k in ("store", "moisture", "wet", "bare", "transpir", "ledger.runoff", "ledger.drainage")]
        result = daily_rows(initial_store, initial_mc, thickness, rain, *arrays, capacity)
        checks = check_daily(result, rain, z, initial_store, initial_mc, thickness)
        checks["first_day_max_abs"] = float(np.abs(result[0] - payload[0][0]).max()) if payload else 0.0
        receipts[arm] = dict(label=row["arms"][arm], params=params.tolist(), **checks)
        payload.append(result)
        del z, arrays
    return (
        rain,
        np.stack(payload),
        dict(
            case=row["case"],
            report=row["report"],
            reference=row["arms"],
            arms=receipts,
            dz=dz.tolist(),
            thickness=thickness.tolist(),
            initial_store=initial_store,
            initial_soil=float(np.dot(initial_mc, thickness)),
            weather_rain_max_abs=float(np.abs(rain_steps - np.expm1(weather[..., 7])).max()),
            rain_half_hour=counts(rain_steps),
        ),
    )


def sealed(path):
    marker = read_json(path / "complete.json")
    r = read_json(path / "run.json", marker["run"])
    verify(
        marker == dict(run=marker["run"], sites=N_SITES, arms=N_SITES * len(ARMS), files=len(SCHEMA))
        and r["source"] == scripts(SOURCES)
        and r["format"] == 1
        and r["physics"] == trace.replay.PHYSICS
        and r["fields"] == list(FIELDS)
        and r["arms"] == list(ARMS)
        and r["sites"] == sorted(r["receipts"])
        and len(r["sites"]) == N_SITES
        and r["days"] == DAYS
        and r["clock_start"] == CLOCK
        and r["year_start"] == 1963
        and r["year_end"] == 1968
        and set(r["files"]) == set(SCHEMA)
        and not (path / "failure.json").exists(),
        "water cache receipt or source",
    )
    physical, identity_b8 = archive.sealed(Path(r["b8"]["path"]))
    verify(
        identity_b8 == r["b8"]["run"] and all(physical["files"][k] == r["b8"]["files"][k] for k in B8_KEYS),
        "B8 receipt",
    )
    return r, marker["run"]


def arrays(path, record):
    """Verified read-only day cache. Callers own and close the returned mappings."""
    opened = {}
    try:
        for k, shape in SCHEMA.items():
            r = record["files"][k]
            file = path / r["file"]
            verify(
                file.name == k + ".npy"
                and r["shape"] == list(shape)
                and r["dtype"] == "float64"
                and r["bytes"] == file.stat().st_size
                and sha(file) == r["sha"],
                (k, "archive fingerprint"),
            )
            opened[k] = np.load(file, mmap_mode="r", allow_pickle=False)
            numeric(k, opened[k], shape)
            verify(not opened[k].flags.writeable, "read-only cache")
    except BaseException:
        for v in opened.values():
            archive.close_mapping(v)
        raise
    return opened


def readback(path):
    r, digest = sealed(path)
    data = arrays(path, r)
    try:
        f = fields_of(data["daily"])
        for key in ("store", "soil"):
            np.testing.assert_array_equal(f[key + "_start"][:, :, 1:], f[key + "_end"][:, :, :-1])
        rain = data["rain"][:, None, :]
        ground = rain - f["wet"] - (f["store_end"] - f["store_start"])
        outflow = ground - f["bare"] - f["transpir"] - (f["soil_end"] - f["soil_start"])
        np.testing.assert_array_equal(f["effective_ground"], ground)
        np.testing.assert_array_equal(f["effective_outflow"], outflow)
        np.testing.assert_array_equal(f["residual"], f["runoff"] + f["drainage"] - outflow)
        for i, name in enumerate(r["sites"]):
            site = r["receipts"][name]
            np.testing.assert_array_equal(f["store_start"][i, :, 0], site["initial_store"])
            np.testing.assert_array_equal(f["soil_start"][i, :, 0], site["initial_soil"])
            for arm_i, a in enumerate(ARMS):
                result = site["arms"][a]
                residual = f["residual"][i, arm_i]
                verify(
                    float(np.abs(residual).max()) == result["residual_max_abs"]
                    and int((np.abs(residual) > ATOL).sum()) == result["residual_over"],
                    "readback residual",
                )
        return r, digest, data
    except BaseException:
        for v in data.values():
            archive.close_mapping(v)
        raise


def tsv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def balance_tables(path, tables):
    r, digest, data = readback(path)
    try:
        f = fields_of(data["daily"])
        rain = data["rain"]
        ds = f["soil_end"] - f["soil_start"]
        dc = f["store_end"] - f["store_start"]
        metrics = dict(
            soil_end=f["soil_end"],
            store_end=f["store_end"],
            soil_delta=ds,
            store_delta=dc,
            total_delta=ds + dc,
            effective_ground=f["effective_ground"],
            **{k: f[k] for k in FLUXES},
        )
        dist = [dict(group="all", field="rain_unique", **distribution(rain))]
        for key, value in metrics.items():
            dist.append(dict(group="all", field=key, **distribution(value)))
            for arm_i, arm in enumerate(ARMS):
                dist.append(dict(group=arm, field=key, **distribution(value[:, arm_i])))
        totals, controls, pair = [], [], []
        for i, site in enumerate(r["sites"]):
            for j, arm in enumerate(ARMS):
                actual = r["receipts"][site]["arms"][arm]
                one = {k: v[i, j] for k, v in f.items()}
                totals.append(
                    dict(
                        site=site,
                        arm=arm,
                        rain=float(rain[i].sum()),
                        **{k: float(one[k].sum()) for k in ("effective_ground", *FLUXES)},
                        soil_drift=float(one["soil_end"][-1] - one["soil_start"][0]),
                        store_drift=float(one["store_end"][-1] - one["store_start"][0]),
                        soil_mean=float(one["soil_end"].mean()),
                        store_mean=float(one["store_end"].mean()),
                        soil_initial=float(one["soil_start"][0]),
                        soil_final=float(one["soil_end"][-1]),
                        store_initial=float(one["store_start"][0]),
                        store_final=float(one["store_end"][-1]),
                    )
                )
                controls.append(
                    dict(
                        site=site,
                        arm=arm,
                        label=actual["label"],
                        days=actual["daily"],
                        steps=actual["steps"],
                        year_boundaries=actual["year_boundaries"],
                        first_day_max_abs=actual["first_day_max_abs"],
                        residual_max_abs=actual["residual_max_abs"],
                        residual_over=actual["residual_over"],
                        residual_sum=actual["residual_sum"],
                        residual_year_max_abs=actual["residual_year_max_abs"],
                        residual_else_max_abs=actual["residual_else_max_abs"],
                        residual_over_ledger_envelope=actual["residual_over_ledger_envelope"],
                        dry_steps=actual["dry_steps"],
                        dry_transpir_nonzero=actual["dry_transpir_nonzero"],
                        dry_transpir_max_abs=actual["dry_transpir_max_abs"],
                        mc_below_residual=actual["mc_below_residual"],
                        soil_below_residual=actual["soil_below_residual"],
                        store_start_over_capacity=actual["store_start_over_capacity"],
                        **{f"source_peak_{k}": v for k, v in actual["source_peak"].items()},
                        **{
                            f"{k}_{m}": v
                            for k in (
                                "mc",
                                "soil",
                                "store_start",
                                "store_end",
                                "ground",
                                "effective_outflow",
                                "runoff",
                                "drainage",
                            )
                            for m, v in actual[k].items()
                        },
                        **{f"step_{k}_{m}": v for k, entry in actual["half_hour"].items() for m, v in entry.items()},
                    )
                )
                if j:
                    diff = {k: f[k][i, j] - f[k][i, 0] for k in ("soil_end", "store_end", *FLUXES)}
                    diff["total_store"] = diff["soil_end"] + diff["store_end"]
                    pair.append(
                        dict(
                            site=site,
                            arm=arm,
                            **{
                                f"{k}_{kind}": float(value)
                                for k, a in diff.items()
                                for kind, value in (
                                    ("mean", a.mean()),
                                    ("mae", np.abs(a).mean()),
                                    ("sum", a.sum()) if k in FLUXES else ("final", a[-1]),
                                )
                            },
                        )
                    )
        # Preserve every matched station. The aggregate is the arithmetic mean of the sitewise quantities.
        pairs = pair + [
            dict(
                site="all",
                arm=arm,
                **{
                    k: float(np.mean([x[k] for x in pair if x["arm"] == arm]))
                    for k in pair[0]
                    if k not in ("site", "arm")
                },
            )
            for arm in ARMS[1:]
        ]
        tables.mkdir(parents=True, exist_ok=True)
        for name, rows in (("DISTRIBUTIONS", dist), ("CONTROLS", controls), ("TOTALS", totals), ("PAIRS", pairs)):
            tsv(tables / f"BRIDGE_WATER_BALANCE_{name}.tsv", rows)
        write(
            path / "summary.json",
            dict(
                cache=digest,
                sites=N_SITES,
                arms=len(ARMS),
                days=DAYS,
                tables={
                    name: dict(sha=sha(tables / f"BRIDGE_WATER_BALANCE_{name}.tsv"), rows=len(rows))
                    for name, rows in (
                        ("DISTRIBUTIONS", dist),
                        ("CONTROLS", controls),
                        ("TOTALS", totals),
                        ("PAIRS", pairs),
                    )
                },
            ),
        )
        print("verified daily cache", digest, len(totals), "site-arms", len(pair), "pairs", flush=True)
        return digest
    finally:
        for v in data.values():
            archive.close_mapping(v)


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    verify(
        args.cpu == CPU
        and proc.cpu_affinity() == [CPU]
        and all(os.getenv(k) == v for k, v in ENV.items())
        and args.output.resolve() == (args.root / BASE).resolve(),
        "local water balance scope",
    )
    physical, digest = archive.sealed(args.archive)
    verify(physical["runtime"] == ident and physical["arms"] == list(ARMS), "sealed B8 teacher identity")
    data = trace.inputs(args.root, ident)
    data.cache_size = 1
    sites = sorted(data.rows)
    verify(sites == physical["sites"] and data.evidence == physical["selection"], "training roster")
    ids = identity(args)
    verify(ids["physics"] == trace.replay.PHYSICS, "physical tree")
    args.output.mkdir(parents=True, exist_ok=True)
    previous_attempts = {}
    for folder in args.output.iterdir():
        verify(folder.is_dir() and folder.name.startswith("attempt_"), "existing successful or unarchived attempt")
        failure = read_json(folder / "failure.json")
        source = folder / "bridge_water_balance_executed.py"
        verify(failure["report"]["source"]["bridge_water_balance"] == sha(source), "failed source provenance")
        previous_attempts[folder.name] = dict(
            failure=sha(folder / "failure.json"), source=sha(source), site=failure["site"], reason=failure["reason"]
        )
    record = dict(
        **ids,
        runtime=ident,
        environment=ENV,
        format=1,
        source=scripts(SOURCES),
        b8=dict(path=str(args.archive.resolve()), run=digest, files={k: physical["files"][k] for k in B8_KEYS}),
        selection=data.evidence,
        sites=sites,
        arms=list(ARMS),
        years=6,
        days=DAYS,
        clock_start=CLOCK,
        year_start=1963,
        year_end=1968,
        fields=list(FIELDS),
        units="mm (daily flux/quantity or day boundary storage)",
        receipts={},
        previous_attempts=previous_attempts,
    )
    b8 = {}
    site = None
    try:
        initialize(args.output)
        for k in B8_KEYS:
            value = b8_array(args.archive, physical, k, authenticate=True)
            archive.close_mapping(value)
        for i, site in enumerate(sites):
            b8 = {k: b8_array(args.archive, physical, k) for k in B8_KEYS}
            try:
                rain, daily, proof = site_payload(data, site, i, physical["receipts"][site], b8)
            finally:
                for v in b8.values():
                    archive.close_mapping(v)
                b8.clear()
            save_site(args.output, i, rain, daily)
            record["receipts"][site] = proof
            memory = proc.memory_info()
            record.update(
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - start,
                peak_mib=memory.peak_wset / 2**20,
                private_peak_mib=max(record.get("private_peak_mib", 0.0), memory.private / 2**20),
                min_available_mib=min(
                    record.get("min_available_mib", float("inf")), psutil.virtual_memory().available / 2**20
                ),
            )
            verify(record["cpu_s"] < 0.4 * 3600 and proc.cpu_affinity() == [CPU], "CPU budget or affinity")
            write(args.output / "run.json", record)
            if (i + 1) % 5 == 0 or i + 1 == len(sites):
                print(
                    i + 1,
                    site,
                    round(record["cpu_s"], 2),
                    round(record["private_peak_mib"], 1),
                    round(record["min_available_mib"]),
                    flush=True,
                )
            del rain, daily
        site = None
        record["files"] = files(args.output)
        for k in B8_KEYS:
            value = b8_array(args.archive, physical, k, authenticate=True)
            archive.close_mapping(value)
        verify(
            archive.sealed(args.archive)[1] == digest and record["source"] == scripts(SOURCES),
            "inputs or source changed",
        )
        record["cpu_s"] = process_time() - cpu
        record["wall_s"] = perf_counter() - start
        write(args.output / "run.json", record)
    except Exception as exc:
        write(args.output / "failure.json", dict(site=site, reason=repr(exc), report=record))
        raise
    finally:
        for v in b8.values():
            archive.close_mapping(v)
    write(
        args.output / "complete.json",
        dict(run=sha(args.output / "run.json"), sites=N_SITES, arms=N_SITES * len(ARMS), files=len(SCHEMA)),
    )
    balance_tables(args.output, args.tables)


if __name__ == "__main__":
    if cli.readback:
        balance_tables(cli.output, cli.tables)
    else:
        run(cli)
