"""Read-only, fail-closed comparison of compact and native forward trajectories.

Both inputs are accepted only with their archived manifests and numeric ledgers.
No model code is imported, no pickle is executed, and no trajectory is generated.
"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DAYS_PER_YEAR = 365
STEPS_PER_DAY = 48
ATOL = 1e-8
ENERGY_ATOL = 1e-7
PARAMS = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
OBS = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
FIELDS = (*OBS, "biomass", "co2_to_bm", "bm_to_litter", "turnover_daily")
FLUXES = ("GPP", "NPP", "resp_maint", "resp_growth", "co2_to_bm", "bm_to_litter", "turnover_daily")
ATMOSPHERE = (
    "zlev",
    "zlevuv",
    "temp_air",
    "qair",
    "pb",
    "u",
    "v",
    "lwdown",
    "swdown",
    "precip_rain",
    "precip_snow",
    "ccanopy",
)
STATIC = ("salinity", "tide_height")


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def check_file(path, expected):
    require(sha(path) == expected, f"SHA-256 mismatch: {path}")
    return path


def reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise AuditError(f"nonfinite JSON constant: {value}")


def decode(raw):
    return json.loads(raw, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)


def read_json(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, f"SHA-256 mismatch: {path}")
    return decode(raw)


def npz(path, expected):
    with np.load(check_file(path, expected), allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), f"duplicate NPZ field: {path}")
        arrays = dict(data)
    for key, value in arrays.items():
        require(value.dtype.kind in "biuf" and np.isfinite(value).all(), f"invalid numeric array: {path}:{key}")
    return arrays


def integer(value, label):
    require(type(value) is int, f"noninteger {label}")
    return value


def equal(actual, expected, label):
    require(actual == expected, f"mismatched {label}")


def exact_array(actual, expected, label):
    require(np.array_equal(actual, expected), f"mismatched {label}")


def finite_float(value, label):
    require(type(value) in (float, int) and np.isfinite(value), f"invalid {label}")
    return float(value)


def close(actual, expected, label, atol=ATOL):
    require(abs(actual - expected) <= atol, f"mismatched {label}: {actual} versus {expected}")


def command_path(record, flag):
    command = record["command"]
    require(isinstance(command, list) and command.count(flag) == 1, f"missing or ambiguous {flag}")
    index = command.index(flag)
    require(index + 1 < len(command), f"missing argument to {flag}")
    return Path(command[index + 1])


def match_identity(record, bundle, label):
    equal(record["physics"], bundle["physics"], f"{label} physical source tree")
    equal(record["runtime"]["source_sha256"], bundle["package"], f"{label} physical package")
    equal(record["precision"], "float64", f"{label} precision")
    require(record["runtime"]["x64"], f"{label} runtime x64")


def match_scripts(left, right, label, required=()):
    shared = set(left) & set(right)
    require(set(required) <= shared and shared, f"missing common scripts: {label}")
    for name in sorted(shared):
        equal(left[name], right[name], f"{label} source hash {name}")
    return sorted(shared)


def check_bundle(folder, receipt, manifest):
    actual = read_json(folder / "manifest.json", receipt)
    equal(actual, manifest, f"{folder} manifest")
    check_file(folder / "start.pkl", manifest["start"]["checkpoint_sha256"])
    check_file(folder / "used_run.def", manifest["deck"])
    if manifest["mode"] == "control":
        require("weights" not in manifest and manifest["name"] == "control", "invalid control bundle")
    else:
        require(manifest["mode"] in ("feedback", "direct"), "unknown learned mode")
        check_file(folder / "weights.npz", manifest["weights"])


def clock_array(value, first, count, label):
    require(value.dtype.kind in "iu" and value.shape == (count,), f"malformed {label} clock")
    exact_array(value, first + STEPS_PER_DAY * np.arange(1, count + 1), f"{label} day clocks")


def count_schedule(counts, label):
    require(isinstance(counts, list) and counts, f"empty {label} schedule")
    for n in counts:
        integer(n, label)
    require(
        all(n == DAYS_PER_YEAR for n in counts[:-1]) and 0 < counts[-1] <= DAYS_PER_YEAR,
        f"partial intermediate year: {label}",
    )


def read_weather(folder, record, bundle, verify_forcing_files, compared_days, initial):
    path = check_file(folder / "atmosphere.npz", record["forcing"])
    equal(record["format"], 1, "weather format")
    equal(record["inputs"], {k: bundle[k] for k in ("physics", "deck", "config", "start")}, "weather inputs")
    match_identity(record, bundle, "weather")
    counts = record["counts"]
    count_schedule(counts, "weather")
    n = sum(counts)
    require(n >= compared_days, "forcing ends before comparison")
    years = record["years"]
    equal(len(years), len(counts), "forcing manifest years")
    start = bundle["start"]
    offsets = np.cumsum([0, *counts[:-1]])
    expected_clock = start["initial_clock"] + 1
    for i, (year, days) in enumerate(zip(years, counts, strict=True)):
        equal(year["year"], start["year"] + i, "forcing year")
        equal(year["days"], days, "forcing annual days")
        equal(year["first"], expected_clock, "forcing first half-hour")
        expected_clock += STEPS_PER_DAY * days
        equal(year["last"], expected_clock - 1, "forcing final half-hour")
        equal(set(year["first_forcing"]), set(ATMOSPHERE + STATIC), "first forcing fields")
        finite_float(year["co2"], "annual CO2")
        require(Path(year["forcing_path"]).name == f"cruncep_twodeg_{year['year']}.nc", "forcing file year")
    equal(years[0]["forcing_sha256"], start["forcing_sha256"], "initial forcing hash")
    with np.load(path, allow_pickle=False) as z:
        equal(len(z.files), len(set(z.files)), "unique atmosphere fields")
        equal(set(z.files), set(ATMOSPHERE + STATIC + ("istp", "new_year")), "atmosphere field set")
        istp = z["istp"]
        require(istp.shape == (n, STEPS_PER_DAY) and istp.dtype.kind in "iu", "forcing clock shape")
        exact_array(
            istp.reshape(-1), start["initial_clock"] + np.arange(1, n * STEPS_PER_DAY + 1), "forcing half-hour clocks"
        )
        flags = np.zeros(n, dtype=bool)
        flags[offsets] = True
        require(z["new_year"].dtype == np.bool_, "forcing year flag dtype")
        exact_array(z["new_year"], flags, "forcing year flags")
        for name in ATMOSPHERE + STATIC:
            value = z[name]
            shape = {"salinity": (1,), "tide_height": (1, 584)}.get(name, (n, STEPS_PER_DAY))
            require(
                value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
                f"atmosphere shape or values: {name}",
            )
            if name == "tide_height":
                exact_array(value, initial["site.tide"], "compact site tide forcing")
            for offset, year in zip(offsets, years, strict=True):
                first = np.repeat(value[None], STEPS_PER_DAY, axis=0) if name in STATIC else value[offset]
                equal(array_sha(first), year["first_forcing"][name], f"{year['year']} first forcing {name}")
                if name == "ccanopy":
                    require(np.all(value[offset : offset + year["days"]] == year["co2"]), "CO2 field readback")
        if verify_forcing_files:
            for offset, year in zip(offsets, years, strict=True):
                if offset >= compared_days:
                    break
                check_file(Path(year["forcing_path"]), year["forcing_sha256"])
    return years


def maxima(value):
    return float(np.abs(value).max())


def closure(numeric, initial):
    gpp, npp, _, _, maint, growth, live, co2, death, turnover = numeric.T
    delta = np.diff(np.r_[initial, live])
    return {"npp_gC": maxima(gpp - maint - growth - npp), "live_gC": maxima(delta - co2 + death + turnover - npp)}


def validate_closure(actual, tolerance=ATOL):
    for key, value in actual.items():
        limit = ENERGY_ATOL if key == "energy" else tolerance
        require(value < limit, f"closure failure: {key} = {value} (limit {limit})")


def check_reported(actual, reported, label):
    for key, value in actual.items():
        close(value, finite_float(reported[key], f"{label} {key}"), f"{label} {key}")


def compact_values(fields):
    obs = fields["obs"]
    require(obs.ndim == 2 and obs.shape[1] == len(OBS), "compact observation shape")
    n = len(obs)
    for j, name in enumerate(OBS):
        exact_array(obs[:, j], fields["carbon." + name.lower()], f"duplicate compact observation {name}")
    for name in ("carbon.live_carbon", "carbon.death", "carbon.turnover"):
        require(fields[name].shape == (n,), f"compact carbon shape: {name}")
    # The compact carbon balance has no separate co2_to_bm term.
    return np.column_stack(
        (obs, fields["carbon.live_carbon"], np.zeros(n), fields["carbon.death"], fields["carbon.turnover"])
    )


@dataclass(frozen=True)
class Compact:
    record: dict
    case: dict
    bundle: dict
    years: list
    numeric: np.ndarray
    initial_carbon: float
    arjv: float
    raw_closure: dict


def load_compact(folder, case_folder, compared_days, verify_forcing_files=False):
    record = read_json(folder / "run.json")
    equal(record["format"], 1, "compact run format")
    equal(record["offset"], 0, "compact comparison must start from case checkpoint")
    require("previous" not in record, "compact continuation requires an initial full run")
    n = integer(record["days"], "compact days")
    require(n >= compared_days > 0, "compact run shorter than requested interval")
    origin = record["origin"]
    case = read_json(case_folder / "case.json", origin["case"])
    equal(case["format"], 1, "compact case format")
    bundle = case["bundle"]
    equal(bundle["format"], 1, "bundle format")
    equal(origin["bundle"], bundle, "compact origin bundle")
    match_identity(case, bundle, "compact case")
    match_identity(record, bundle, "compact run")
    match_scripts(record["source"], case["source"], "compact run and case", ("compact_prepare", "compact_driver"))
    case_bundle_path = command_path(case, "--bundle")
    check_bundle(case_bundle_path, case["native_manifest"], bundle)
    check_file(case_folder / "used_run.def", bundle["deck"])
    check_file(command_path(case, "--root") / "configs/orchidee_man_250919.yaml", bundle["config"])
    if bundle["mode"] != "control":
        check_file(case_folder / "weights.npz", bundle["weights"])
    require(origin["mode"] in ("control", bundle["name"]), "invalid compact mode")
    equal(record["contract"]["case"], origin["case"], "compact contract case")
    equal(record["contract"]["mode"], origin["mode"], "compact contract mode")
    equal(record["contract"]["source"], record["source"], "compact contract source")
    equal(origin["initial"], case["initial"], "compact initial receipt")
    initial = npz(case_folder / "initial.npz", case["initial"])
    start = bundle["start"]
    equal(record["initial_clock"], start["initial_clock"], "compact initial clock")
    equal(initial["column.clock"].item(), start["initial_clock"], "compact initial state clock")
    require(initial["params"].shape == (4,), "compact parameter shape")
    exact_array(initial["params"], start["parameter_readback"], "compact initial parameters")
    exact_array(case["checks"]["parameters"], initial["params"], "compact case parameter check")
    equal(case["checks"]["deck_sha256"], bundle["deck"], "compact case deck")
    arjv = float(initial["site.arjv"].item())
    equal(arjv, case["checks"]["arjv"], "compact ARJV")
    multipliers = np.asarray(record["multipliers"])
    require(
        multipliers.shape == (4,) and np.isfinite(multipliers).all() and (multipliers > 0).all(),
        "invalid compact parameter multipliers",
    )
    equal(set(record["contract"]["parameters"]), set(PARAMS), "compact parameter names")
    exact_array(
        [record["contract"]["parameters"][k] for k in PARAMS],
        initial["params"] * multipliers,
        "compact effective parameters",
    )
    equal(origin["weather"], case["weather"], "compact weather receipt")
    weather = read_json(case_folder / "weather/run.json", case["weather"])
    equal(origin["forcing"], weather["forcing"], "compact atmosphere receipt")
    match_scripts(weather["source"], record["source"], "atmosphere and compact run", ("compact_driver", "hybrid_run"))
    years = read_weather(case_folder / "weather", weather, bundle, verify_forcing_files, compared_days, initial)
    require(n <= sum(weather["counts"]), "compact run extends outside atmosphere")

    equal(record["obs"], list(OBS), "compact observation names")
    fields = npz(folder / "daily.npz", record["daily"])
    require(all(value.ndim > 0 and len(value) == n for value in fields.values()), "compact daily record count")
    clock_array(fields["clock"], record["initial_clock"], n, "compact")
    require(
        fields["carbon.valid"].dtype == np.bool_
        and fields["carbon.valid"].shape == (n,)
        and fields["carbon.valid"].all(),
        "invalid compact daily transition",
    )
    equal(record["last_clock"], int(fields["clock"][-1]), "compact last clock")
    final = npz(folder / "final.npz", record["final"])
    equal(final["column.clock"].item(), record["last_clock"], "compact final state clock")
    for name, value in initial.items():
        if name.startswith("column."):
            require(
                name in final and value.shape == final[name].shape and value.dtype == final[name].dtype,
                f"compact final state shape or dtype: {name}",
            )
    require(set(final) == {name for name in initial if name.startswith("column.")}, "compact final state fields")
    numeric = compact_values(fields)
    close(
        float(final["column.plant.carbon"][:12].sum()),
        numeric[-1, FIELDS.index("biomass")],
        "compact final live carbon",
        atol=1e-10,
    )
    initial_carbon = float(initial["column.plant.carbon"][:12].sum())
    raw_closure = closure(numeric, initial_carbon)
    for name in ("soil", "canopy", "evaporation", "energy"):
        value = fields["ledger." + name]
        require(value.shape == (n,), f"compact ledger shape: {name}")
        raw_closure[name] = maxima(value)
    validate_closure(raw_closure)
    check_reported(raw_closure, record["closure"], "compact manifest closure")
    close(float(fields["ledger.heat_min"].min()), record["min_soil_K"], "compact minimum soil temperature")
    expected_year_count = (n + DAYS_PER_YEAR - 1) // DAYS_PER_YEAR
    equal(len(record["annual"]), expected_year_count, "compact manifest annual count")
    for i, annual in enumerate(record["annual"]):
        row = numeric[i * DAYS_PER_YEAR : (i + 1) * DAYS_PER_YEAR]
        equal(annual["year"], start["year"] + i, "compact annual year")
        equal(annual["days"], len(row), "compact annual count")
        equal(annual["zero_gpp"], int((row[:, 0] == 0).sum()), "compact annual exact zero GPP")
        check_reported(
            {k: float(row[:, FIELDS.index(k)].sum()) for k in ("GPP", "NPP", "resp_maint", "resp_growth")},
            annual["sums"],
            "compact annual sums",
        )
        check_reported(
            {k: float(row[-1, FIELDS.index(k)]) for k in ("AGB", "BGB")}, annual["endpoint"], "compact annual endpoint"
        )
        check_reported({k: float(row[:, FIELDS.index(k)].mean()) for k in OBS}, annual["means"], "compact annual means")
    return Compact(record, case, bundle, years, numeric, initial_carbon, arjv, raw_closure)


@dataclass(frozen=True)
class NativeYear:
    root: Path
    folder: Path
    record: dict
    root_record: dict
    count: int


def select_years(roots, year, days):
    """Use a unique adequate receipt for each required year, in root order."""
    require(days > 0 and roots and len(set(p.resolve() for p in roots)) == len(roots), "invalid native roots or days")
    receipts = [(root, read_json(root / "run.json")) for root in roots]
    selected, ignored = [], []
    position = 0
    while days:
        needed = min(days, DAYS_PER_YEAR)
        candidates = []
        for i, (root, run) in enumerate(receipts):
            path = root / str(year) / "year.json"
            expected = run["years"].get(str(year))
            if expected is None:
                continue
            rec = read_json(path, expected)
            equal(rec["year"], year, f"native year directory {path}")
            count = integer(rec["days"], f"native annual days {path}")
            require(0 < count <= DAYS_PER_YEAR, f"malformed annual length: {path}")
            if count < needed:
                ignored.append(
                    {
                        "path": str(path.parent),
                        "year": year,
                        "days": count,
                        "required_days": needed,
                        "reason": "shorter than requested annual interval",
                    }
                )
            else:
                candidates.append((i, NativeYear(root, path.parent, rec, run, needed)))
        require(
            len(candidates) == 1,
            f"expected one native year with at least {needed} days in {year}; found {len(candidates)}",
        )
        i, candidate = candidates[0]
        require(i >= position, f"native year {year} violates ordered root sequence")
        position = i
        selected.append(candidate)
        days -= needed
        year += 1
    return selected, ignored


def read_ledger(folder, record):
    path = check_file(folder / "days.jsonl", record["daily_sha256"])
    count = integer(record["days"], "native record count")
    rows = []
    with path.open(encoding="utf8") as stream:
        for i, line in enumerate(stream, 1):
            item = decode(line)
            equal(set(item), set(FIELDS + ("day", "clock")), f"native record fields {path}:{i}")
            equal(integer(item["day"], "native day"), i, f"day numbering {path}")
            equal(
                integer(item["clock"], "native clock"),
                record["initial_clock"] + i * STEPS_PER_DAY,
                f"day clock {path}:{i}",
            )
            rows.append([finite_float(item[key], key) for key in FIELDS])
    equal(len(rows), count, f"native ledger count {path}")
    return np.asarray(rows, dtype=np.float64)


def check_native_root(run, compact):
    bundle = run["manifest"]
    contract = run["contract"]
    match_identity(run, bundle, "native run")
    equal(contract["physics"], bundle["physics"], "native contract physics")
    for key in ("format", "site_code", "start", "package", "physics", "deck", "config"):
        equal(bundle[key], compact.bundle[key], f"native and compact bundle {key}")
    equal(bundle["name"], compact.record["origin"]["mode"], "actual forward model mode")
    if bundle["name"] == "control":
        equal(bundle["mode"], "control", "native actual control")
    else:
        equal(bundle, compact.bundle, "learned bundle, seed and weights")
        equal(contract["bundle"], compact.case["native_manifest"], "learned native manifest identity")
    check_bundle(command_path(run, "--bundle"), contract["bundle"], bundle)
    check_file(command_path(run, "--root") / "configs/orchidee_man_250919.yaml", bundle["config"])
    compact_scales = compact.record["multipliers"]
    exact_array([contract["vcmax_scale"], 1.0, 1.0, 1.0], compact_scales, "native and compact parameter multipliers")
    shared = match_scripts(
        contract["scripts"],
        compact.record["source"],
        "native and compact run",
        ("hybrid_run", "coupled_horizon", "delivery_capture"),
    )
    return shared


def load_native(selected, compact):
    previous = None
    previous_carbon = compact.initial_carbon
    data, provenance = [], []
    shared = None
    native_contract = selected[0].root_record["contract"]
    admitted_roots = set()
    max_initial_gap = 0.0
    for entry, met in zip(selected, compact.years, strict=False):
        record, run = entry.record, entry.root_record
        if entry.root not in admitted_roots:
            equal(run["contract"], native_contract, "native continuation root contract")
            shared = check_native_root(run, compact)
            admitted_roots.add(entry.root)
        equal(record["contract"], native_contract, "native annual contract")
        equal(record["year"], met["year"], "native and compact forcing year")
        for key in ("forcing_sha256", "co2", "first_forcing"):
            equal(record[key], met[key], f"{record['year']} source forcing {key}")
        equal(Path(record["forcing_path"]).name, Path(met["forcing_path"]).name, "native and compact forcing file")
        expected_clock = met["first"] - 1
        equal(integer(record["initial_clock"], "initial_clock"), expected_clock, "native initial clock")
        equal(
            integer(record["last_clock"], "last_clock"),
            expected_clock + STEPS_PER_DAY * record["days"],
            "native annual last clock",
        )
        if previous is None:
            equal(record["previous_sha256"], compact.bundle["start"]["checkpoint_sha256"], "native initial checkpoint")
        else:
            equal(record["previous_sha256"], previous["restart_sha256"], "native continuation restart hash")
            equal(record["start_state"], previous["last_state"], "native continuation state digest")
            equal(record["initial_clock"], previous["last_clock"], "native continuation clock")
        initial = finite_float(record["previous_carbon"], "native previous carbon")
        max_initial_gap = max(max_initial_gap, abs(initial - previous_carbon))
        close(initial, previous_carbon, "native initial or continuation live stock")
        check_file(entry.folder / "final.pkl", record["restart_sha256"])
        check_file(entry.folder / "used_run.def", record["deck_sha256"])
        if native_contract["vcmax_scale"] == 1:
            equal(record["deck_sha256"], compact.bundle["deck"], "native unscaled deck")
        exact_array(
            record["parameters"],
            [compact.record["contract"]["parameters"][k] for k in PARAMS],
            "native and compact effective parameters",
        )
        equal(record["arjv"], compact.arjv, "native and compact ARJV")
        full = read_ledger(entry.folder, record)
        gaps = closure(full, initial)
        validate_closure(gaps)
        check_reported(gaps, record["closure"], "native manifest closure")
        check_reported(
            {k: float(full[:, FIELDS.index(k)].sum()) for k in ("GPP", "NPP", "resp_maint", "resp_growth")},
            record["sums"],
            "native manifest sums",
        )
        check_reported(
            {k: float(full[-1, FIELDS.index(k)]) for k in ("AGB", "BGB", "biomass")},
            record["endpoint"],
            "native manifest endpoint",
        )
        equal(int((full[:, 0] == 0).sum()), record["gpp_zeros"], "native manifest exact zero GPP")
        data.append(full[: entry.count])
        provenance.append(
            {
                "year": record["year"],
                "path": str(entry.folder),
                "compared_days": entry.count,
                "recorded_days": len(full),
                "initial_clock": record["initial_clock"],
                "last_compared_clock": record["initial_clock"] + STEPS_PER_DAY * entry.count,
                "year_sha256": run["years"][str(record["year"])],
                "daily_sha256": record["daily_sha256"],
                "previous_sha256": record["previous_sha256"],
                "restart_sha256": record["restart_sha256"],
                "start_state": record["start_state"],
                "last_state": record["last_state"],
                "forcing_sha256": record["forcing_sha256"],
                "co2": record["co2"],
                "first_forcing": record["first_forcing"],
                "native_record_closure": gaps,
            }
        )
        previous, previous_carbon = record, float(full[-1, FIELDS.index("biomass")])
    return np.concatenate(data), provenance, shared, max_initial_gap


def where(index, start_year, start_clock):
    return {
        "index": int(index) + 1,
        "year": start_year + int(index) // DAYS_PER_YEAR,
        "day": int(index) % DAYS_PER_YEAR + 1,
        "clock": start_clock + (int(index) + 1) * STEPS_PER_DAY,
    }


def discrepancy(mask, compact, native, start_year, start_clock, offset=0):
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return None
    i = rows[0]
    cols = np.flatnonzero(mask[i])
    return {
        **where(i + offset, start_year, start_clock),
        "fields": {
            FIELDS[j]: {
                "compact": float(compact[i, j]),
                "native": float(native[i, j]),
                "delta": float(compact[i, j] - native[i, j]),
            }
            for j in cols
        },
    }


def compare(compact, native, start_year, start_clock, offset=0):
    require(compact.shape == native.shape and compact.ndim == 2 and compact.shape[1] == len(FIELDS), "comparison shape")
    d = compact - native
    zero_a, zero_b = compact[:, 0] == 0, native[:, 0] == 0
    zero_diff = np.flatnonzero(zero_a != zero_b)
    result = {}
    for j, name in enumerate(FIELDS):
        delta = d[:, j]
        largest = int(np.argmax(abs(delta)))
        p = where(largest + offset, start_year, start_clock)
        result[name] = {
            "max_abs": float(abs(delta[largest])),
            "max_abs_at": p,
            "mean_delta": float(delta.mean()),
            "mae": float(np.abs(delta).mean()),
            "rmse": float(np.sqrt(np.mean(delta**2))),
            "exact_unequal_days": int((delta != 0).sum()),
            "above_atol_days": int((abs(delta) > ATOL).sum()),
            "compact_endpoint": float(compact[-1, j]),
            "native_endpoint": float(native[-1, j]),
            "endpoint_delta": float(delta[-1]),
        }
        if name in FLUXES:
            result[name].update(
                compact_sum=float(compact[:, j].sum()),
                native_sum=float(native[:, j].sum()),
                sum_delta=float(delta.sum()),
            )

    def first(mask):
        return discrepancy(mask, compact, native, start_year, start_clock, offset)

    return {
        "fields": result,
        "days": len(d),
        "atol": ATOL,
        "rtol": 0.0,
        "all_within_atol": bool(np.all(abs(d) <= ATOL)),
        "first_exact_difference": first(d != 0),
        "first_above_atol": first(abs(d) > ATOL),
        "zero_gpp": {
            "compact": int(zero_a.sum()),
            "native": int(zero_b.sum()),
            "disagreement_days": [where(i + offset, start_year, start_clock) for i in zero_diff],
        },
        "pass": bool(np.all(abs(d) <= ATOL) and not len(zero_diff)),
    }


def audit(compact_folder, case_folder, native_roots, days, output, verify_forcing_files=False):
    require(not output.exists(), f"audit output already exists: {output}")
    compact = load_compact(compact_folder, case_folder, days, verify_forcing_files)
    start = compact.bundle["start"]
    selected, ignored = select_years(native_roots, start["year"], days)
    native, provenance, shared, initial_gap = load_native(selected, compact)
    actual = compact.numeric[:days]
    comparison = compare(actual, native, start["year"], start["initial_clock"])
    compact_closure = closure(actual, compact.initial_carbon)
    native_closure = closure(native, selected[0].record["previous_carbon"])
    validate_closure(compact_closure)
    validate_closure(native_closure)
    annual = []
    offset = 0
    for entry in selected:
        end = offset + entry.count
        annual.append(
            {
                "year": entry.record["year"],
                **compare(actual[offset:end], native[offset:end], start["year"], start["initial_clock"], offset),
            }
        )
        offset = end
    report = {
        "format": 1,
        "site": compact.bundle["site_code"],
        "mode": compact.record["origin"]["mode"],
        "compact": str(compact_folder),
        "case": str(case_folder),
        "native_roots": [str(p) for p in native_roots],
        "native_years": provenance,
        "ignored_native_years": ignored,
        "physical_tree": compact.bundle["physics"],
        "physical_package": compact.bundle["package"],
        "compact_case_sha256": compact.record["origin"]["case"],
        "compact_daily_sha256": compact.record["daily"],
        "compact_final_sha256": compact.record["final"],
        "compact_source": compact.record["source"],
        "native_contract": selected[0].root_record["contract"],
        "shared_source_scripts": shared,
        "checkpoint_sha256": start["checkpoint_sha256"],
        "compact_case_weights_sha256": compact.bundle.get("weights"),
        "active_weights_sha256": compact.bundle.get("weights")
        if compact.record["origin"]["mode"] != "control"
        else None,
        "effective_parameters": compact.record["contract"]["parameters"],
        "arjv": compact.arjv,
        "weather_sha256": compact.record["origin"]["forcing"],
        "original_forcing_files_rehashed": verify_forcing_files,
        "compact_recorded_days": compact.record["days"],
        "full_compact_record_closure": compact.raw_closure,
        "compared_compact_closure": compact_closure,
        "compared_native_closure": native_closure,
        "native_initial_or_handoff_carbon_max_gap": initial_gap,
        "overall": comparison,
        "annual": annual,
        "audit_source_sha256": sha(Path(__file__)),
        "command": sys.argv,
        "python": sys.executable,
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "comparison.npz",
        fields=np.asarray(FIELDS),
        clock=start["initial_clock"] + STEPS_PER_DAY * np.arange(1, days + 1),
        compact=actual,
        native=native,
    )
    report["comparison_sha256"] = sha(output / "comparison.npz")
    (output / "audit.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compact", "case", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native", type=Path, nargs="+", required=True, help="native run roots in chronological order")
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--cpu", type=int, default=18)
    parser.add_argument(
        "--verify-forcing-files", action="store_true", help="re-read and hash original annual DIM2 files"
    )
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    try:
        report = audit(args.compact, args.case, args.native, args.days, args.output, args.verify_forcing_files)
    except (AuditError, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(2, f"audit input rejected: {exc}\n")
    overall = report["overall"]
    print(
        json.dumps(
            {
                "site": report["site"],
                "mode": report["mode"],
                "days": overall["days"],
                "pass": overall["pass"],
                "first_above_atol": overall["first_above_atol"],
                "zero_gpp_disagreement_count": len(overall["zero_gpp"]["disagreement_days"]),
                "max_abs": {key: v["max_abs"] for key, v in overall["fields"].items()},
            },
            indent=2,
        )
    )
    return 0 if overall["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
