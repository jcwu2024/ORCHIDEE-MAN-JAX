"""Read pinned diagnostic arrays, without running the model or loading Hybrid targets.

The 669-site tables already isolate roles. Never look up any individual
independent run, even for a row supplied as a physical boundary example.
"""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

TREE = "6219279e75803ed1d36847771e56e18689a55001"
THERMAL = "c4bfa997000c9dd5209104a559ea7835a621f92ad0dee144cd29a3d91b6bbfdf"
SCAN = "41650903fe013555b6e177473df74ae8190f1ccab835c11f5ce275b48b16c0bb"
U = Path("20261226-unified")
A = Path("20261227-atlas-recovery")
F = Path("20261228-compact-669/review/final")
COLD = "249.0-115.0"
BOUNDARY = U / "boundary-249.0-113.0-vcmax25_plus-01"
SNOW = {
    "319.0-057.0": "8c219f13b688b51c843595a39c09d0428460e53e9dc77eada9de7256cc15efcb",
    "329.0-053.0": "f185d1b719df55f88ddc056338f4b2f98c9f0540376ebae15ca72de5a3ff1ccd",
}
PAIRED = (
    "temperature bare_temperature frozen liquid moisture roots us growth gpp humrel qsurf "
    "pcapa_en soilflx soilcap surface stempdiag shumdiag"
).split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Records:
    def __init__(self, folder):
        self.folder = folder
        self.pins = {}

    def read(self, file, digest):
        raw = (self.folder / file).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, str(file))
        self.pins[file.as_posix()] = digest
        return raw

    def table(self, file, digest):
        return list(csv.DictReader(self.read(file, digest).decode("utf-8-sig").splitlines(), delimiter="\t"))

    def packet(self, file, digest):
        with np.load(io.BytesIO(self.read(file, digest)), allow_pickle=False) as z:
            data = dict(z)
        require(all(np.isfinite(x).all() for x in data.values()), str(file))
        return data

    def run(self, folder, digest):
        require(json.loads((self.folder / folder / "complete.json").read_bytes())["report"] == digest, str(folder))
        j = json.loads(self.read(folder / "run.json", digest))
        require(j["physics"] == TREE and not j["training_ready"], str(folder))
        return j


def equal_bytes(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def compare(complete, compact, fields, prior):
    """Re-evaluate the original pointwise rule without pooling unlike fields."""
    answer = {}
    for name in fields:
        a, b = complete[name], compact[name]
        require(a.shape == b.shape and a.dtype == b.dtype == np.float64, name)
        require(np.isfinite(a).all() and np.isfinite(b).all(), name)
        delta = np.abs(a - b)
        ratio = delta / (1e-8 + 1e-10 * np.abs(a))
        answer[name] = dict(n=a.size, peak=float(delta.max()), scaled=float(ratio.max()), over=int((ratio > 1).sum()))
        require(answer[name]["peak"] == prior["absolute"][name], name)
    require(sum(v["n"] for v in answer.values()) == prior["samples"], "state count")
    require(sum(v["over"] for v in answer.values()) == prior["beyond"] == 0, "window mismatch")
    return answer


def days(full, compact, expected):
    require(full.shape == compact.shape == (expected, 10), "ten columns")
    require(np.isfinite(full).all() and np.isfinite(compact).all(), "non-finite daily")
    delta = abs(compact - full)
    require(not (delta > 1e-8).any() and np.array_equal(full[:, 0] == 0, compact[:, 0] == 0), "daily mismatch")
    return dict(days=expected, peak=float(delta.max()), min_gpp=float(compact[:, 0].min()))


def handoff(x):
    k = x["clock"]
    require(k.ndim == 1 and len(k) > 1 and (np.diff(k) == 1).all(), "handoff clocks")
    for key in ("humrel", "qsurf"):
        require(x[key].shape == x["exit_" + key].shape == k.shape, key + " count")
        require(equal_bytes(x["exit_" + key][:-1], x[key][1:]), key + " lag")
    return len(x["clock"]) - 1


def event(k, mask):
    at = k[mask]
    return dict(n=len(at), first=int(at[0]) if len(at) else None, last=int(at[-1]) if len(at) else None)


def midnight(data):
    """Read a real icy day-end. The separate annual-call probe was artificial."""
    home = Path("20261226-freeze-labels/midnight-01")
    j = data.run(home, "4ce0538d33c564169a7c48b6419efc311917464bb195e7552afaa3c6009f6991")
    require(j["site"] == "249.0-113.0" and j["sources"]["transition.py"] == THERMAL, "origin")
    z = data.packet(home / "midnight.npz", j["files"]["midnight"])
    gap = z["column.fast.soil.soil.mc"] - z["liquid"]
    require(int(z["column.clock"]) == j["clock"] == 18528 and j["last_clock"] == 18528 + 8 * 48, "midnight")
    require(z["frozen"].max() == j["ice"] > 0 and gap.max() == j["liquid_gap"] > 0, "actual day-end ice")
    require(j["passed"] and j["end_ice"] == 0 and j["delta"]["bits_different"] == 0, "historical split")
    require(not j["isolated_annual_call"]["natural_year_boundary"], "only a day-end")
    return dict(
        commit=j["commit"],
        k=j["clock"],
        soil_K=float(z["column.fast.thermal.ptn"].min()),
        ice=j["ice"],
        liquid_deficit=j["liquid_gap"],
        historical_split=j["delta"],
        end_k=j["last_clock"],
        end_ice=j["end_ice"],
        natural_year_boundary=False,
    )


def annual(data):
    """Historical 1990 +10% VCMAX25 boundary. The original rejection is required."""
    j = data.run(BOUNDARY, "6b669b29845d39f67916f90a5ae8e7e31c514b7dab33b16b8d1b5dafc73b89b5")
    home, pin = j["response_run"]
    parent = data.run(U / home, pin)
    require(parent["selected"] == "full_jax" and not parent["trajectory_passed"] and not j["admitted"], "selection")
    require(parent["events"] == [j["rejection"]] and j["rejection"]["reason"] == "icy_year_boundary", "prior event")
    require(j["sources"]["transition.py"] == THERMAL and j["sources"]["phase_scan.py"] != SCAN, "historical scope")
    endpoints = json.loads(
        data.read(U / "native-boundary-249.json", "d9f47ef98de67884632e81bdbbdb936b29b3b1278dd04909665675c325ef94f4")
    )
    require(endpoints["physics"] == TREE and endpoints["site"] == j["site"] == "249.0-113.0", "arm")
    arms = endpoints["annual"]
    plus = arms["vcmax25_plus"]
    require(j["arm"] == "vcmax25_plus" and j["first_clock"] == 508081 and j["last_clock"] == 525648, "scope")
    for year, clock in (("1990", 525600), ("1991", 525648)):
        ref = j["december" if year == "1990" else "january"]
        require(plus[year]["min_K"] == ref["minimum_K"] and ref["max_ice"] == 0, "native endpoints")
        require(ref["fields"]["beyond"] == ref["profile"]["beyond"] == 0, "recorded state check")
        for name, factor in (("base", 1.0), ("vcmax25_minus", 0.9), ("vcmax25_plus", 1.1)):
            s = arms[name][year]
            require(s["parameter"] == 55.9375 * factor and s["ARJV"] == j["arjv"], "arm parameters")
        rows = [s[year] for s in arms.values()]
        require(len({s["forcing"] for s in rows}) == 1 and len(rows) == 3, "forcing by arm")
        for s in rows:
            require(
                s["clock"] == clock and s["snow"] == s["max_ice"] == 0 and min(map(min, s["thermal"])) == s["min_K"],
                "year-end profile",
            )
    z = {k: data.packet(BOUNDARY / (k + ".npz"), h) for k, h in j["files"].items()}
    native, trial = z["native"], z["compact"]
    end, next_day = z["diagnostic-dec"], z["diagnostic-jan"]
    k = native["clock"]
    require(np.array_equal(k, np.arange(525601, 525649)) and not native["snowdz"].any(), "clock or snow")
    require(
        len(trial) == 16
        and set(trial) == set(j["steps"]["absolute"])
        and all(a.shape[0] == 48 for a in trial.values()),
        "observed fields",
    )
    require(j["steps"]["first"] == k[0] and j["steps"]["last"] == k[-1], "observation phase")
    require(not end["frozen"].any() and not next_day["frozen"].any(), "edge ice")
    end_k = float(end["column.fast.thermal.ptn"].min())
    require(
        273.15 < end_k <= 274.15
        and j["rejection"]["details"]["minimum_K"] == end_k
        and j["rejection"]["details"]["max_ice"] == 0,
        "band-only exit",
    )
    for snapshot, clock in ((end, 525600), (next_day, 525648)):
        require(int(snapshot["column.clock"]) == clock, "clock")
        require(equal_bytes(snapshot["liquid"], snapshot["column.fast.soil.soil.mc"]), "edge liquid")
    for key in ("humrel", "qsurf"):
        require(equal_bytes(end["column.fast." + key], np.asarray(trial[key][0])), key + " boundary")
    for series in (native, trial):
        require(k[series["temperature"].min(1) <= 274.15].tolist() == [525603, 525604], "thermal clocks")
        require(k[series["frozen"].max(1) > 0].tolist() == [525605], "ice clock")
        require(k[(series["mc"] > series["liquid"]).any(1)].tolist() == [525605], "liquid clock")
    require(j["compact"]["control"]["bits_different"] == j["compact"]["end"]["bits_different"] == 0, "restart")
    require(j["plain"]["day1"]["identical"] and j["observe"]["day1"]["identical"], "observation")
    ref = data.packet(U / home / "selected.npz", parent["selection"])["days"]
    require(parent["selection"] == j["selected_parent"] and ref.shape == (18250, 10), "native days")
    root = "column.fast.soil.soil.roots"
    return dict(
        commit=j["commit"],
        selected=parent["selected"],
        parameters=j["parameters"],
        native={a: {y: [s["parameter"], s["min_K"]] for y, s in row.items()} for a, row in arms.items()},
        rejection=j["rejection"],
        december_K=end_k,
        december_ice=float(end["frozen"].max()),
        recorded_state_scaled={
            m: {k: j[m][k]["max_scaled"] for k in ("fields", "profile")} for m in ("december", "january")
        },
        scope="own states, 1990 and the first day of 1991 only, not a common-state test or an admitted trajectory",
        prev_humrel=float(end["column.fast.humrel"]),
        next_humrel=float(trial["humrel"][0]),
        roots_before=int((end[root] > 0).sum()),
        roots_after_one_step=int((trial["roots"][0] > 0).sum()),
        control_bits=[j["compact"][key]["bits_different"] for key in ("control", "end")],
        daily=days(ref[29 * 365 : 30 * 365 + 1], z["days"]["days"], 366),
        fields=compare(native, trial, trial, j["steps"]),
        native_lag_pairs=handoff(native),
        january=[
            dict(
                k=int(clock),
                soil_K=float(trial["temperature"][i].min()),
                ice=float(trial["frozen"][i].max()),
                liquid_deficit=float((trial["mc"][i] - trial["liquid"][i]).max()),
                supply=float(trial["humrel"][i]),
            )
            for i, clock in enumerate(k[:6])
        ],
    )


def cold_edges(data):
    archive = A / "edge-01"
    pin = "b4709a00016fe4a9137595c77b007a68b20068053d1a159c4793140ba025e6ad"
    j = data.run(archive, pin)
    require(j["sources"]["phase_scan.py"] == SCAN and j["sources"]["transition.py"] == THERMAL, "edge source")
    h = A / "edge_native-01"
    ref = data.run(h, "f7639f28312fb52a37aee69908934dd55add760da7f86385f41a36bd36800bd0")
    require(ref["window"] == [archive.name, pin] and not ref["delta"]["bits_different"], "native control")
    native = data.packet(h / "window.npz", ref["observed"])
    report = {}
    for site, item in j["sites"].items():
        z = data.packet(archive / (site + ".npz"), item["observations"])
        k = z["clock"]
        require(not item["control"]["bits_different"] and k[-1] == item["clock"] and (np.diff(k) == 1).all(), site)
        for key in ("temperature", "bare_temperature"):
            require(z[key][:-1].min() > 273.15 >= z[key][-1, 0] == item["pft14_K"], "first thermal layer")
        ice = float(z["frozen"][-1].max())
        gap = float((z["moisture"][-1] - z["liquid"][-1]).max())
        require(ice == item["frozen_now"] and (gap > 0) == (ice > 0), "liquid readback")
        report[site] = dict(
            k=int(k[-1]),
            soil_K=item["pft14_K"],
            air_K=item["air_K"],
            thermal_fraction=float(z["thermal_ice"][-1, 0]),
            hydro_ice=ice,
            liquid_deficit=gap,
        )
        if site == COLD:
            for key in ("clock", "temp_air"):
                require(equal_bytes(z[key], native[key]), key)
            report[site].update(
                fields=compare(native, z, PAIRED, ref["state"]),
                native_K=float(native["temperature"][-1, 0]),
                daily=days(native["days"], z["days"], 385),
            )
    require(len(report) == 10 and sum(row["hydro_ice"] > 0 for row in report.values()) == 6, "edge coverage")
    return report


def snow(data):
    report = {}
    for site, pin in SNOW.items():
        home = A / ("snow-" + site + "-01")
        j = data.run(home, pin)
        require(j["site"] == site and not j["delta"]["bits_different"], "snow observation")
        require(j["plain"]["digests"] == j["observed"]["digests"], "end state")
        data.read(home / "used_run.def", j["checks"]["deck_sha256"])
        z = data.packet(home / "trace.npz", j["trace"])
        k = z["clock"]
        require(np.array_equal(k, np.arange(j["start"], j["stop"] + 1)) and k.size == 144, "snow clock")
        depth = z["exit_snowdz"].sum(1)
        mass = (z["exit_snowdz"] * z["density"]).sum(1)
        mass_gap = float(abs(mass - z["snow"]).max())
        require(equal_bytes(z["exit_snowdz"], z["snowdz"]) and mass_gap < 1e-14, "layer/storage")
        require(
            np.array_equal(z["tile_mc"][:, :, 3], z["moisture"])
            and np.array_equal(z["tile_liquid"][:, :, 3], z["liquid"]),
            "tile 4",
        )
        events = dict(
            cold_air=z["temp_air"] <= 273.15,
            soil_zero=z["temperature"].min(1) <= 273.15,
            hydro_ice=z["frozen"].max(1) > 0,
            water_gap=(z["moisture"] > z["liquid"]).any(1),
            snowfall=z["precip_snow"] > 0,
            layer=depth > 0,
            melt=z["melt"] > 0,
        )
        report[site] = dict(
            commit=j["commit"],
            air_min_K=float(z["temp_air"].min()),
            soil_min_K=float(z["temperature"].min()),
            layer_max_mm=float(depth.max() * 1000),
            stock_max=float(mass.max()),
            mass_gap=mass_gap,
            incoming=float(z["precip_snow"].sum()),
            melt=float(z["melt"].sum()),
            measured_budget=None,
            supply_lag_pairs=handoff(z),
            events={name: event(k, mask) for name, mask in events.items()},
        )
        if site != "319.0-057.0":
            continue
        review = data.run(A / "snow_review-02", "123ec4243d3a5c90e9836ec65d9074fd901fd662d18903a47f1fc2791ca64c7b")
        failed, rejected = review["rejected"]
        require(failed == "snow_budget-319.0-057.0-01" and not review["usable_for_restart"], "diagnostic only")
        probe = json.loads(data.read(A / failed / "failure.json", rejected))
        require(
            "ValueError: changed snow experiment" in probe["error"]
            and not (data.folder / A / failed / "complete.json").exists(),
            "preserve original failure",
        )
        require(
            review["reference"] == [home.name, pin] and review["cold"][0]["state"] == review["cold"][1]["state"],
            "prior independent audit",
        )
        x = data.packet(A / failed / "trace.npz", probe["trace"])
        require(all(equal_bytes(z[name], x[name]) for name in z), "instrumentation")
        require(equal_bytes(x["old_snow"][1:], x["snow"][:-1]) and x["old_snow"][0] == x["snow"][-1] == 0, "snow carry")
        require(
            (x["vegetated"] == 1).all()
            and not x["nonveg"].any()
            and not x["extra_melt"].any()
            and np.array_equal(x["melt"], x["total_melt"]),
            "specific snow balance scope",
        )
        residual = x["precip_snow"] - x["melt"] - (x["snow"] - x["old_snow"]) - x["vevapsno"]
        require(abs(residual.sum()) < 1e-14 and abs(residual).max() < 1e-14, "snow continuity")
        require(residual.sum() == review["balance"]["residual"], "budget identity")
        soil_sink = float(x["soil_sink"].sum())
        rain_at_snow = float(x["rain"][depth > 0].sum())
        require(
            soil_sink == review["balance"]["soil_sink"] and rain_at_snow == review["balance"]["rain_at_snow"],
            "separate terms",
        )
        report[site]["measured_budget"] = dict(
            soil_sink=soil_sink,
            rain_at_snow=rain_at_snow,
            storage_delta=0,
            sublimation=float(x["vevapsno"].sum()),
            residual=float(residual.sum()),
            peak=float(abs(residual).max()),
            unchanged=sum(r.size for r in z.values()),
            restart=False,
        )
    return report


def water(data):
    j = data.run(
        Path("20261228-teacher-readiness/soil_terms-01"),
        "f453790962ab52cc7eac03c3119ababdae151c1b0d82b473077cfb012463fbda",
    )
    report = {}
    for site, series in j["sites"].items():
        require(all(not c["bits_different"] for c in series["control"].values()), "water control")
        history = series["through_failure"]
        for i in range(1, series["step"] + 1):
            row = history[str(i)]
            q = (row["a"] * row["bottom_after"] + row["b"]) / 48
            require(abs(q - row["implicit_drain"]) < 1e-19, "bottom flux")
            require((i == series["step"]) == (q < 0) == row["rejected"], "first excess")
            require((abs(row["ledger"]) >= 1e-8) == row["rejected"], "observed threshold")
        require(row["used"] > row["bottom_zero"] > row["bottom_after"] > row["mcr"], "water interval")
        require(row["drain"] == row["runoff"] == 0 and row["ledger"] >= 1e-8, "unbalanced")
        require(abs(row["ledger"] + q) < 8e-15, "residual attribution")
        report[site] = dict(
            clock=series["clock"],
            prior_steps=i - 1,
            implicit_mm=q,
            residual_mm=row["ledger"],
            mcr=row["mcr"],
            flux_zero=row["bottom_zero"],
            bottom_after=row["bottom_after"],
            residual_plus_implicit_mm=row["ledger"] + q,
            layer_bin=row["layer_bin"],
        )
    return report


def margins(completed):
    """Descriptive distances to existing checks, never air-temperature perturbation budgets."""

    def values(name):
        x = np.array([float(r[name]) for r in completed])
        require(np.isfinite(x).all(), name)
        return x

    t, w = values("min_soil_K"), values("max_soil")
    heat, hydro, surface = (values(key) > 0 for key in ("thermal_steps", "hydro_steps", "surface_steps"))
    require((t > 273.15).all() and ((w >= 0) & (w < 1e-8)).all(), "retained thresholds")
    require(np.array_equal(t <= 274.15, heat), "thermal mask")
    return dict(
        n=len(completed),
        thermal=int(heat.sum()),
        hydro=int(hydro.sum()),
        both=int((heat & hydro).sum()),
        surface=int(surface.sum()),
        soil_within_0p05_K=int((t <= 273.20).sum()),
        soil_within_0p5_K=int((t <= 273.65).sum()),
        peak_soil_residual=float(w.max()),
        water_above_half_limit=int((w > 5e-9).sum()),
        negative_daily_gpp=int((values("neg") > 0).sum()),
    )


def population(data, edge, measured_snow, failed_water):
    rows = data.table(F / "stations-669.tsv", "f2e6fada8d8416e14a139803542664a55e0c7a2edf611256c408ee6b6d0976a0")
    ctx = data.table(F / "exit-context.tsv", "5fc56d15480d27ef6be71d0f3d7dee62abb775cee0038aab90bb42446f150340")
    stations = {r["site"]: r for r in rows}
    missing = {s for s, r in stations.items() if r["status"] != "completed"}
    require(len(rows) == len(stations) == 669 and len(missing) == len(ctx) == 95, "population")
    require(missing == {r["site"] for r in ctx}, "boundary list")
    require(all(not r["full_source"] and not r["reader_evidence"] for r in rows if r["role"] == "test"), "isolation")
    require(
        stations["249.0-113.0"]["role"] == "train" and stations["249.0-113.0"]["simultaneous_strict"] == "True",
        "base only",
    )
    plant = data.run(A / "plant-01", "1ed07e837f4c8e64b2f02853be1d07da9173dc72142d6b63afbe3e05b902d12b")
    leaf = {s: r for s, r in plant["sites"].items() if r["failed_predicates"] == ["next_leaf"]}
    require(
        len(leaf) == 8
        and all(
            stations[s]["role"] == "train" and s in missing
            for s in set(leaf) | set(edge) | set(measured_snow) | set(failed_water)
        ),
        "non-training trace",
    )
    prior_leaf = leaf["221.0-107.0"]
    require(
        prior_leaf["old_exit"] == prior_leaf["signed_exit"] and not prior_leaf["signed_valid"],
        "preserve prior rejection",
    )
    require(
        prior_leaf["full_before_reserve"] < 0 and prior_leaf["all_credit"][0] == 0 and prior_leaf["reserve_credit"] > 0,
        "negative reserve only",
    )
    out, stocks, increments = [], [], []
    for c in ctx:
        s = c["site"]
        r = stations[s]
        reason = r["first_reason"]
        require(reason == c["reason"] and r["role"] == c["role"], s)
        lo, hi = int(r["from_k"]), int(r["to_k"])
        first = ((int(c["year"]) - 1961) * 365 + int(c["day"]) - 1) * 48 + 1
        require(
            first <= lo <= hi <= first + 47 and (lo, hi) == (int(c["first_possible"]), int(c["last_possible"])), "clock"
        )
        require(c["action"] in ("full_fallback", "isolate"), "scope")
        if c["action"] == "full_fallback":
            require(r["role"] != "test" and r["full_fields"] == "10", "fallback provenance")
        window = None
        if reason in ("first_air", "first_snow"):
            require(int(r["first_snow"]) > 0 and r["status"] == "forcing_excluded", "not a measured snow layer")
            gap = "forcing_and_missing_snow_state"
            if s in measured_snow:
                window = "full_JAX_3d_snow"
        elif reason == "soil_at_or_below_zero":
            require(float(r["stop_value"]) <= 273.15 and hi - lo == 47, "cold evidence")
            require(int(c["years_positive"]) > 0, "later annual context")
            gap = "thermal_scope_not_deep_freeze_proof"
            if s in edge:
                require(lo <= edge[s]["k"] <= hi, "historical window")
                window = "historical_pair_to_exit" if s == COLD else "historical_compact_to_exit"
        elif reason == "leaf_floor":
            require(
                float(r["leaf_before"]) > 1e-8 >= float(r["leaf_after"]) > 0
                and float(r["stop_gpp"]) == 0
                and hi == lo == first + 47,
                "leaf event",
            )
            if s in leaf:
                require(leaf[s]["entry"][0] > 1e-8 >= leaf[s]["old_exit"][0] > 0 and leaf[s]["gpp"] == 0, s)
                window = "prior_day_carbon_probe"
            require(c["all_later_means_zero"] == "True" and int(c["years_positive"]) == 0, "later annual context")
            stocks.append([float(c["paper_end_AGB"]), float(c["paper_end_BGB"])])
            increments.append([float(c["paper_increment_AGB"]), float(c["paper_increment_BGB"])])
            gap = "positive_leaf_depletion_and_later_state"
        else:
            require(
                reason == "soil_balance"
                and float(r["stop_value"]) >= 1e-8
                and c["usda"] == "1"
                and lo <= failed_water[s]["clock"] <= hi,
                "water ledger",
            )
            gap, window = "conservation_stop", "prior_same_day_bottom_flux"
        out.append(
            dict(
                site=s,
                role=r["role"],
                stage=r["status"],
                reason=reason,
                gap=gap,
                year=c["year"],
                day=c["day"],
                first_k=lo,
                last_k=hi,
                day_min_or_peak=r["stop_value"],
                first_snow_k=r["first_snow"],
                first_cold_air_k=r["first_air"],
                positive_leaf=r["leaf_after"],
                prior_diagnostic=window,
                independent_daily_only=c["action"] == "full_fallback",
                later_years_with_positive_mean_gpp=c["years_positive"],
                paper_end_AGB=c["paper_end_AGB"],
                paper_end_BGB=c["paper_end_BGB"],
            )
        )
    counts = Counter(r["reason"] for r in out)
    require(
        counts == dict(first_air=5, first_snow=41, soil_at_or_below_zero=20, leaf_floor=26, soil_balance=3),
        "original gates",
    )
    require(np.min(stocks) > 0 and np.max(increments) < 0, "paper endpoint context")
    require(sum(r["independent_daily_only"] for r in out) == 6, "retain prior dispositions")
    cases = ("097.0-117.0", "271.0-113.0", "249.0-113.0", COLD)
    keep = (
        "role status raw_min_K min_soil_K min_surface_K thermal_steps hydro_steps surface_steps "
        "first_year first_day from_k to_k stop_value plain_years full_fields paper_annual simultaneous_strict"
    ).split()
    summary = dict(
        counts=counts,
        selected_summaries={s: {k: stations[s][k] for k in keep} for s in cases},
        completed=margins([r for r in rows if r["status"] == "completed"]),
        diagnostic=Counter(x["prior_diagnostic"] or "no_selected_window" for x in out),
        fallback=sum(r["independent_daily_only"] for r in out),
        leaf_2010_min=np.min(stocks, 0).tolist(),
        leaf_2010_max=np.max(stocks, 0).tolist(),
        leaf_increment_2010_min=np.min(increments, 0).tolist(),
        leaf_increment_2010_max=np.max(increments, 0).tolist(),
        prior_leaf_probe=dict(
            site="221.0-107.0",
            commit=plant["commit"],
            before=prior_leaf["entry"][0],
            after=prior_leaf["signed_exit"][0],
            gpp=prior_leaf["gpp"],
            credited_leaf=prior_leaf["all_credit"][0],
            reserve_before_adjustment=prior_leaf["full_before_reserve"],
            reserve_credit=prior_leaf["reserve_credit"],
            carbon_balance=prior_leaf["signed_balance"],
            valid=prior_leaf["signed_valid"],
        ),
        leaf_later_years=sum(int(r["later_years"]) for r in ctx if r["reason"] == "leaf_floor"),
        cold_first_day_below_band=sum(
            r["reason"] == "soil_at_or_below_zero" and float(r["day_min_or_peak"]) < 272.15 for r in out
        ),
        snow_with_cold_air=sum(bool(r["first_cold_air_k"]) for r in out if r["first_snow_k"]),
    )
    return out, summary


def main(root, dest):
    data = Records(root / "outputs/research/compact-physics")
    day_end = midnight(data)
    year = annual(data)
    edge = cold_edges(data)
    layers = snow(data)
    residuals = water(data)
    cases, summary = population(data, edge, layers, residuals)
    report = dict(
        scope="diagnostic readback only",
        candidate="587ed91e",
        full_tree=TREE,
        pins=data.pins,
        population=summary,
        historical_handoff=year,
        icy_day_end=day_end,
        cold_edges=edge,
        snow=layers,
        bottom_water=residuals,
    )
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=cases[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(cases)
    payload = table.getvalue().encode()
    report["table_sha256"] = hashlib.sha256(payload).hexdigest()
    proof = json.dumps(report, sort_keys=True, allow_nan=False, indent=2).encode() + b"\n"
    dest.mkdir(exist_ok=False)
    for file, raw in (("boundaries-95.tsv", payload), ("diagnostics.json", proof)):
        with (dest / file).open("xb") as stream:
            stream.write(raw)
    print(len(data.pins), "physical files;", len(cases), "entries;", report["table_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.root, args.dest)
