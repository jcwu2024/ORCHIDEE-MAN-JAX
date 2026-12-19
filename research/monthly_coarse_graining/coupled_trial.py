"""Audit coupled interventions against frozen stages and the callback-free driver."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .coupled_metrics import summarize
from .decoder_weather import weather
from .delivery_capture import sha, verify
from .fit_water import scripts
from .memory_swap import weights
from .stage_replay import peak

SEEDS = (17, 41, 83)
# ed1706b3 rejected all under-residual trajectories after integration. The
# diagnostic rerun changes only validation and recording, never dynamics.
STRICT_HASH = "1b499c9f24bc51e4d97a2b0486231e33317acff68e7876745221f89c44a7243b"


def verify_sources(info):
    recorded = info["scripts"]
    actual = scripts(list(recorded))
    if recorded.get("coupled_bare") == STRICT_HASH:
        actual["coupled_bare"] = STRICT_HASH
    verify(recorded == actual, "driver scripts")


def directory(site, variant):
    suffix = "-diagnostic" if site == "109" and variant != "control" else ""
    return f"{site}-{variant}{suffix}"


def totals(rows):
    """Time-integrated fluxes and last reported stocks, in driver units."""
    return {k: sum(r[k] for r in rows) for k in ("GPP", "NPP", "resp_maint", "resp_growth")} | {
        k: rows[-1][k] for k in ("AGB", "BGB")
    }


def closure(f, rows):
    """Independent water, latent heat and live vegetation carbon identities."""
    from jax_orchidee.sechiba.enerbil import CHALEV0

    verify(len(rows) == len(f["istp"]), "days")
    np.testing.assert_array_equal([r["clock"] for r in rows], f["istp"][:, -1])
    np.testing.assert_array_equal(f["store_in"].ravel()[1:], f["store"].ravel()[:-1])
    np.testing.assert_array_equal([r["previous_carbon"] for r in rows[1:]], [r["biomass"] for r in rows[:-1]])
    canopy = f["store"] - f["store_in"] + f["ground"] + f["wet"] - f["rain"]
    et = f["bare"] + f["wet"] + f["transpir"]
    storage = (f["final_mc"] - f["inlet_mc"]) @ weights(f["dz"][0, 0]) + f["store"] - f["store_in"]
    water = storage + et + f["drain"] + f["runoff"] - f["rain"]
    gaps = dict(
        canopy_mm=peak(canopy),
        system_mm=peak(water),
        latent_equivalent_mm=peak(f["latent"] * 1800 / CHALEV0 - et),
        gpp_gC=peak(f["gpp"].sum(1) - [r["GPP"] for r in rows]),
        npp_gC=peak(np.array([r["GPP"] - r["resp_maint"] - r["resp_growth"] - r["NPP"] for r in rows])),
        live_gC=peak(
            np.array(
                [
                    r["biomass"]
                    - r["previous_carbon"]
                    - r["co2_to_bm"]
                    + r["bm_to_litter"]
                    + r["turnover_daily"]
                    - r["NPP"]
                    for r in rows
                ]
            )
        ),
    )
    verify(max(gaps.values()) < 1e-8, gaps)
    return gaps


def read(path, candidate=False):
    meta = json.loads((path / "run.json").read_bytes())
    raw = (path / "days.jsonl").read_bytes()
    stages = path / ("coupled.npz" if candidate else "stages.npz")
    verify(sha(raw) == meta["daily"] and sha(stages.read_bytes()) == meta["frames"], path.name)
    verify(sha((path / "used_run.def").read_bytes()) == meta["deck_sha256"], "deck")
    with np.load(stages, allow_pickle=False) as z:
        f = dict(z)
    return meta, f, [json.loads(x) for x in raw.splitlines()]


def contrast(ref, alt):
    """Separate switch disagreements from magnitude errors on the same reference clock."""
    out = summarize(ref, alt)
    np.testing.assert_array_equal(weather(ref), weather(alt))
    for k in ("inlet_mc", "inlet_roots", "inlet_us", "limit", "humrel", "store_in", "gpp", "bare", "transpir"):
        np.testing.assert_allclose(ref[k][0, 0], alt[k][0, 0], rtol=0, atol=1e-12, err_msg=k)
    for k in ("previous_limit_out", "previous_end_humrel"):
        verify(all(r["max_abs"] < 1e-12 for r in out["clock"][k].values()), k)
    diff = alt["bare"] - ref["bare"]
    r, a = ref["limit"] > 0, alt["limit"] > 0
    masks = dict(missed=r & ~a, false=a & ~r, both_on=r & a, both_off=~r & ~a)
    out["by_consumed_limit"] = {
        key: dict(
            steps=int(mask.sum()), bare_signed_mm=float(diff[mask].sum()), bare_abs_mm=float(abs(diff[mask]).sum())
        )
        for key, mask in masks.items()
    }
    out["last_soil_gap_mm"] = float(alt["tmcint"][-1, -1] - ref["tmcint"][-1, -1])
    out["soil_temp_rmse"] = float(np.sqrt(np.mean((alt["ptn"] - ref["ptn"]) ** 2)))
    under = alt["under"].astype(bool)
    events = dict(
        low_water=under,
        support=np.any((ref["roots"] > 0) != (alt["roots"] > 0), axis=-1),
        supply=(ref["humrel"] > 1e-8) != (alt["humrel"] > 1e-8),
        new_positive=(ref["gpp"].sum(1) <= 0) & (alt["gpp"].sum(1) > 0),
    )
    out["first_day"] = {k: int(np.where(m)[0][0]) + 1 if m.any() else None for k, m in events.items()}
    out["first_support"] = None
    wrong = (ref["roots"] > 0) != (alt["roots"] > 0)
    if wrong.any():
        i, j, k = np.argwhere(wrong)[0]
        out["first_support"] = dict(
            day=int(i + 1),
            step=int(j + 1),
            node=int(k + 1),
            ref_weight=float(ref["roots"][i, j, k]),
            alt_weight=float(alt["roots"][i, j, k]),
            storage_mm=float(alt["tmcint"][i, j] - ref["tmcint"][i, j]),
            bare_mm=float(diff.cumsum()[48 * i + j]),
            transpir_mm=float((alt["transpir"] - ref["transpir"]).cumsum()[48 * i + j]),
        )
    out["week1"] = {k: [float(x[k][:7].sum()) for x in (ref, alt)] for k in ("bare", "transpir", "wet", "gpp")}
    out["low_water_ref_steps"] = int(ref["under"].sum())
    out["low_water_steps"] = int(under.sum())
    out["low_water_days"] = int(under.any(axis=1).sum())
    out["min_mc"] = float(alt["final_mc"].min())
    out["min_tmc"] = float(alt["tmcint"].min())
    out["min_ref_tmc"] = float(ref["tmcint"].min())
    out["min_storage_gap"] = float((alt["tmcint"] - ref["tmcint"]).min())
    out["max_storage_gap"] = float((alt["tmcint"] - ref["tmcint"]).max())
    out["light_supply_ref"] = int(((ref["humrel"] > 1e-8) & (ref["swdown"] > 1e-8)).sum())
    out["light_supply_alt"] = int(((alt["humrel"] > 1e-8) & (ref["swdown"] > 1e-8)).sum())
    return out


def carbon_branches(ref, alt):
    """Daily accounting split at the original npp_calc positive-carbon branch."""
    r, a = (np.array([row["GPP"] for row in rows]) for rows in (ref, alt))
    masks = {"new_positive": (r <= 0) & (a > 0), "lost_positive": (r > 0) & (a <= 0), "same_branch": (r > 0) == (a > 0)}
    data = dict(ref_zero_days=int((r == 0).sum()), alt_zero_days=int((a == 0).sum()))
    for name, mask in masks.items():
        gaps = {
            k: float(np.sum([y[k] - x[k] for x, y, use in zip(ref, alt, mask, strict=True) if use]))
            for k in ("GPP", "resp_maint", "resp_growth", "NPP")
        }
        data[name] = dict(days=int(mask.sum()), gaps=gaps)
    return data


def site_results(root, site, evidence):
    archive = root.parent / "stages_20261218" / (site + "-boundary")
    path = root / (site + "-control")
    original, known, recorded = read(archive)
    ref, truth, baseline = read(path)
    verify(sha((archive / "run.json").read_bytes()) == evidence["inputs"][site]["capture"], "frozen archive")
    verify(original["physics"] == ref["physics"] == evidence["physics"], "physical source")
    verify(ref["daily"] == original["daily"] and baseline == recorded, "control states")
    verify(truth.keys() == known.keys(), "control fields")
    for k, value in truth.items():
        np.testing.assert_array_equal(value, known[k], err_msg=k)
    report = dict(
        fields=len(truth), days=len(baseline), control=totals(baseline), closure=closure(truth, baseline), trials={}
    )
    for seed in SEEDS:
        tag = f"paired_post_pen_{seed}"
        alt, f, rows = read(root / directory(site, tag), True)
        rejected = None
        if site == "109":
            # If present, every byte of the rejected pass must be unchanged.
            failed = root / f"{site}-{tag}" / "days.jsonl"
            if failed.exists():
                verify(sha(failed.read_bytes()) == alt["daily"], "diagnostic changed trajectory")
                rejected = alt["daily"]
            verify(int(f["under"].sum()) == alt["under_steps"], "low-water evidence")
        for key in (
            "physics",
            "forcing_sha256",
            "checkpoint_sha256",
            "deck_sha256",
            "parameters",
            "arjv",
            "initial_clock",
            "days",
        ):
            verify(ref[key] == alt[key], key)
        verify(alt["variant"] == tag, "candidate")
        verify_sources(alt)
        gaps = closure(f, rows)
        scores = contrast(truth, f)
        scores.update(
            closure=gaps,
            carbon=totals(rows),
            branches=carbon_branches(baseline, rows),
            budget_check=alt["budget_check"],
            rejected_daily_match=rejected,
        )
        report["trials"][seed] = scores
    return report


def response(root):
    profiles = {}
    for name, key in (("control", "control"), ("learned", "paired_post_pen_17")):
        info = json.loads((root / ("response-" + name) / "run.json").read_bytes())
        verify(info["variant"] == key, "response variant")
        verify_sources(info)
        center, _, rows = read(root / ("359-" + key), name == "learned")
        verify(info["runs"]["100"]["rows"] == rows, "observer changes daily results")
        verify(info["weights"] == center.get("weights"), "response weights")
        flux = {pct: totals(r["rows"]) for pct, r in info["runs"].items()}
        delta = {pct: {k: v - flux["100"][k] for k, v in flux[pct].items()} for pct in ("90", "110")}
        profiles[name] = dict(
            timing=info["timing"],
            totals=flux,
            delta=delta,
            cpu=info["cpu"],
            decks=[info["runs"][pct]["deck_sha256"] for pct in ("90", "100", "110")],
        )
    verify(profiles["control"]["decks"] == profiles["learned"]["decks"], "paired decks")
    verify(profiles["control"]["cpu"] == profiles["learned"]["cpu"], "paired core")
    return profiles


def compact(result):
    """Portable numerical evidence. Full time series and raw runs stay under outputs."""
    data = dict(records=result["records"], scripts=result["scripts"], timing=result["timing"], sites={})
    data["response"] = {k: v["delta"] for k, v in result["response"].items()}
    for site, s in result["sites"].items():
        summary = data["sites"][site] = {k: s[k] for k in ("fields", "days", "control", "closure")}
        summary["trials"] = {}
        for seed, r in s["trials"].items():
            trial = summary["trials"][seed] = {
                k: r[k]
                for k in (
                    "carbon",
                    "closure",
                    "budget_check",
                    "rejected_daily_match",
                    "branches",
                    "first_support",
                    "first_day",
                    "week1",
                    "low_water_steps",
                    "low_water_days",
                    "low_water_ref_steps",
                    "last_soil_gap_mm",
                    "light_supply_ref",
                    "light_supply_alt",
                    "min_ref_tmc",
                    "min_tmc",
                    "min_mc",
                    "soil_temp_rmse",
                    "by_consumed_limit",
                )
            }
            trial.update(
                limit_flip=r["limit"]["positive_limit_flip"],
                supply_flip=r["supply"]["light_gate_steps"],
                wrong_root_days=r["roots"]["support_error_day_ends"],
                water_gap_mm={k: x["total_gap"] for k, x in r["water_mm"].items()},
                energy_rmse={k: x["rmse"] for k, x in r["energy"].items()},
            )
    return data


def run(args):
    root = args.trials
    evidence = json.loads(Path(__file__).with_name("DECODER_EVIDENCE.json").read_bytes())
    data = {s: site_results(root, s, evidence) for s in ("109", "359")}
    profiles = response(root)
    bench = root / "alternating" / "run.json"
    paired = json.loads(bench.read_bytes())
    verify_sources(paired)
    for name, info in paired["records"].items():
        raw = (root / ("response-" + name) / "run.json").read_bytes()
        verify(sha(raw) == info["source"] and profiles[name]["cpu"] == paired["cpu"], "timing provenance")
        verify(len(info["wall_ms"]) == len(info["cpu_ms"]) == 12, "timing pairs")
    records = {}
    variants = ["control", *(f"paired_post_pen_{s}" for s in SEEDS)]
    paths = [root / directory(s, v) / "run.json" for s in data for v in variants]
    for path in paths + [root / f"response-{v}" / "run.json" for v in profiles] + [bench]:
        report = json.loads(path.read_bytes())
        files = list(path.parent.rglob("*"))
        records[path.parent.name] = dict(
            sha=sha(path.read_bytes()),
            files=sum(f.is_file() for f in files),
            bytes=sum(f.stat().st_size for f in files if f.is_file()),
            cpu_s=report["cpu_s"],
            wall_s=report["wall_s"],
            peak_mib=report["peak_mib"],
            cpu=report["cpu"],
        )
    result = dict(
        command=sys.argv,
        records=records,
        sites=data,
        response=profiles,
        timing=paired["p10_50_90"],
        scripts=scripts(["coupled_trial", "coupled_metrics", "coupled_response", "coupled_bare", "coupled_timing"]),
    )
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    if args.summary:
        with args.summary.open("x", encoding="utf8") as stream:
            json.dump(compact(result), stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    run(parser.parse_args())
