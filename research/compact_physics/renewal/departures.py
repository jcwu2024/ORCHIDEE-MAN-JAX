"""Locate original half-hour supervision failures on the returned training probes.

No step is advanced. Use each model's own post-solve liquid and temperature
to re-evaluate the two observation operators. Keep the original gate,
even when a small upstream difference accounts for all the excess.
"""

import argparse
import re
from collections import Counter

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining.delivery_capture import verify

from . import cohort, confirm, decision, evidence, judge, records

PROFILE = ("shumdiag", "stempdiag")


def layers(v, dz):
    """Point values to HYDROL layer contents. hydrol_soil 6473–6521, dz in mm."""
    x = np.asarray(v)
    verify(
        x.dtype == np.float64
        and x.ndim == 2
        and x.shape[1] == 11
        and dz.shape == (11,)
        and dz[0] == 0
        and (dz[1:] > 0).all(),
        "node geometry",
    )
    pieces = np.zeros_like(x)
    pieces[:, 1:] = dz[1:] * (3 * x[:, 1:] + x[:, :-1]) / 8
    pieces[:, :-1] += dz[1:] * (3 * x[:, :-1] + x[:, 1:]) / 8
    return pieces


def wetness(liquid, dz, material):
    """Only the occupied mineral tile and a known nonzero diagnostic profile.

    hydrol_soil 6555–6563,6715–6722 and hydrol_diag_soil 9258–9269.
    The under-mcr flag is not in the two tapes. If the observed profile
    is zero the branch cannot be inferred, so the caller excludes it.
    """
    w, f, s = (material["mc" + k + "_mineral"] for k in ("w", "f", "s"))
    verify(0 < w < f < s < 1, "mineral")
    sm = layers(liquid, dz)
    low, high = (layers(np.full_like(liquid[:1], a), dz) for a in (w, s))
    wet = np.clip((sm - low) * (high - low) / (high - low) ** 2, 0.0, 1.0)
    return np.clip(wet * ((s - w) / (f - w)), 0.0, 1.0)


def failures(ref, actual):
    verify(
        ref.shape == actual.shape
        and ref.dtype == actual.dtype == np.float64
        and np.isfinite(ref).all()
        and np.isfinite(actual).all(),
        "invalid measurements",
    )
    return abs(actual - ref) > 1e-8 + 1e-10 * abs(ref)


def profile_trace(name, raw, ref, own, trial, physics):
    """Keep the original mismatching cells, not all hours of an affected day."""
    mask = failures(ref, trial)
    if not mask.any():
        return None, []
    rows, levels = np.nonzero(mask)
    steps = np.unique(rows)
    p = physics["materials"]
    dz = np.asarray(physics["dz_mm"])

    def project(source):
        if name == "stempdiag":
            # thermosoil_diaglev 3503–3510, checked PFT14 area [0,1].
            return source["temperature"][steps, :11]
        return wetness(source["liquid"][steps], dz, p)

    verify(name in PROFILE, "profile")
    known = np.ones(len(steps), dtype=bool)
    if name == "shumdiag":
        known = (ref[steps] > 0).any(1) & (trial[steps] > 0).any(1)
    a, b = project(raw), project(own)
    matches = failures(a, b)
    original = mask[steps]

    def peak(x):
        return float(abs(x[known]).max()) if known.any() else None

    notes = dict(
        count=len(rows),
        steps=len(steps),
        days=len(np.unique(steps // 48)),
        supported_steps=int(known.sum()),
        unknown_cells=int(original[~known].sum()),
        native_read_error=peak(a - ref[steps]),
        compact_read_error=peak(b - trial[steps]),
        delta_residual=peak((b - a) - (trial[steps] - ref[steps])),
        changed_failure_mask=int((matches[known] != original[known]).sum()),
        native_reread_over=int(failures(ref[steps], a)[known].sum()),
        compact_reread_over=int(failures(trial[steps], b)[known].sum()),
        unaltered_source_peak=peak(own["liquid"][steps] - raw["liquid"][steps])
        if name == "shumdiag"
        else peak(own["temperature"][steps, :11] - raw["temperature"][steps, :11]),
    )
    if name == "shumdiag":
        selected = known[:, None] & original
        interior = selected & (a > 0) & (a < 1) & (b > 0) & (b < 1)
        depth = layers(np.ones((1, 11), dtype=np.float64), dz)
        width = p["mcf_mineral"] - p["mcw_mineral"]
        delta = layers(own["liquid"][steps] - raw["liquid"][steps], dz) / depth
        notes.update(
            unbounded_slope=1 / width,
            interior_cells=int(interior.sum()),
            unbounded_gap_error=float(abs(delta / width - (trial[steps] - ref[steps]))[interior].max())
            if interior.any()
            else None,
        )
    index = np.searchsorted(steps, rows)
    cells = []
    for i, level, j in zip(rows, levels, index, strict=True):
        v, other = ref[i, level], trial[i, level]
        cells.append(
            dict(
                field=name,
                k=int(raw["clock"][i]),
                level=int(level) + 1,
                native=v,
                compact=other,
                gap=other - v,
                limit=1e-8 + 1e-10 * abs(v),
                ratio=abs(other - v) / (1e-8 + 1e-10 * abs(v)),
                other_branch_unknown=not bool(known[j]),
                reread_native=a[j, level] if known[j] else None,
                reread_compact=b[j, level] if known[j] else None,
            )
        )
    return notes, cells


def one_year(entry, full, mother, side, year, check):
    block = slice((year - 1961) * 365, (year - 1960) * 365)
    clock = full["clock"]
    np.testing.assert_array_equal(clock, (year - 1961) * 17520 + np.arange(1, 17521))
    x = {k: v[block].reshape(17520, *v.shape[2:]) for k, v in side.items()}
    np.testing.assert_array_equal(x["area"], 1.0)
    for field in ("soilflx", "soilcap"):
        np.testing.assert_array_equal(x[field + "_in"][1:], x[field][:-1])
    ref = {k: full[k] for k in cache.TARGETS}
    label = {k: mother[k][block] for k in cache.TARGETS}
    metrics = audit.fields_match(ref, label)
    verify(metrics == check["supervision"], "label score changed")
    info = dict(
        total=metrics["samples"],
        over=metrics["beyond"],
        details={},
        other_failures={k: v["beyond"] for k, v in metrics["metrics"].items() if k not in PROFILE and v["beyond"]},
    )
    info["ice"] = {
        name: evidence.phase_check(mc, z["liquid"], z["frozen"], entry["materials"]["mcr"])
        for name, mc, z in (("native", full["step_mc"], full), ("compact", x["mc"], x))
    }
    data = []
    for k in PROFILE:
        a, b = ref[k].reshape(-1, 11), label[k].reshape(-1, 11)
        if k == "stempdiag":
            info["ptn_identity"] = dict(
                native=np.array_equal(a, full["temperature"][:, :11]),
                compact=np.array_equal(b, x["temperature"][:, :11]),
            )
        flags, cells = profile_trace(k, full, a, x, b, entry)
        if flags:
            info["details"][k] = flags
        for row in cells:
            i = row["k"] - int(clock[0])
            day = i // 48
            row.update(
                site=entry["site"],
                year=year,
                day=day + 1,
                half=i % 48 + 1,
                native_min_soil_K=float(full["temperature"][i].min()),
                compact_min_soil_K=float(x["temperature"][i].min()),
                native_snow=bool((full["snowdz"][i] > 0).any()),
                compact_snow=bool((x["snowdz"][i] > 0).any()),
                rain_mm=float(x["precip_rain"][i]),
                snow_mm=float(x["precip_snow"][i]),
                ice_fraction=max(float(full["frozen"][i].max()), float(x["frozen"][i].max())),
                liquid_difference=float(abs(full["liquid"][i] - x["liquid"][i]).max()),
                previous_heat_flux_gap=float(x["soilflx_in"][i] - full["soilflx"][i - 1]) if i else None,
                humrel_exit_difference=float(x["exit_humrel"][i] - full["exit_humrel"][i]),
                daily_GPP_gap=float(label["obs"][day, 0] - ref["obs"][day, 0]),
                daily_maintenance_gap=float(label["obs"][day, 4] - ref["obs"][day, 4]),
                daily_AGB_gap=float(label["obs"][day, 2] - ref["obs"][day, 2]),
                daily_BGB_gap=float(label["obs"][day, 3] - ref["obs"][day, 3]),
            )
        data.extend(cells)
    verify(len(data) + sum(info["other_failures"].values()) == metrics["beyond"], "missing cells")
    info.update(
        affected_clocks=len({q["k"] for q in data}),
        steps_with_snow=int((x["precip_snow"] > 0).sum()),
        steps_with_layer=int((x["snowdz"] > 0).any(1).sum()),
    )
    return info, data


def locate(source):
    _, observed = decision.pinned(source, "readout")
    info = dict(readout=source, checks={}, release=False, training=False)
    details = []
    for key, trial in observed["checks"].items():
        if trial["pilot"] or trial["late"]:
            continue
        site = trial["site"]
        verify(
            site in cohort.WITNESSES and site not in info["checks"] and trial["ctrl_exact"] and not trial["release"],
            "not a unique training control",
        )
        target = judge.ROOT / "results/probes-01/train" / site
        cm = records.data(target / "run.json", trial["compact"])
        verify(
            cm["input"]["role"] == "train"
            and cm["input"]["site"] == site
            and cm["code"] == confirm.OLD
            and not cm["release"]
            and cm["witness"]["unchanged"],
            "observation scope",
        )
        mother, side = (records.load(target, cm, k) for k in ("mother", "side"))
        for field in ("soilflx", "soilcap"):
            np.testing.assert_array_equal(side[field + "_in"][365, 0], side[field][364, -1])
        job = observed["jobs"][key]
        label = (
            "onsite-01" if key in ("warm", "natural") else ("window-01" if job == observed["trial"] else "window-02")
        )
        folder = judge.ROOT / "results" / label / key
        native = records.data(folder / "run.json", trial["receipt"])
        verify(
            native["job"] == job
            and native["compact_trial"] == trial["compact"]
            and native["ctrl_exact"]
            and not native["release"]
            and native["input"]["site"] == site
            and all(native["input"][k] == cm["input"][k] for k in ("materials", "njsc", "flags", "dz_mm", "executed")),
            "reference",
        )
        a = info["checks"][site] = dict(compact=trial["compact"], native=trial["receipt"], job=job, years={})
        sn = side["precip_snow"].ravel() > 0
        a["first_snow_input"] = int(np.flatnonzero(sn)[0]) + 1 if sn.any() else None
        for y in (1961, 1962):
            z = records.load(folder, native, "native-" + str(y))
            report, cells = one_year(cm["input"], z, mother, side, y, trial["coverage"][str(y)])
            a["years"][str(y)] = report
            details.extend(cells)
    info["profiles"] = dict(Counter(x["field"] for x in details))
    info["half_hours"] = len({(x["site"], x["k"]) for x in details})
    info["all_targets_over"] = sum(z["over"] for s in info["checks"].values() for z in s["years"].values())
    return info, details


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("readout")
    cli.add_argument("--write")
    args = cli.parse_args()
    result, rows = locate(args.readout)
    for k, v in result["checks"].items():
        print(k, v["first_snow_input"], [(y, t["details"]) for y, t in v["years"].items() if t["over"]])
    print("profile cells", result["profiles"], "half hours", result["half_hours"], "all", result["all_targets_over"])
    if args.write:
        verify(re.fullmatch("departures-[0-9]{2}", args.write), "output")
        root = judge.ROOT / args.write
        root.mkdir()
        judge.table(root / "cells.tsv", rows)
        result["files"] = {p.name: records.sha(p.read_bytes()) for p in root.glob("*.tsv")}
        print("departures", records.write(root / "report.json", records.encode(result)))
