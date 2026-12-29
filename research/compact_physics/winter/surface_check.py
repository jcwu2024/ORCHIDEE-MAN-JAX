"""Read-only day and half-hour checks on the two snow events and the warm control."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import Records, require
from . import compare, contrast, review, warm_check
from .layer_check import INDEX
from .records import WINTER, digest, join

WARM = "3d0dc65fde779afd9300936b0e4ba6a4ee95c6815becfd543d9981220df9ca8f"


def daily_snow(x, day_gpp):
    """Fortran stomate_main 3211–12 and stomate_accu_r1d 9354–61.

    Reconstruct the quantities the source would accumulate. These are not
    observed STOMATE outputs. Snowfall per time step is distinct from the
    48-step water input. DIFFUCO sees the prior mass, STOMATE the new mass.
    """
    k = x["clock"]
    require(k.ndim == 1 and len(k) > 0 and k[0] % 48 == 1 and k[-1] % 48 == 0, "partial day")
    np.testing.assert_array_equal(np.diff(k), 1)
    mass = x["snow_mass"]
    for key in ("snow_mass", "previous_snow", "precip_snow", "transpir", "gpp"):
        require(x[key].shape == k.shape and np.isfinite(x[key]).all(), "step layout")
    require((mass >= 0).all() and (x["precip_snow"] >= 0).all(), "negative snow")
    np.testing.assert_array_equal(mass[:-1], x["previous_snow"][1:])
    np.testing.assert_array_equal(x["snowdz"][:-1], x["previous_snowdz"][1:])
    require(x["snowdz"].shape == x["density"].shape == (len(k), 3), "layer layout")
    require(x["rootsink"].shape == (len(k), 11), "uptake layout")
    require(compare.peak(mass - (x["snowdz"] * x["density"]).sum(1)) < 1e-8, "layer mass")
    sink = x["rootsink"].sum(1)
    require(compare.peak(sink - x["transpir"]) < 1e-8, "uptake")
    require(day_gpp.shape == (len(k) // 48,), "daily layout")
    rows = []
    for i, recorded in enumerate(day_gpp):
        s = slice(48 * i, 48 * (i + 1))
        old = x["previous_snow"][s] > 0
        here = mass[s] > 0
        gpp = x["gpp"][s]
        require(abs(gpp.sum() - recorded) <= 1e-8, "GPP phase")
        rows.append(
            dict(
                day=int(k[s][-1] // 48),
                incoming_steps=int(old.sum()),
                outgoing_steps=int(here.sum()),
                snowfall_mm=x["precip_snow"][s].sum(),
                snowfall_source_mean_mm_per_step=sum(x["precip_snow"][s] * 1800.0, 0.0) / 86400.0,
                source_mean_mass_mm=sum(mass[s] * 1800.0, 0.0) / 86400.0,
                midnight_mass_mm=mass[s][-1],
                mean_depth_m=x["snowdz"][s].sum() / 48,
                GPP_gC_m2=gpp.sum(),
                uptake_mm=sink[s].sum(),
                GPP_with_incoming_snow_gC_m2=gpp[old].sum(),
                uptake_with_incoming_snow_mm=sink[s][old].sum(),
                positive_gpp_zero_uptake_steps=int((old & (gpp > 0) & (sink[s] == 0)).sum()),
            )
        )
    return rows


def observed_melt(x):
    """Read both clocks around the last snow exit. Preserve unmeasured humidity as missing."""
    k = x["clock"]
    loc = np.flatnonzero(x["previous_snow"] > 0)
    require(len(loc) and 3 <= loc[-1] < len(k) - 3 and x["snow_mass"][loc[-1]] == 0, "melt edge")
    for i in range(loc[-1] - 3, loc[-1] + 4):
        row = {
            name: x[name][i]
            for name in (
                "clock",
                "previous_snow",
                "snow_mass",
                "melt",
                "temp_air",
                "humrel",
                "gpp",
                "transpir",
                "wet",
                "vbeta1",
            )
        }
        row["uptake_mm"] = x["rootsink"][i].sum()
        row["qair_minus_qsatt"] = x["qair"][i] - x["qsatt"][i] if "qsatt" in x else None
        yield row


def warm(sims):
    column, sub, legacy, ref = (sims[k] for k in ("column-warm", "sun-warm-01", "warm-01-legacy", "warm-01-full"))
    for run in (legacy, ref):
        column.match(run)
    radiation = contrast.sunlight(sub, column)
    source = join([ref.read("steps-1961"), ref.read("steps-1962")])
    _, windows, _ = column.windows()
    clock = np.arange(warm_check.WINDOW[0], warm_check.WINDOW[1] + 1)
    linux, win, old, new, sun = warm_check.common_view(
        clock, source, windows, legacy.read("window"), column.read("window"), sub.read("window")
    )
    out = {}
    for label, a, b in [
        ("two_compacts", old, new),
        ("solar_sensitivity", new, sun),
        ("solar_vs_linux_flux", linux, sun),
        ("solar_vs_windows_flux", win, sun),
        ("native_flux", win, linux),
    ]:
        fields = {"soilflx"} if label.endswith("_flux") else (a.keys() & b.keys()) - {"clock"}
        results = {name: compare.compare(a[name], b[name], clock) for name in sorted(fields)}
        for name, m in results.items():
            if m["over"]:
                delta = abs(b[name].astype(float) - a[name].astype(float))
                lim = 1e-8 + 1e-10 * abs(a[name]) if a[name].dtype.kind == "f" else 0
                m["times"] = clock[(delta > lim).reshape(len(clock), -1).any(1)].tolist()
        out[label] = dict(values=sum(m["n"] for m in results.values()), fields=results)
    return dict(only_shortwave_input=radiation, comparisons=out)


def read(archive):
    meta = Path(__file__).with_name("RECORDS.json").read_bytes()
    extra = Path(__file__).with_name("WARM.json").read_bytes()
    require(digest(meta) == INDEX and digest(extra) == WARM, "execution pins")
    pins = json.loads(meta)
    cases = [pins["arms"][name] for name in ("snow319", "snow329")]
    needed = ["column-warm", "sun-warm-01", *(item[key] for item in cases for key in ("case", "full"))]
    runs = {**{name: pins["runs"][name] for name in needed}, **json.loads(extra)["runs"]}
    sims = review.load(archive, dict(pins, runs=runs))
    require(all(row.meta["ctrl_exact"] for row in sims.values()), "observer or restore")
    days, edges = [], []
    for case in cases:
        left, right = sims[case["case"]], sims[case["full"]]
        left.match(right)
        first, second = left.read("window"), right.read("window")
        for key in ("clock", "precip_snow", "rain", "temp_air"):
            np.testing.assert_array_equal(first[key], second[key])
        for run, x in ((left, first), (right, second)):
            k = x["clock"]
            indices = k[47::48] // 48 - 1
            require(len(indices) == 3 and k[0] > 0, "expected 3 source days")
            gpp = run.read("daily")["days"][indices, 0]
            prefix = dict(site=run.site, arm=run.arm)
            days.extend(dict(**prefix, **row) for row in daily_snow(x, gpp))
            edges.extend(dict(**prefix, **row) for row in observed_melt(x))
    return dict(
        source_index=INDEX,
        warm_index=WARM,
        warm=warm(sims),
        days=days,
        melt=edges,
        pins=archive.pins,
        scope="Reconstructed daily snow inputs, not native STOMATE output. Sensitivities do not change prior gates.",
        release=False,
        training=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    args = parser.parse_args()
    archive = Records(args.compact_outputs.resolve(strict=True))
    result = read(archive)
    raw = review.encode(result)
    if args.write:
        require(re.fullmatch("surface-[0-9]{2}", args.write), "name")
        path = archive.folder / WINTER / args.write
        require(path.resolve() == path and path.parent.is_dir(), "archive")
        path.mkdir()
        with (path / "report.json").open("xb") as f:
            f.write(raw)
        for key in ("days", "melt"):
            with (path / (key + ".tsv")).open("x", encoding="utf8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=result[key][0], delimiter="\t", lineterminator="\n")
                w.writeheader()
                w.writerows(result[key])
    print(digest(raw), len(result["days"]), len(result["melt"]), "release=False")


if __name__ == "__main__":
    main()
