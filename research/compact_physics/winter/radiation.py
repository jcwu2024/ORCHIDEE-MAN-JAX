"""Independent view of Windows input packs, limited to the two training anchors.

Only compare numbers where both archives retained the half hours. Annual
hashes alone never qualify the integrations as identical. The Windows
input is not assumed to be a readout of the entire full-JAX trajectory.
"""

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import TREE, Records, U, require
from ..global_validation.drivers import arrays_sha
from . import compare, windows
from .records import CYCLE, digest


def profile(k, expected, used):
    require(len(k) == len(expected) == len(used) and np.all(np.diff(k) == 1), "radiation clocks")
    score = compare.compare(expected, used, k)
    gaps = np.flatnonzero(expected != used)
    return dict(
        **score,
        differing=int(gaps.size),
        first_changed=int(k[gaps[0]]) if len(gaps) else None,
        activation_switches=int(((used > 1e-8) != (expected > 1e-8)).sum()),
        signed_energy_J_m2=float((used - expected).sum() * 1800.0),
    )


def check(prefix, long=None):
    """Compare a named Compact window to the corresponding clock in its old input."""
    log = prefix.meta["input"]
    site = log["site"]
    require(
        prefix.arm in ("warm", "natural", "plus", "sun-check", "sun-warm", "sun-natural", "sun-plus")
        and not log["intervention"],
        "original weather only",
    )
    old = prefix.archive.run(U / ("cycle-" + site + "-01"), CYCLE[site])
    base = windows.BASE.parent.parent / site / "input-01"
    src = Records(prefix.archive.folder.parent)
    earlier = json.loads(src.read(base / "run.json", old["inputs"]))
    require(
        earlier["stage"] == "input"
        and earlier["physics"] == TREE
        and earlier["initial_clock"] == 0
        and earlier["checks"]["deck_sha256"] == old["deck"]["original"]
        and all(earlier[k] == log[k] for k in ("site", "date0", "njsc", "forcing_indices", "effective", "seed_gC")),
        "not the same paper forcing",
    )
    weather = log["weather"]
    if long:
        require(
            long.meta["prefix"]["label"] == prefix.label
            and long.meta["input"]["weather"][: len(weather)] == weather
            and len(long.meta["input"]["weather"]) == 50,
            "unrelated weather",
        )
        weather = long.meta["input"]["weather"]

    first_days = long.meta["january"] if long else prefix.meta.get("january")
    x = prefix.read("window")
    clock = x["clock"]
    reference = np.full(clock.shape, np.nan)
    different = []
    jan = {}
    samples = {}
    first_y = 1961
    for start in range(first_y, first_y + len(weather), 5):
        last = start + 4
        b = earlier["blocks"][str(last)]
        require(b["first"] == start and b["last"] == last, "input block")
        raw, half = [src.packet(base / f"{name}-{last}.npz", b[name]) for name in ("raw", "half")]
        for y in range(start, min(last + 1, first_y + len(weather))):
            j = y - first_y
            a = earlier["years"][j]
            c = weather[j]
            require(
                a["year"] == c["year"] == y and a["forcing_sha256"] == c["original_sha"],
                "different original file",
            )
            sl = slice((y - start) * 365, (y - start + 1) * 365)
            raw_year = {key: v[sl] for key, v in raw.items()}
            require(arrays_sha(raw_year) == c["raw"], "different six-hour weather")
            block = {key: (v if key in ("salinity", "tide_height") else v[sl]) for key, v in half.items()}
            if arrays_sha(block) != c["half"]:
                different.append(y)
            sw = block["swdown"].ravel()
            require(digest(sw[:48].tobytes()) == a["first_forcing"]["swdown"], "old first day")
            if first_days:
                z = first_days[j]
                require(z["year"] == y and z["co2"] == a["co2"], "CO2")
                changed = [key for key, pin in a["first_forcing"].items() if pin != z["first_forcing"][key]]
                if changed:
                    jan[y] = changed
            idx = clock - j * 17520 - 1
            use = (idx >= 0) & (idx < 17520)
            reference[use] = sw[idx[use]]
            one = (idx >= 0) & (idx < 48)
            if one.sum() == 48:
                actual = x["swdown"][one]
                if first_days:
                    require(digest(actual.tobytes()) == z["first_forcing"]["swdown"], "new first day")
                samples[y] = profile(clock[one], sw[:48], actual)
    return dict(
        site=site,
        input_pin=old["inputs"],
        aliases=src.pins,
        raw_equal_years=len(weather),
        half_hash_different=different,
        first_day_digest_changes=jan if first_days else None,
        observed=profile(clock, reference, x["swdown"]),
        observed_first_days=samples,
        full_trajectory_identical=False,
    )


def new_year(day, retained, last):
    """readdim2.f90:1424–1446,1542–1556. New day-fourth to day-first sample."""
    require(day.shape == (4,) and retained.shape == (12,), "six-hour source interval")
    rw = np.arange(1, 13) / 12.0
    expected = (day[0] - day[-1]) * rw + day[-1]
    np.testing.assert_array_equal(retained, expected)
    return dict(
        previous_exit=last,
        new_day_fourth=day[-1],
        new_day_first=day[0],
        first_value=retained[0],
        change=retained[0] - last,
        start_minus_previous=day[-1] - last,
        interpolated_increment=retained[0] - day[-1],
    )


def joins(data):
    """Compare constructed seams to the original station input. No new weather or days."""
    from . import paired, review
    from .records import WINTER

    require(data.folder == paired.ROOT, "archive")
    pins = json.loads(data.read(WINTER / "review-01/report.json", paired.REPORT))["contrasts"]["radiation"]["natural"][
        "aliases"
    ]
    meta = Path(__file__).with_name("RECORDS.json").read_bytes()
    require(digest(meta) == paired.OLD, "records")
    idx = json.loads(meta)
    labels = {k: idx["arms"][k]["case"] for k in ("natural", "cross", "repeat")}
    full = review.load(data, dict(idx, runs={n: idx["runs"][n] for n in labels.values()}))
    windows_by_arm = {k: full[n].read("window") for k, n in labels.items()}
    parent = Records(data.folder.parent)
    base = windows.BASE.parent / "input-01"
    source = base / "raw-1965.npz"
    raw = parent.packet(source, pins[source.as_posix()])
    halves = []
    fields = {"temp_air": "Tair", "qair": "Qair"}
    for end in range(1965, 2011, 5):
        f = base / f"half-{end}.npz"
        with np.load(io.BytesIO(parent.read(f, pins[f.as_posix()])), allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["istp"].ravel(), np.arange((end - 1965) * 17520 + 1, (end - 1960) * 17520 + 1)
            )
            halves.append({name: z[name].ravel() for name in fields})
    out = {}
    for name, field in fields.items():
        history = np.concatenate([h[name] for h in halves])
        require(np.isfinite(history).all() and history.shape == (876000,), "historical series")
        ref = abs(np.diff(history))
        boundary = np.arange(1, len(history)) % 17520 == 0
        entry = out[name] = dict(
            intervals=len(ref),
            peak_abs=ref.max(),
            peak_exit=int(ref.argmax()) + 2,
            peak_annual=ref[boundary].max(),
            peak_within=ref[~boundary].max(),
        )
        for arm, z in windows_by_arm.items():
            clocks = z["clock"]
            values = z[name]
            np.testing.assert_array_equal(np.diff(clocks), 1)
            after = clocks > dict(natural=0, cross=17520, repeat=17675)[arm]
            np.testing.assert_array_equal(values[after], history[clocks[after] - 1])
            i = int(17521 - clocks[0])
            stitch = new_year(raw[field][385 if arm == "repeat" else 365], values[i : i + 12], values[i - 1])
            d = abs(np.diff(values))
            entry[arm] = dict(
                **stitch,
                retained_from=int(clocks[0]),
                retained_through=int(clocks[-1]),
                historical_ge=int((ref >= abs(stitch["change"])).sum()),
                annual_ge=int((ref[boundary] >= abs(stitch["change"])).sum()),
                peak_abs=d.max(),
                peak_exit=int(clocks[d.argmax() + 1]),
            )
    return dict(
        site=windows.SITE,
        windows_pins=parent.pins,
        records=paired.OLD,
        report=paired.REPORT,
        observed=out,
        release=False,
        scope="Forcing continuity only. Historical pack, 49 year boundaries, K and kg/kg.",
    )


def main():
    from . import review
    from .records import WINTER

    parser = argparse.ArgumentParser(
        description="Station 249 first six hours and the 50-year range of input increments"
    )
    parser.add_argument("compact_outputs", type=Path)
    parser.add_argument("--write")
    options = parser.parse_args()
    data = Records(options.compact_outputs.resolve(strict=True))
    result = joins(data)
    raw = review.encode(result)
    if options.write:
        require(re.fullmatch("joins-[0-9]{2}", options.write), "folder")
        folder = data.folder / WINTER / options.write
        require(folder.resolve() == folder and folder.parent.is_dir(), "output")
        folder.mkdir()
        with (folder / "report.json").open("xb") as f:
            f.write(raw)
    print(
        digest(raw),
        {k: (v["peak_abs"], v["cross"]["change"], v["repeat"]["change"]) for k, v in result["observed"].items()},
    )


if __name__ == "__main__":
    main()
