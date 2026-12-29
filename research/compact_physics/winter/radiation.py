"""Independent view of Windows input packs, limited to the two training anchors.

Only compare numbers where both archives retained the half hours. Annual
hashes alone never qualify the integrations as identical. The Windows
input is not assumed to be a readout of the entire full-JAX trajectory.
"""

import json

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
