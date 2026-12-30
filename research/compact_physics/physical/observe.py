"""Free one-core regression for the previously rejected 221/329 training windows.

Only the observer's selection changes. All fluxes, scientific gates and the
station's own annual replay are from the panel producer. A failed direct-day
control cannot turn into an accepted restart, even when the resealed day is
otherwise internally consistent.
"""

import os
import platform
import re
import sys
from pathlib import Path
from unittest.mock import patch

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..renewal import records
from ..supply import quota
from . import inputs, station, windows

# Source days, not the training/calendar day index. Include the 18 mask-only
# days and a day carrying the first observed snow rate. Use equal-length cuts
# to reuse the compiled functions, keeping one real predecessor per replay.
DRY = "221.0-107.0"
SNOW = "329.0-053.0"
THERMAL_DAYS = {DRY: (151, 195, 434, 439, 453, 472, 474), SNOW: (79, 80)}
MASK_DAYS = (40, 42, 96, 97, 213, 328, 329, 353, 357, 359, 360, 388, 562, 705, 706, 707, 710, 714)


def cuts():
    return {
        DRY: tuple((d - 1) * 48 + 24 for d in sorted((*THERMAL_DAYS[DRY], *MASK_DAYS))),
        SNOW: (*((d - 1) * 48 + 3 for d in THERMAL_DAYS[SNOW]), 126 * 48 + 34),
    }


def assess(folder, code):
    rows = {}
    pins = records.data(folder / "pins.json", (folder / "receipt").read_text().strip())
    verify(pins["code"] == code and set(pins["sealed"]) == set(cuts()), "observer pin")
    for key, clocks in cuts().items():
        home = folder / key
        m = records.data(home / "seal.json", pins["sealed"][key])
        with station.bundle(home / "column.zip", code, key, "train", expected=m["archive"]) as (doc, read, _):
            verify(
                m["status"] == doc["status"] == "probe"
                and m["receipt"] == sha(records.encode(doc))
                and doc["label"] == folder.name
                and doc["job"] is None,
                "physical trial",
            )
            # Re-read all raw observations even if a scientific zero-change
            # comparison was rejected. Save the rejected count separately.
            verify(doc["through"] == 1962 and doc["validated_days"] == 730, "two complete years")
            for name in doc["files"]:
                read(name)
            within = {int(k): r["zero_change"] for k, r in doc.get("windows", {}).items()}
            ok = not doc.get("window_error") and set(within) == set(clocks) and all(within.values())
            if ok:
                station.inspect(doc, read, pilot=True)
                if key == SNOW:
                    verify(doc["windows"][str(clocks[-1])]["snowfall_mm"] > 0, "missing real snowfall")
            rows[key] = dict(archive=m["archive"], passed=sum(within.values()), cuts=len(clocks), verified=ok)
            print("verified", key, rows[key], flush=True)
    records.write(folder / "read.json", records.encode(dict(code=code, results=rows, release=False)))
    verify(all(v["verified"] for v in rows.values()), "preserved failed window controls")


def main(action, rev, label):
    verify(
        re.fullmatch("[0-9a-f]{40}", rev)
        and re.fullmatch("views-[0-9]{2}", label)
        and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and Path.cwd() == inputs.WORK.with_name(inputs.TAG + "-" + rev[:12]),
        "free observation",
    )
    root = inputs.OUTPUT / label
    # CUTS is consulted only by the numerical observer and its independent reader.
    with patch.dict(windows.CUTS, cuts()):
        if action == "read":
            return assess(root, rev)
        verify(action == "run", "mode")
        root.mkdir()
        quota.capture(root, 2400, paired=True)
        assets = inputs.PaperAssets()
        pins = {}
        for key in (SNOW, DRY):
            verify(assets.rows[key]["isolation"] == "train", "research cases only")
            place = root / key
            place.mkdir()
            context = dict(rank=0, host=platform.node(), job=None, label=label, scope="window-control", code=rev)
            packet = station.attempt(place, key, "train", context, assets, 2, None, observe=True)
            pins[key] = sha(records.encode(packet))
        pin = records.write(root / "pins.json", records.encode(dict(code=rev, sealed=pins)))
        records.write(root / "receipt", (pin + "\n").encode())


if __name__ == "__main__":
    main(*sys.argv[1:])
