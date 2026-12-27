"""Read the actual half-hour inputs behind the D9 warm/no-snow refusals.

Mirrors compact_driver.validate at the input gate only. A site's counts
cannot predict admission of a later soil or vegetation step. Never issue an
input receipt or change a label. No evaluation or test outcomes are read.
"""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import atlas_plan as plan
from .net5_inventory import need, sha


def events(temp, snow):
    need(temp.shape == snow.shape and temp.ndim == 2 and temp.shape[1] == 48, "half-hour arrays")
    need(np.isfinite(temp).all() and np.isfinite(snow).all(), "nonfinite forcing")
    cold, snowy = temp <= 273.15, snow != 0
    mask = cold | snowy
    need(mask.any(), "failure not reproduced")
    i, j = np.unravel_index(mask.argmax(), mask.shape)
    return dict(
        trigger="both" if cold.any() and snowy.any() else "cold" if cold.any() else "snow",
        cold_steps=int(cold.sum()),
        snow_steps=int(snowy.sum()),
        coincident_steps=int((cold & snowy).sum()),
        affected_days=int(mask.any(axis=1).sum()),
        first_year=1961 + int(i) // 365,
        doy=int(i) % 365 + 1,
        slot=int(j) + 1,
        min_air_C=float(temp.min() - 273.15),
    )


def failure(folder, site):
    raw = (folder / "failure.json").read_bytes()
    r = json.loads(raw)
    need(
        r["plan"] == plan.PROTOCOL
        and r["physics"] == plan.meta.TREE
        and r["site"] == site
        and r["njsc"] == plan.SITES[site]
        and r["stage"] == "input"
        and r["initial_clock"] == 0
        and r["reason"] == "warm no-snow forcing"
        and r["source"]["compact_driver"] == sha((plan.HERE / "compact_driver.py").read_bytes())
        and not (folder / "complete.json").exists(),
        "unexpected input refusal " + site,
    )
    temp, snow = [], []
    for year in range(1965, 2011, 5):
        b = r["blocks"][str(year)]
        buf = (folder / f"half-{year}.npz").read_bytes()
        need(sha(buf) == b["half"] and (b["first"], b["last"]) == (year - 4, year), "driver block")
        start = (year - 1965) * 365 * 48
        with np.load(io.BytesIO(buf), allow_pickle=False) as z:
            np.testing.assert_array_equal(z["istp"], start + np.arange(1, 87601).reshape(1825, 48))
            t, s = z["temp_air"], z["precip_snow"]
            need(t.dtype == s.dtype == np.float64 and t.shape == s.shape == (1825, 48), "block shape")
            temp.append(t)
            snow.append(s)
    return dict(
        site=site,
        role=plan.ROWS[site]["role"],
        soil=r["njsc"],
        **events(np.concatenate(temp), np.concatenate(snow)),
        failure=sha(raw),
    )


def run(root, publish):
    plan.registered()
    home = root / plan.meta.BASE / plan.NAME
    rows = []
    for site in (*plan.TRAIN, *plan.DEV):
        folder = home / "sites" / site / "input-01"
        if (folder / "failure.json").is_file():
            rows.append(failure(folder, site))
    need(rows, "no recorded refusals")
    for role in ("train", "dev"):
        selected = [r for r in rows if r["role"] == role]
        print(role, Counter(r["trigger"] for r in selected), "affected days", sum(r["affected_days"] for r in selected))
    if publish:
        path = home / "weather-gaps.tsv"
        with path.open("x", newline="", encoding="utf8") as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            table.writeheader()
            table.writerows(rows)
        print(path, sha(path.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    a = parser.parse_args()
    run(a.root, a.publish)
