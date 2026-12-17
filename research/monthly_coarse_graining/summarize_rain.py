"""Read back the 40 complete comparison years and verify two CPU endpoints."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from .audit_v6 import DIFF, EDGES, SITES, digest, require, write_csv
from .water_interface import archived_year


def cpu_check(root, archive):
    centre = root / "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/multisite/109/centre"
    raw = (centre / "states.pkl").read_bytes()
    require(digest(raw) == "e873d792d55cdd9163267fa4600fb8fddcba2a77636d1bce81a5bd425eeedc52", "109 CPU centre")
    result = (centre / "result.json").read_bytes()
    require(digest(result) == "af9242076ebe0b947956bfcb277fb9d95c3cfc7d1f862b36c688ce0224702938", "109 CPU results")
    states = pickle.loads(raw)["states"][1:]
    data = json.loads(result)
    require(data["site"] == SITES[1] and data["year"] == 1962 and data["initial_clock"] == 17520, "clock")
    _, _, contract, z, fields = archived_year(root, archive, 1, 1962)
    (item,) = [k for k in contract["state_leaves"] if k["key"] == DIFF + ".humrel"]
    checks = []
    for i, (s, r) in enumerate(zip(states, data["days"], strict=True), 1):
        f = s.fields_by_component
        root_weights = np.asarray(f["hydrol_previous_step_state"]["nroot"])[0, -1]
        water = np.asarray(f[DIFF]["humrel"])[0, -1]
        require(r["valid"] and r["source_end"] == 17520 + i * 48, "source clock")
        errors = dict(
            root_abs=abs(root_weights - fields["nroot"][i]).max(),
            humrel_abs=abs(water - z["state_trajectory"][i, item["stop"] - 1]),
            gpp_abs=abs(r["values"]["GPP"] - fields["GPP"][i - 1]),
        )
        require(max(errors.values()) < 1e-10, "109 daily endpoint")
        checks.append(dict(day=i, **errors))
    require(len(checks) == 2, "CPU duration")
    return checks


def compare(a):
    years = np.array([j for j in range(1962, 2005) if j not in (1989, 1990, 1991)])
    np.testing.assert_array_equal(a["year"], np.repeat(years, 365))
    np.testing.assert_array_equal(a["day"], np.tile(np.arange(1, 366), len(years)))
    require((a["site"] == SITES[1]).all(), "site")
    x = a["actual"]
    entry = np.roll(a["only_layer"], 1)
    entry[a["day"] == 1] = -1
    shallow = entry == 2
    np.testing.assert_array_equal(a["shallow_entry"], shallow)
    special = np.isin(a["year"], np.unique(a["year"][shallow]))
    starts = (365 * np.arange(len(years))[:, None] + EDGES[:-1]).ravel()
    use_block = np.repeat(shallow[starts], np.tile(np.diff(EDGES), len(years)))
    np.testing.assert_array_equal(a["month_start"], np.where(use_block, a["block"], a["daily"]))
    groups = dict(all=np.ones(len(x), bool), affected_years=special, other_years=~special)
    groups.update({f"entry_{k}": entry == k for k in np.unique(entry)})
    rows = []
    for group, keep in groups.items():
        scale = 100 / x[keep].sum()
        for k in ("daily", "flat", "block", "conditional", "conditional_flat", "month_start"):
            e = (a[k] - x) * keep
            rows.append(
                dict(
                    group=group,
                    case=k,
                    days=int(keep.sum()),
                    years=len(np.unique(a["year"][keep])),
                    bias_pct=scale * e.sum(),
                    daily_abs_pct=scale * abs(e).sum(),
                    monthly_abs_pct=scale * abs(np.add.reduceat(e, starts)).sum(),
                    annual_abs_pct=scale * abs(e.reshape(-1, 365).sum(1)).sum(),
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "archive", "input", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    rows = compare(np.genfromtxt(args.input / "days.csv", delimiter=",", names=True, encoding="utf8", dtype=None))
    check = cpu_check(args.root, args.archive)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "groups.csv", rows)
    write_csv(args.output / "cpu_check.csv", check)
