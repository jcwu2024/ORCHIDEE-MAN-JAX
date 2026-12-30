"""Read-only test of the active carbon boundary of two independent dry sites.

A live PFT14 organ is not a litter pool. Record state presence, not a guessed
soil budget; a zero December output does not establish process inactivity.
No driver evaluation, joined carry or network data are used here.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining.delivery_capture import SLOW, digest_state, verify

from ..renewal import records
from ..winter import paired
from . import annual_layout, metrics, packets, pairs, reference, station, verification
from .route_audit import write_table

LAYOUT = "166bd20b4e292fa5f0b8fd1a31271ce11477d6c9d3eb8a8e8d0d51d9a524438d"
PACKS = {
    "181.0-097.0": "7a056563f6e6674162e9fc8b1da9f56c213f8de5a86d7d869c18d9b546108bf1",
    "185.0-097.0": "440d81708edc6b5040f60210734baa93381187540f62053742d4417273961531",
}
# PFT axis after singleton site. Shape values here document actual writeback.
SLOTS = {
    "litter_above": (2, (1, 2, 14, 1)),
    "litter_below": (2, (1, 2, 14, 32, 1)),
    "carbon_32l": (2, (1, 3, 14, 32)),
    "DOC": (1, (1, 14, 32, 2, 7, 1)),
    "resp_hetero": (1, (1, 14)),
    "turnover_daily": (1, (1, 14, 12, 1)),
    "bm_to_litter": (1, (1, 14, 12, 1)),
    "altmax": (1, (1, 14)),
}


def storage(y, fields, descriptor, token):
    """Verify every named leaf, not just the fields likely to be nonzero."""
    raw = {k: v for k, v in fields.items() if k.startswith("leaf")}
    groups = annual_layout.unpack_fields(descriptor, raw, y)
    end = (y - 1960) * 17520
    observed = [int(annual_layout.cursor(raw["leaf" + str(i)])) for i in (0, 370, 371, 372)]
    verify(
        observed == [17519, end, 0, end - 17519] and int(fields["last.column.clock"]) == end,
        "unexpected native timestep",
    )
    verify(digest_state(SimpleNamespace(fields_by_component=groups)) == token, "native name, dtype or value")
    slow = groups[SLOW]
    s = np.r_[slow["biomass"][0, 13, :, 0], slow["age"][0, 13], slow["leaf_age"][0, 13], slow["leaf_frac"][0, 13]]
    np.testing.assert_array_equal(s, fields["last.column.plant.carbon"])
    out = {}
    for name, (axis, shape) in SLOTS.items():
        verify(slow[name].shape == shape, "wrong source field " + name)
        out[name] = np.take(slow[name], 13, axis=axis).ravel()
    return out


def inventory(snapshot, years):
    for name, (axis, shape) in SLOTS.items():
        data = np.stack([s[name] for s in snapshot])
        verify(len(years) == len(data) and np.isfinite(data).all(), "checkpoint data")
        yield dict(
            field=name,
            full_shape="x".join(map(str, shape)),
            pft_axis_0=axis,
            per_pft=data.shape[1],
            sample_years=len(data),
            start=years[0],
            stop=years[-1],
            nonzero_decembers=int(np.any(data != 0, axis=1).sum()),
            changed_decembers=int(np.any(data[1:] != data[:-1], axis=1).sum()),
            max_abs=np.max(abs(data)),
            signed_min=data.min(),
            signed_max=data.max(),
            compact="active.altmax"
            if name == "altmax"
            else ("daily_sum_only" if name in ("bm_to_litter", "turnover_daily") else "not_in_carry"),
        )


def gains(days, pools, start, stop):
    """Use Dec stocks, then the *following* daily ledger for that interval."""
    dates = range(1961, 2011)
    verify(start in dates and stop in dates and start < stop, "ordered December endpoints")
    a, b = start - 1961, stop - 1961
    diff = pools[b] - pools[a]
    groups = (("AGB", paired.ABOVE), ("BGB", paired.BELOW))
    result = {}
    for j, (target, where) in enumerate(groups):
        change = days[(b + 1) * 365 - 1, 2 + j] - days[(a + 1) * 365 - 1, 2 + j]
        np.testing.assert_allclose(change, 0.02 * diff[where].sum(), atol=1e-8, rtol=0)
        result[target] = change
    result.update({key: val for key, val in zip(paired.PARTS, diff, strict=True)})
    y = days[(a + 1) * 365 : (b + 1) * 365]
    verify(len(y) == (stop - start) * 365, "wrong interval")
    report = hybrid_run.audit(y, days[(a + 1) * 365 - 1, 6])
    result.update(
        report["sums"], death=y[:, 8].sum(), turnover=y[:, 9].sum(), establishment=y[:, 7].sum(), live=diff.sum()
    )
    result.update(
        ledger_residual=result["live"] - result["NPP"] - result["establishment"] + result["death"] + result["turnover"]
    )
    return result


def run(base, dest):
    descriptor = records.data(base / "deploy/annual-layout.json", LAYOUT)
    inventory_rows = []
    change = []
    seals = []
    for site, token in PACKS.items():
        folder = base / "paired-01" / site
        doc, full_days, pin = reference.readback(folder, pairs.CODE, site, False, metrics.NEW[site])
        verify(doc["through"] == 2010 and doc["job"] == "17805489", "actual reference")
        with station.bundle(
            base / "panel-01/train" / site / "column.zip", verification.PRODUCER, site, "train", expected=token
        ) as (c, read, _):
            reference.verify_origin(site, doc["input"], c)
            verify(c["job"] == "17806060" and c["status"] == "complete", "actual Compact")
            dec = read("dec")
            compact_days = read("history")["days"]
        extra = packets.state_parts(dec)
        verify(not any(tag in dec for tag in SLOTS) and "active.altmax" in extra, "changed compact carry")
        np.testing.assert_array_equal(dec["column.clock"], np.arange(1, 51) * 17520)
        records_by_year = []
        histories = []
        for y in range(1961, 2011):
            row = doc["years"][str(y)]
            arrays = reference.pkg.read_npz(folder / f"y-{y}.npz", row["file"])
            histories.append(arrays["last.column.plant.carbon"][:12])
            if y > 1961:  # 1961 uses a separate cold layout
                snapshot = storage(y, arrays, descriptor, row["final"])
                records_by_year.append(snapshot)
                np.testing.assert_array_equal(snapshot["altmax"][0], arrays["last.altmax"][1])
        inventory_rows.extend(dict(site=site, **r) for r in inventory(records_by_year, range(1962, 2011)))
        ledgers = {
            "compact": (compact_days, dec["column.plant.carbon"][:, :12]),
            "full": (full_days, np.stack(histories)),
        }
        for who, (daily, pools) in ledgers.items():
            verify(daily.shape == (18250, 10) and pools.shape == (50, 12), "half-century dimensions")
            gap = paired.stocks(pools, daily[364::365])
            seals.append(
                dict(
                    site=site,
                    source=who,
                    digest=token if who == "compact" else pin,
                    scope="columns" if who == "compact" else "native",
                    years=len(pools),
                    peak_AGB=gap[0],
                    peak_BGB=gap[1],
                    peak_gC=gap[2],
                )
            )
        for start, stop in (
            (1967, 1968),
            (1968, 1969),
            (1982, 1983),
            (1983, 1984),
            (1995, 2010),
            (2009, 2010),
            (1961, 2010),
        ):
            vals = {who: gains(daily, pools, start, stop) for who, (daily, pools) in ledgers.items()}
            vals["compact_minus_full"] = {k: v - vals["full"][k] for k, v in vals["compact"].items()}
            change.extend(dict(site=site, start=start, stop=stop, comparison=who, **v) for who, v in vals.items())
    dest.mkdir()
    rows = {
        key: dict(rows=len(v), sha=write_table(dest / (key + ".tsv"), v))
        for key, v in dict(fields=inventory_rows, changes=change, read=seals).items()
    }
    value = dict(files=rows, layout=LAYOUT, physics=verification.PRODUCER, released=False)
    return records.write(dest / "index.json", records.encode(value))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("new_folder", type=Path)
    args = p.parse_args()
    print(run(args.home.resolve(), args.new_folder.resolve()))
