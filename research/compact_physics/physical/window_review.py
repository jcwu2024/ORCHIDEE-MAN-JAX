"""Recheck actual source-timed windows without launching a model or exposing any teacher."""

import argparse
import csv
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..renewal import records
from . import observe, packets, station, windows
from .route_audit import write_table

READ = "44bfcc2e79b2bb7eec43abaa8e4af348b36b7bbb2f9d91ab141fc5971cac6838"
TRIAL = "6764a1b043f0fef151ff7d1437d72dcc9b6a07c3c80bc8aaa0bca1dff499ffd4"
OLD = {
    observe.DRY: "ba78081589a020ea792d7947c4b65c8a64a3594a6a226fb8fca03ad7b9b2c276",
    observe.SNOW: "ae96a4757a9847cf4bdadbfb13bf58922ccb5e37df0feebfcc765b3436d951d3",
}
THERMAL = "76c7374680c33208a079f6bee9f711cdd0ee48b6c78960e1a2fabb8ba228ed3e"
MASK = "2cd491d7c400fe89adcbf68a9e2b11cc3ed68134df1671ad5cabaa692e7ea4e6"


def source(path, pin):
    raw = path.read_bytes()
    verify(sha(raw) == pin, "unpinned prior")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t"))


def cases(root):
    path = root / "pilot-03"
    trial = records.data(path / "read-0.json", TRIAL)
    docs = records.data(path / "rank-0/report.json", trial["report"])
    verify(trial["ok"] and not trial["release"] and len(docs["results"]) == 3, "pilot evidence")
    for seal in docs["results"]:
        verify(seal["code"] == trial["code"] and seal["key"] in trial["keys"], "pilot producer")
        yield path / "train" / seal["key"], seal
    checks = records.data(root / "views-03/read.json", READ)
    for name, view in checks["results"].items():
        base = root / ("views-02" if name == observe.SNOW else "views-03") / name
        verify(view["verified"] and not checks["release"], "views control")
        seal = records.data(
            base / "seal.json",
            observe.SNOW_SEAL
            if name == observe.SNOW
            else "c04144c498b8fa51d1699264f0d530e8c3562b4b0a65c5c4954ce07f63b25416",
        )
        verify(seal["archive"] == view["archive"] and seal["key"] == name, "view seal")
        yield base, seal


def check_prefix(read, log, path):
    """Compare equal spans. Prior files cover 50 years and this view covers only two."""
    key = log["key"]
    before = records.data(path / "run.json", OLD[key])
    old = before["input"]
    for k, item in log["input"].items():
        if k != "days_digest":
            verify(item == (old[k][:2] if k == "weather" else old[k]), "source inputs differ " + k)
    out = {}
    for n, count in (("history", 730), ("jan", 2), ("dec", 2), ("first", None)):
        original = records.load(path, before, n)
        if count is not None:
            original = {k: a[:count] for k, a in original.items()}
        out[n] = records.tree_signature(read(n)) == records.tree_signature(original)
    return out


def validate_window(log, read, clock):
    obs = read("steps-" + str(clock))
    packet = read("packet-" + str(clock))
    record = log["windows"][str(clock)]
    cut = clock % 48
    verify(record["zero_change"] and not any(r["bits_different"] for r in record["checks"].values()), "window changed")
    verify(packet["dt"] == 1800 and packet["k"] == clock and packet["usda"][0] == log["input"]["njsc"], "window header")
    for fld in ("istp", "dayno"):
        np.testing.assert_array_equal(packet[fld], obs[fld])
    for fld in ("Snowf", "weather", "rain_mm", "snow_mm"):
        np.testing.assert_array_equal(packet["met." + fld], obs[fld])
    np.testing.assert_array_equal(obs["active_moisture"][:cut], packet["active_moisture"])
    state = packets.take(packet, "state")
    extra = packets.state_parts(state)
    verify(len(state) == 70 and len(extra) == 25 and obs["weather"].shape == (48, 14), "new packet layout")
    for target, column in (
        ("liquid", "liquid"),
        ("frozen", "frozen"),
        ("column.fast.soil.soil.mc", "mc"),
        ("column.fast.soil.soil.us", "us"),
        ("column.fast.soil.soil.roots", "roots"),
        ("column.fast.humrel", "exit_humrel"),
    ):
        np.testing.assert_array_equal(state[target], obs[column][cut - 1])
    row = {
        k: record[k]
        for k in (
            "clock",
            "cut",
            "prior",
            "end",
            "annual",
            "snow_mm",
            "snow_depth_m",
            "ice_mm",
            "actual_ice",
            "supply",
            "snowfall_mm",
            "rain_mm",
            "snow_rate_max",
            "root_reset",
            "zero_change",
        )
    }
    row.update(
        site=log["key"],
        code=log["code"],
        checks=len(record["checks"]),
        dynamic=len(state),
        extra=len(extra),
        snow_steps=int(np.sum(obs["Snowf"] > 0)),
        snow_only=int(np.sum((obs["Snowf"] > 0) & (obs["rain_mm"] == 0))),
        wet=int(obs["active_moisture"].sum()),
        packet_bytes=log["files"]["packet-" + str(clock)]["bytes"],
        day_bytes=log["files"]["steps-" + str(clock)]["bytes"],
        teacher=False,
    )
    row.update(
        {k: float(np.max(abs(obs[k]))) for k in ("soil_balance", "snow_balance", "combined_balance", "energy_balance")}
    )
    return row, obs


def trace(cases, table, mask):
    result = []
    for src in table:
        key = src["site"]
        k, level = int(src["k"]), int(src["level"])
        j = (k - 1) % 48
        item = cases[key, (k - 1) // 48]
        field = src.get("field", "shumdiag")
        verify(item["istp"][j] == k and j + 1 == int(src["step"]), "wrong source phase")
        observed = item[field][j, level - 1]
        ref, old = map(float, (src["native"], src["compact"]))
        limit = 1e-8 + 1e-10 * abs(ref)
        check = bool((observed > 0) != (ref > 0)) if mask else bool(abs(observed - ref) > limit)
        verify(check and observed == old, "stored failure changed")
        if not mask:
            verify(float(src["limit"]) == limit, "different thermal gate")
        row = dict(
            site=key,
            field=field,
            k=k,
            layer=level,
            native=ref,
            legacy=old,
            observed=observed,
            first_input_snow=bool(item["Snowf"][j] > 0),
            gap=observed - ref,
            limit=limit,
            mask_only=mask,
            above=abs(observed - ref) > limit,
            sign_change=(observed > 0) != (ref > 0),
        )
        if mask:
            verify(level == 1 and item["roots"][j, 0] == 0 and item["us"][j, 0] == 0, "mask effect changed")
            row.update(root=item["roots"][j, 0], us=item["us"][j, 0], sink=item["rootsink"][j, 0])
        else:
            row.update(same_before=float(src["same_gap"]), self_before=float(src["self_gap"]))
        result.append(row)
    return result


def audit(root, output):
    edge = root.parent / "20261230-source-water/thermal-read-01"
    earlier = root.parent / "20261229-candidate-95/results/probes-01/train"
    totals, steps, series = {}, [], {}
    with patch.dict(windows.CUTS, observe.cuts()):
        for folder, seal in cases(root):
            key = seal["key"]
            with station.bundle(folder / "column.zip", seal["code"], key, "train", expected=seal["archive"]) as (
                log,
                read,
                _,
            ):
                verify(
                    log["status"] == "probe"
                    and not log["release"]
                    and not log["teacher"]
                    and sha(records.encode(log)) == seal["receipt"],
                    "prototype",
                )
                station.inspect(log, read, pilot=True)
                cuts = windows.CUTS[key]
                totals[key] = dict(
                    cuts=len(cuts),
                    archive=seal["archive"],
                    producer=seal["code"],
                    prior=check_prefix(read, log, earlier / key) if key in OLD else None,
                    shared_days=sum("reused_annual_observation" in rec for rec in log["window_replay"].values()),
                )
                for k in cuts:
                    row, day = validate_window(log, read, k)
                    steps.append(row)
                    series[key, k // 48] = day
    cells = trace(series, source(edge / "cells.tsv", THERMAL), False)
    masks = trace(series, source(edge / "wet-mask.tsv", MASK), True)
    verify(len(cells) == 78 and len(masks) == 18 and len(steps) == 31 and len(totals) == 5, "missing windows")
    output.mkdir()
    data = dict(
        cases=totals,
        clocks=write_table(output / "windows.tsv", steps),
        labels=write_table(output / "original-failures.tsv", cells + masks),
        teacher=False,
        release=False,
    )
    return records.write(output / "index.json", records.encode(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(audit(args.campaign.resolve(), args.output.resolve()))
