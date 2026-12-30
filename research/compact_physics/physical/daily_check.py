"""Daily signed and absolute differences, stratified by *observed* GPP sign.

A partition of the accumulated flux discrepancies is not a counterfactual
rerun. Timing and source-identity checks precede each three-way comparison.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import verify

from ..global_validation import baseline, inventory
from ..renewal import records
from . import metrics, pairs, verification
from .route_audit import write_table
from .window_review import source

ORIGINAL = "4fd1154606b95ed8c442c081742df72f343555c2c3f21d4f2baf7486e9e3ffea"
FLUX = ("gpp", "npp", "maint", "growth")
COLUMNS = [0, 1, 4, 5]


def partition(now, other):
    """Return differences in the stated order. The logic uses >0, the older test uses ==0."""
    verify(
        now.shape == other.shape
        and now.ndim == 2
        and now.shape[1] == 4
        and len(now) > 0
        and np.isfinite(now - other).all(),
        "daily flux shape or values",
    )
    c, b = now[:, 0], other[:, 0]
    split = (c > 0) != (b > 0)
    zero = (c == 0) != (b == 0)
    d = now - other

    def first(v):
        return int(np.argmax(v) + 1) if np.any(v) else None

    item = dict(
        days=len(c),
        positive_switch=int(split.sum()),
        zero_switch=int(zero.sum()),
        now_positive_only=int(((c > 0) & split).sum()),
        other_positive_only=int(((b > 0) & split).sum()),
        either_negative=int(((c < 0) | (b < 0)).sum()),
        first_positive=first(split),
        first_zero=first(zero),
        first_flux=first((abs(d) > 1e-8).any(1)),
    )
    for j, name in enumerate(FLUX):
        delta = d[:, j]
        for mode, values in (("signed", delta), ("abs", abs(delta))):
            item[f"{name}_{mode}"] = float(values.sum())
            item[f"{name}_{mode}_different"] = float(values[split].sum())
            item[f"{name}_{mode}_same"] = float(values[~split].sum())
    return item


def original(campaign):
    meta = records.data(campaign / "original-01/index.json", ORIGINAL)
    verify(not meta["release"], "unexpected release")
    observations = defaultdict(list)
    for r in source(campaign / "original-01/daily.tsv", meta["tables"]["daily"]["sha"]):
        observations[(r["site"], int(r["year"]))].append(r)
    verify(
        set(observations)
        == {("181.0-097.0", 1983), ("181.0-097.0", 1984), ("185.0-097.0", 1968), ("231.0-115.0", 1962)},
        "Fortran coverage",
    )
    return observations


def native(site, records_by_year, annual, actual, full):
    """Compare observed Fortran daily means to the actual paper annual file before interpretation."""
    for (k, y), obs in sorted(records_by_year.items()):
        if k != site:
            continue
        offset = (y - 1961) * 365
        np.testing.assert_array_equal([int(r["day"]) for r in obs], np.arange(1, 366))
        np.testing.assert_array_equal([int(r["k"]) for r in obs], (offset + np.arange(1, 366)) * 48)
        frame = {s: np.array([[float(r[s + "_" + f]) for f in FLUX] for r in obs]) for s in "BCF"}
        baseline = frame["B"]
        for arm, ledger in (("C", actual), ("F", full)):
            np.testing.assert_array_equal(frame[arm], ledger[offset : offset + 365, COLUMNS])
        row = annual[y]
        verify(row["site"] == site and row["role"] == "train" and int(row["year"]) == y, "observation year")
        for arm in "CF":
            a = frame[arm]
            work = dict(site=site, year=y, arm=arm, other="observed_Fortran", **partition(a, baseline))
            for i, variable in enumerate(("GPP", "NPP")):
                paper = float(row[variable + "_paper"])
                limit = 1.0e-5 + 1.0e-3 * abs(paper)
                verify(
                    a[:, i].mean() == float(row[variable + ("_mean" if arm == "C" else "_JAX")]),
                    "annual trajectory changed",
                )
                work[variable + "_paper"] = paper
                work[variable + "_limit"] = limit
                work[variable + "_observed_delta"] = baseline[:, i].mean() - paper
                work[variable + "_arm_delta"] = a[:, i].mean() - paper
                work[variable + "_arm_ratio"] = work[variable + "_arm_delta"] / limit
            yield work


def timed(site, role, compact, other, pair):
    verify(
        compact.shape == other.shape == (18250, 10)
        and pair["columns"] == "10"
        and site == pair["site"]
        and role == pair["role"]
        and role in ("train", "dev"),
        "paired reference",
    )
    for y in (1961, 1996):
        i = (y - 1961) * 365
        item = partition(compact[i:, COLUMNS], other[i:, COLUMNS])
        if y == 1961:
            verify(
                item["zero_switch"] == int(pair["zero_mismatch"])
                and np.count_nonzero((abs(compact - other) > 1e-8).any(1)) == int(pair["over_days"]),
                "wrong daily alignment",
            )
        yield dict(
            site=site,
            role=role,
            arm="C",
            other="full_JAX",
            start=y,
            stop=2010,
            host=pair["platform"],
            weather_miss=int(pair["weather_years"]),
            matched=metrics.flag(pair["matched"]),
            C_paper=metrics.flag(pair["compact_paper"]),
            F_paper=metrics.flag(pair["native_paper"]),
            **item,
        )


def run(check, pin, dest):
    campaign = check.parent
    ix = records.data(check / "index.json", pin)
    verify(ix["producer"] == verification.PRODUCER and not ix["release"] and ix["plan"] == inventory.PLAN, "producer")
    folder = campaign / ix["folder"]
    packet = verification.checked(folder, ix["source"])
    verify(not packet["pilot"], "panel required")
    obs = original(campaign)
    native_rows = []
    outputs = {}
    old = campaign.parent / "20261228-compact-669"
    plan = records.data(old / "deploy/kit-01/population.json", inventory.PLAN)
    for role in ("train", "dev"):
        tables, _ = metrics.read(check / role, ix["groups"][role], role)
        index = {r["site"]: r for r in tables["pairs"] if r["columns"] == "10"}
        annual = defaultdict(dict)
        for r in tables["annual"]:
            if r["site"] in index:
                annual[r["site"]][int(r["year"])] = r
        rows = []
        for key, stamp, _, raw in verification.archives(folder, packet, role):
            if key not in index:
                continue
            pair = index[key]
            if key in pairs.READS:
                meta, _, full, _ = pairs.fresh(campaign / "paired-01", key)
            else:
                meta, full = baseline.native(old, plan["sites"][key])
            verify(
                meta["pin"] == pair["digest"] and stamp["status"] == "complete" and len(annual[key]) == 50,
                "mismatched daily source",
            )
            arr = raw["days"]
            rows.extend(timed(key, role, arr, full, pair))
            native_rows.extend(native(key, obs, annual[key], arr, full))
        verify(len(rows) == 2 * len(index), "missing daily match")
        if rows:
            outputs[role] = rows
    # Explicit gaps rather than silently replacing a missing producer with an older result.
    if native_rows:
        outputs["observed"] = native_rows
    expected = {(k, y, s) for k, y in obs for s in "CF"}
    missing = sorted(expected - {(r["site"], r["year"], r["arm"]) for r in native_rows})
    dest.mkdir()
    files = {k: dict(rows=len(v), sha=write_table(dest / (k + ".tsv"), v)) for k, v in outputs.items()}
    return records.write(
        dest / "index.json",
        records.encode(
            dict(
                producer=ix["producer"],
                files=files,
                original=ORIGINAL,
                verification=pin,
                not_compared=missing,
                release=False,
            )
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("check", type=Path)
    p.add_argument("pin")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(run(a.check.resolve(), a.pin, a.out.resolve()))
