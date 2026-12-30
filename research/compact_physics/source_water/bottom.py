"""Locate the bottom solution on the *inlet* conductivity line, without advancing water.

hydrol.f90 4183-4187, 4211-4214, 8271-8280, 8553-8559, 5979-5987,
6010-6048. Only the pinned unfrozen mineral warnings with unit bottom
factor and free drainage are covered. No new lookup is used in the solve.
"""

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory
from ..renewal import records
from . import evidence, guard, summary

REVIEW = "ecdbe22b2db9bddae2cd7b655128bfc43ecb9712c6dd5fa1fbbcb4e1a4c1f9d6"


def geometry(low, high, inlet, solved, slope, intercept, index):
    verify(
        all(map(math.isfinite, (low, high, inlet, solved, slope, intercept)))
        and 0 <= low < high
        and low <= inlet <= high
        and low <= solved <= high
        and slope > 0,
        "outside the observed profile",
    )

    def locate(theta):
        return min(50, int(1 + 50 * (theta - low) / (high - low)))

    verify(locate(inlet) == index, "incorrect incoming bin")
    left = low + (index - 1) * (high - low) / 50
    zero = -intercept / slope
    return dict(
        inlet_bin=index,
        solved_location=locate(solved),
        inlet=inlet,
        left=left,
        zero=zero,
        solved=solved,
        below_zero=zero - solved,
        slope=slope,
        intercept=intercept,
        linear_in_mm=(slope * inlet + intercept) / 48,
        implicit_mm=(slope * solved + intercept) / 48,
        crossed=solved < zero < left <= inlet,
    )


def read_group(home, proof, role):
    def rows(name):
        path = role + "/" + name + ".tsv"
        raw = inventory.pinned(home / "guard-review-01" / path, proof["files"][path])
        return list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))

    refs = [v for v in rows("local") if v["kind"] == "soil"]
    clocks = {(x["site"], int(x["k"])): x for x in refs}
    verify(len(clocks) == len(refs), "duplicate event")
    for status in rows("status"):
        key = status["site"]
        if key in evidence.GROUPS[0]:
            continue
        folder = home / "results" / "nine-01" / role / key
        m, pin = records.read(folder, guard.CODE, key, "nine", tables=False)
        verify(m["status"] == "complete" and pin == status["previous"], key)
        obs, tab = (records.load(folder, m, name) for name in ("events", "tables"))
        verify(tab["root_k"][0, -1] == 1 and not np.any(obs["ice"]), "profile")
        for i, k in enumerate(obs["clock"]):
            ref = clocks.pop((key, int(k)))
            j = int(obs["bin"][i, -1])
            a, b = (float(tab[name][j - 1, -1, 0]) for name in ("a_lin", "b_lin"))
            balance = obs["soil_balance"][i]
            verify(
                obs["a"][i] == a
                and obs["b"][i] == b
                and balance == float(ref["compact"])
                and j == int(ref["bin_bottom"])
                and obs["liquid"][i, -1] == obs["mc"][i, -1],
                "wrong solve input",
            )
            z = geometry(obs["mcr"][i], obs["mcs"][i], obs["mc"][i, -1], obs["tri"][i, -1], a, b, j)
            yield dict(
                site=key,
                **summary.clocks(k),
                usda=m["input"]["njsc"],
                **z,
                initial_mm=obs["init_drain"][i],
                final_mm=obs["corrected"][i],
                balance_mm=balance,
                cancel_mm=z["implicit_mm"] + balance,
                inlet_gap_mm=z["linear_in_mm"] - obs["init_drain"][i],
                source_gap_mm=z["implicit_mm"] - float(ref["implicit"]),
            )
    verify(not clocks, "unclaimed event")


def analyze(root, tag=None):
    home = root / inventory.ROOT / evidence.NEW
    proof = records.data(home / "guard-review-01/report.json", REVIEW)
    groups = {role: list(read_group(home, proof, role)) for role in summary.ROLES}
    verify(sum(map(len, groups.values())) == proof["rebuilt"], "event count")
    for role, rows in groups.items():
        print(
            role,
            len(rows),
            sum(x["crossed"] for x in rows),
            max(abs(x["cancel_mm"]) for x in rows),
            max(abs(x["inlet_gap_mm"]) for x in rows),
        )
    if tag is not None:
        verify(re.fullmatch("bottom-[0-9]{2}", tag), "label")
        out = home / tag
        out.mkdir()
        report = dict(script=sha(Path(__file__).read_bytes()), review=REVIEW, release=False, files={})
        for role, rows in groups.items():
            (out / role).mkdir()
            name = role + "/segments.tsv"
            report["files"][name] = summary.write_rows(out / name, rows)
        print("report", records.write(out / "report.json", records.encode(report)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--write")
    args = cli.parse_args()
    analyze(args.root.resolve(strict=True), args.write)
