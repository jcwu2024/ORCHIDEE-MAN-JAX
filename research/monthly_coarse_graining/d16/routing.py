"""Public D16 metadata verification and station routing. No search or fallback to legacy packets."""

import argparse
import re
from pathlib import Path

from ..delivery_capture import verify
from . import access, epoch, packets, windows

LABELS = ("batch-01", "batch-02")
FIRST = "7b17861afad126434e68e9bec36b98fdbea71d71fb68647445f9469b91d5e8c0"
PLAN = "7b7e3ad1e586d08baf504026badd7ab8a363e688c649774922c8051964b124ff"
SUPPLY = "ae77446289848694b960aa9a84760dd8f1148e14009e6750c48431c5088b5fdf"


def publication(path, pin):
    """Only call with the public joint index or a fixed, named public batch."""
    verify(re.fullmatch("[0-9a-f]{64}", pin), "index digest")
    data = access.signatures(path, pin)
    verify((path.parent / "index.sha256").read_text(encoding="ascii").strip() == pin, "index seal")
    access.check_id(data, "production")
    verify(
        data["plan"] == PLAN
        and data["production_sha256"] == SUPPLY
        and data["root"] == access.REMOTE.as_posix()
        and data["fit_authorized"] is False,
        "unrecognized D16 production plan",
    )
    return data


def part_check(part, label, rows, intended):
    """An attempt may miss stations. A signed station may not miss or borrow windows."""
    sites = part["sites"]
    verify(
        label == part["label"]
        and part["expected"] == len(intended)
        and sites.keys() <= intended <= rows.keys()
        and part["missing"] == sorted(intended - sites.keys())
        and set(part["errors"]) <= set(part["missing"])
        and re.fullmatch("[0-9a-f]{40}", part["code"])
        and part["job"].isdigit(),
        "batch scope",
    )
    if sites:
        access.catalog(part, rows, probe=False)
    for s, item in sites.items():
        verify(
            item["path"] == f"{label}/shards/{s}.zip"
            and item["job"] == part["job"]
            and item["status"] == "complete"
            and item["technical"] is True
            and item["independent_certified"] is False
            and item["fit_authorized"] is False
            and [w["first"] for w in item["windows"]] == list(windows.YEARS),
            "incomplete or misplaced station",
        )
        for w in item["windows"]:
            verify(
                w["role"] == item["role"]
                and w["technical"] is True
                and w["fit_authorized"] is False
                and w["prefix"] == f"{w['first']}/"
                and all(type(w["flags"][k]) is bool for k in packets.FLAGS),
                "window provenance",
            )
            access.technical(w)


def joint(path, pin, rows):
    """Open three independently sealed public indexes, with no access to a station ZIP."""
    index = publication(path, pin)
    refs = index.get("attempts", [])
    verify(
        [ref["label"] for ref in refs] == list(LABELS)
        and refs[0]["index_sha256"] == FIRST
        and index["expected"] == len(rows)
        and index["independent_certified"] is False
        and refs[0]["job"] != refs[1]["job"]
        and index["assembly_code"] == refs[1]["code"],
        "joint release required",
    )
    remaining = set(rows)
    parts, route = {}, {}
    for label, ref in zip(LABELS, refs, strict=True):
        part = publication(path.parent / "batches" / label / "index.json", ref["index_sha256"])
        part_check(part, label, rows, remaining)
        verify(
            ref["job"] == part["job"]
            and ref["code"] == part["code"]
            and ref["accepted"] == len(part["sites"])
            and ref["missing"] == len(part["missing"])
            and ref["rank_alerts"] == len(part["failed_ranks"]),
            "batch summary",
        )
        for s, row in part["sites"].items():
            verify(s not in route and index["sites"].get(s) == row, "joint station is not its signed original")
            route[s] = label
        remaining.difference_update(part["sites"])
        parts[label] = part
    verify(route.keys() == index["sites"].keys() and index["missing"] == sorted(remaining), "joint membership")
    return index, parts, route


class JointStore:
    """A single training population. Use the collector of each station, never the merger, for packet checks."""

    kind = "production"

    def __init__(self, path, pin, public, usage):
        index, parts, route = joint(path, pin, public)
        verify(usage.keys() <= public.keys() and set(usage.values()) <= {"train", "evaluate"}, "usage")
        self.public, self.usage, self.index = public, usage, index["sites"]
        self.lineage = dict(
            attempts=index["attempts"], assembly_code=index["assembly_code"], plan=PLAN, production_sha256=SUPPLY
        )
        self.station_store = {}
        for label, part in parts.items():
            subset = {s: use for s, use in usage.items() if route.get(s) == label}
            if subset:
                store = packets.Store(access.REMOTE, part, public, subset, probe=False)
                self.station_store.update(dict.fromkeys(subset, store))

    def read(self, site, first, *, use):
        verify(site in self.station_store and use == self.usage[site], "unavailable station or wrong permission")
        return self.station_store[site].read(site, first, use=use)


def coverage(idx, pin, rows):
    """Historical origin counts only. No new grouping, targets, statistics or model computation."""
    history = {}
    for role in access.PUBLIC:
        candidates = {s for s, row in rows.items() if row["role"] == role}
        sites = candidates.intersection(idx["sites"])
        eligible = [sum(not access.technical(w) for w in idx["sites"][s]["windows"]) for s in sites]
        n = len(windows.YEARS) * len(sites)
        history[role] = dict(
            candidates=len(candidates),
            received=len(sites),
            missing=len(candidates) - len(sites),
            all_windows_pass=sum(i == len(windows.YEARS) for i in eligible),
            partial_pass=sum(0 < i < len(windows.YEARS) for i in eligible),
            no_pass=eligible.count(0),
            published_windows=n,
            within_flag_domain=sum(eligible),
            restricted=n - sum(eligible),
        )
    return dict(
        provider=idx["source_id"],
        physical=idx["physical"],
        index_sha256=pin,
        release=idx.get("label", "joint"),
        plan=idx["plan"],
        public=access.PUBLIC,
        collectors=idx.get("attempts") or [{k: idx[k] for k in ("label", "job", "code")}],
        historical=history,
        fit_authorized=False,
        shards_opened=0,
        statistics_frozen=False,
        updates=0,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rosters", required=True, type=Path)
    p.add_argument("--index-sha", required=True)
    p.add_argument(
        "--first-only", action="store_true", help="Inspect only the signed first delivery, never for training"
    )
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    base = a.rosters.resolve(strict=True)
    rows = access.roster(base)
    directory = base / "teacher"
    if a.first_only:
        verify(a.index_sha == FIRST, "first digest")
        idx = publication(directory / "batches" / LABELS[0] / "index.json", a.index_sha)
        part_check(idx, LABELS[0], rows, set(rows))
    else:
        idx, _, _ = joint(directory / "index.json", a.index_sha, rows)
    proof = coverage(idx, a.index_sha, rows)
    verify(a.out.parent.resolve(strict=True) == base / "consumer" and not a.out.exists(), "new consumer receipt only")
    with a.out.open("xb") as f:
        f.write(epoch.encode(proof))
    verify(a.out.read_bytes() == epoch.encode(proof), "metadata receipt readback")
    print(proof["release"], proof["historical"])


if __name__ == "__main__":
    main()
