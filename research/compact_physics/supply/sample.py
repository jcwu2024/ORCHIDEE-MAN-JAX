"""Receipt-only finite panel. Never integrate, pair, unpack a restart or issue training products."""

import csv
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from ..atlas import source
from ..readiness import inventory, registry
from . import protocol as p

MAIN = Path("outputs/reviews/main-physics-20261228/teacher-release-readiness")
MAIN_SUMS = "cfd8e2c040ce02c6ac1fd5aaac9cd382d26bc8402b567283271ca54f50aec2ca"
MAIN_SHA = "a57fcb5ae6dab444445e0435f08b706c409e9e2e"
PREVIOUS = {
    "summary-01/sites": "bf1329400b92de5b128a3ba46155a0bba136dd0bbc48d0e3a1d623bb80873844",
    "inventory-02/inputs": "5720afd53ad5d55aa90f729fc13b9e5da153938e9ed98a35d22914f27d7fd099",
    "reference-01/daily": "14659b22fda4abcbe5288d8f852fc3832ea4b6d199c89462fb3817fec98e95af",
    "panel-01/panel": "74f7fafb45435cf13b2e4f30acc4bfddd726ffd235acd32feb6675eb190fb69d",
}
PRIORITY = ("267.0-109.0", "275.0-105.0", "075.0-111.0", "269.0-113.0", "273.0-103.0", "067.0-115.0")


@cache
def main_checksums(root):
    b = (root / MAIN / "SHA256SUMS").read_bytes()
    verify(sha(b) == MAIN_SUMS, "updated main review")
    return {name: pin for pin, name in (row.split("  ", 1) for row in b.decode().splitlines())}


def reviewed(root, name):
    b = (root / MAIN / name).read_bytes()
    verify(sha(b) == main_checksums(root)[name], "review artifact " + name)
    return b


def previous(root, key):
    b = (root / registry.HOME / (key + ".tsv")).read_bytes()
    return registry.unique(registry.table(b, PREVIOUS[key]))


def purpose(action, route, method):
    """Advisory only. Preserve both original verdicts. Research-only precedes day-only."""
    if action == "isolate" or route.startswith("isolate_") or route == "separate_attributed":
        return "isolate"
    if action == "compact_labels":
        verify(route == "full_biomass_reference", "missing main comparison")
        return "strict_view"
    if action == "full_daily":
        verify(route == "full_biomass_reference", "unresolved daily use")
        return "research_only" if method else "daily_only"
    verify(action == "pending" and not method, "unknown delivery path")
    return "pending"


def merge(train, old, full, paper, panel):
    verify(train.keys() == old.keys() == paper.keys() and len(train) == 451, "membership")
    verify(set(panel) <= full.keys() <= train.keys(), "foreign reference")
    rows = []
    for s, line in sorted(old.items()):
        note, ref, audit = paper[s], full.get(s, {}), panel.get(s, {})
        method = audit.get("pair") == "failed" and audit["d7_stocks"] == audit["d7_processes"] == "True"
        kind = purpose(line["action"], note["route"], method)
        verify(
            note["full_pin"] == ref.get("reference", "") and line["last_update"] == train[s]["last_update"],
            "different full trajectory or split " + s,
        )
        if s in full:
            verify(
                ref["days"] == "18250"
                and ref["continuous_labels"] == "False"
                and note["full_source"] == "archived_28d",
                "different reference coverage",
            )
        if note["route"] == "full_biomass_reference":
            verify(note["full_annual_in"] == "200" and note["full_series_in"] == "4", "paper coverage")
        rows.append(
            dict(
                site=s,
                usda=line["usda"],
                d9=line["d9"],
                last_update=line["last_update"],
                original_action=line["action"],
                compact=line["compact"],
                strict=line["strict"],
                process_view=line["process_view"],
                original_next=line["next_step"],
                paper_route=note["route"],
                historical_c108=note["C108"],
                first_open=note["first_C108_open"],
                full_annual=note["full_annual_in"],
                full_series=note["full_series_in"],
                full_pin=note["full_pin"],
                reference_path=ref.get("source", ""),
                platform=ref.get("platform", ""),
                full_labels=0,
                pair=audit.get("report", ""),
                research_budget=int(method),
                advice=kind,
                in_fourteen=int(s in p.STATIONS),
                registered=0,
                assimilation=0,
            )
        )
    return rows


def anchors(root, cases):
    data = list(csv.DictReader(reviewed(root, "interface/five-year-anchors.csv").decode().splitlines()))
    out = {}
    for s, ref in cases.items():
        items = [x for x in data if x["site"] == s]
        verify([int(x["start"]) for x in items] == list(range(1961, 2011, 5)), "missing window " + s)
        for i, x in enumerate(items):
            verify(
                x["reference"] == ref["reference"]
                and int(x["clock"]) == 87600 * i
                and int(x["after_clock"]) == 87600 * i + 48
                and int(x["previous_leaves"]) == (373 if i else 0)
                and int(x["day1_leaves"]) == 373
                and float(x["start_minus_previous"]) == 0,
                "window link",
            )
        out[s] = items[7]["packet"]
    return out


def screen(root, case, meta):
    home = root / source.OUT / meta["early_probe"]
    r = store.sealed(home, meta["early_pin"])[0]
    x = r["sites"][case.site]
    verify(
        r["physics"] == source.PHYSICS
        and not r["usable_for_restart"]
        and r["diagnostic"]
        and r["snapshot"] == source.PIN
        and r["split"] == source.SPLIT
        and x["forward_completed"]
        and x["through"] == 2010
        and x["reference"] is None
        and x["input"] == case.pins["input"]
        and x["identity"] == case.identity
        and list(x["years"]) == list(map(str, store.YEARS)),
        "screen identity",
    )
    verify(
        not experiment.git(
            "diff",
            "--name-only",
            r["commit"],
            registry.RC,
            "--",
            "jax_orchidee",
            registry.BASE,
            "research/compact_physics/phase_scan.py",
            "research/compact_physics/transition.py",
        ),
        "changed physical solver",
    )
    y = x["years"]
    a = np.array(x["end"])
    np.testing.assert_array_equal(a, y["2010"]["stocks"])
    net = a - y["1995"]["stocks"]
    return dict(
        earlier=meta["early_probe"],
        earlier_pin=meta["early_pin"],
        observed_negative_days=x["negative_gpp"],
        observed_zero_days=x["zero_gpp"],
        min_K=x["minimum_K"],
        AGB=a[0],
        BGB=a[1],
        net15_AGB=net[0],
        net15_BGB=net[1],
        **{k: sum(v["stats"][k] for v in y.values()) for k in ("thermal_steps", "hydro_steps", "surface_steps")},
        **x["audit"]["closure"],
    )


def case_row(db, ledger, s, item, anchor, meta):
    case = p.origin(db, ledger, s)
    w = case.weather
    verify(case.pins["input"] == meta["old_inputs"] and w["paper"]["deck"] == meta["old_deck"], "input binding")
    verify(
        [float(meta[k]) for k in registry.AXES] == w["paper"]["parameter_readback"]
        and float(meta["arjv"]) == w["paper"]["arjv"],
        "nominal parameters",
    )
    folder = case.paths["input"]
    # File counts and logical lengths are for transfer planning, not content verification.
    files = [f for f in folder.iterdir() if f.is_file()]
    row = dict(
        site=s,
        usda=w["njsc"],
        d9=meta["d9"],
        advice=item["advice"],
        C108=item["historical_c108"],
        first_open=item["first_open"],
        prior_strict=meta["prior_strict"],
        input_source=folder.relative_to(db.root).as_posix(),
        input_report=case.pins["input"],
        initial=w["initial"],
        deck=w["paper"]["deck"],
        identity=case.identity,
        input_files=len(files),
        input_bytes=sum(f.stat().st_size for f in files),
        **{k: meta[k] for k in (*registry.AXES, "arjv")},
        old_year=meta["old_year"],
        old_doy=meta["old_doy"],
        old_gpp=meta["old_gpp"],
        full_report=item["full_pin"],
        full_1995=anchor.get(s, ""),
        full_annual=item["full_annual"],
        full_series=item["full_series"],
        new_pair="not_run",
        new_labels="not_verified",
        registered=0,
    )
    if s in p.EIGHT:
        ref = case.ref
        verify(case.pins["native"] == item["full_pin"] and item["platform"] == "Windows", "unrelated reference")
        proof = source.checked(case.paths["native"] / "1995/year.json", ref["years"]["1995"])
        verify(proof["final"] == anchor[s] and proof["last_clock"] == 613200, "1995 handoff")
        verify(sha((case.paths["native"] / "1995/final.pkl").read_bytes()) == anchor[s], "1995 archive")
        _, rows = p.archived(s)
        row.update(
            reference_files=rows["native"]["files"],
            reference_bytes=rows["native"]["bytes"],
            old_pair=case.pins["pairs"],
            old_over_days=case.legacy["daily"]["over_days"],
            old_bad_years=len(case.legacy["invalid_years"]),
            work="cross_platform_then_cold_pair",
        )
    else:
        verify(not item["full_pin"] and meta["compact_2010"] == "1", "missing gap")
        if meta["d9"] == "negative_gpp":
            event = store.sealed(db.home / "domain" / s, ledger[s]["domain_pin"])[0]
            verify(
                event["gpp"] < 0
                and event["reasons"] == ["negative_gpp"]
                and event["before"]["valid"]
                and event["after"]["valid"]
                and event["after"]["leaf"] > 0,
                "different earlier event",
            )
            row.update(
                old_event=ledger[s]["domain_pin"],
                old_clock=event["clock"],
                old_npp=event["npp"],
                old_leaf=event["after"]["leaf"],
                old_min=event["after"]["minimum"],
            )
        row.update(
            **screen(db.root, case, meta),
            priority=1 + PRIORITY.index(s),
            work="risk_review" if item["advice"] == "isolate" else "independent_native_and_cold_pair",
        )
    return row


def counts(rows):
    return {
        k: dict(Counter(r["advice"] for r in rows if k == "all" or r["last_update"] == k)) for k in ("all", "1", "0")
    }


def run(args, r):
    db, ledger = p.prepare(args, r)
    versions = json.loads(reviewed(args.root, "version.json"))["identity"]
    for key in ("main", "C108"):
        v = versions[key]
        verify(experiment.git("rev-parse", v["commit"] + ":jax_orchidee") == v["physical"], "main revision")
    verify(
        versions["main"]["commit"] == MAIN_SHA
        and versions["main"]["physical"] == source.PHYSICS
        and versions["C108"]["physical"] != source.PHYSICS,
        "wrong full model",
    )
    notes = registry.unique(
        [
            x
            for x in csv.DictReader(reviewed(args.root, "decision-matrix.csv").decode().splitlines())
            if x["role"] == "train"
        ]
    )
    old, meta, full, panel = (previous(args.root, k) for k in PREVIOUS)
    table = merge(ledger, old, full, notes, panel)
    anchor = anchors(args.root, full)
    targets = [x for x in table if x["in_fourteen"]]
    rows = [case_row(db, ledger, item["site"], item, anchor, meta[item["site"]]) for item in targets]
    verify(
        len(rows) == 14 and sum(x["observed_negative_days"] for x in rows if x["site"] in p.SIX) == 11, "panel changed"
    )
    r.update(
        review=MAIN_SUMS,
        versions=versions,
        previous=PREVIOUS,
        rows=inventory.write(args.output / "reuse.tsv", table),
        sample=inventory.write(args.output / "fourteen.tsv", rows),
        advice=counts(table),
        fourteen=counts(targets),
        verified_1995=list(p.EIGHT),
        signed_daily_reference_count=len(full),
        inputs_bytes=sum(x["input_bytes"] for x in rows),
        inputs_files=sum(x["input_files"] for x in rows),
        ref_bytes=sum(int(x.get("reference_bytes", 0)) for x in rows),
        ref_files=sum(int(x.get("reference_files", 0)) for x in rows),
    )
    print(r["fourteen"], r["advice"])
    p.finish(db)


if __name__ == "__main__":
    experiment.execute(run)
