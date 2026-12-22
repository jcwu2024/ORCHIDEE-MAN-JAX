"""B15 training-only extension of the original six-year and eight-long-site catalog."""

from pathlib import Path

import numpy as np

from . import bridge_expand as study
from . import bridge_expand_reference as reference
from . import training_catalog as catalog
from . import training_replay as replay
from .delivery_capture import verify

SELECTION = "c1c4af605dc9495136b725097084dfc31880c10f40bfe21f5d26fdced9c2bc88"
DAYS = 365 * study.LABEL_YEARS
ARMS = tuple(catalog.ARMS)


def check_slots(plan, rows, summary):
    entries = summary["rows"]
    verify(
        summary["selection"] == SELECTION
        and summary["denominator"] == len(rows) == len(entries) == len(set(plan["order"])) == study.COUNT
        and [r["site"] for r in rows] == [r["site"] for r in entries] == plan["order"]
        and set(plan["order"]).isdisjoint((*plan["anchors"], *plan["transfer"], *plan["excluded"]))
        and plan["training_years"] == [1963, 1986]
        and plan["label_days"] == DAYS == 8760,
        "B15 registered training slots",
    )
    for row, entry in zip(rows, entries, strict=True):
        verify(
            entry["rank"] == row["rank"]
            and entry["selection"] == SELECTION
            and entry["status"] in reference.TERMINAL
            and ("training" in entry) == ("input" in entry) == (entry["status"] == "admitted"),
            "B15 failed slot must keep its six-year record",
        )
        if entry["status"] == "admitted":
            training = entry["training"]
            verify(
                entry["physical_verified"] is True
                and entry["physical_case"] == entry["case"]
                and entry["input"] == entry["attempt"] == entry["physical_attempt"]
                and training == {key: entry[key] for key in ("site", "case", "report", "arms")}
                and set(training["arms"]) == set(ARMS)
                and entry["arm_status"] == dict.fromkeys(ARMS, "admitted"),
                "B15 requires a verified control and all five labels",
            )
    n = sum(r["status"] == "admitted" for r in entries)
    verify(
        n == summary["counts"]["admitted"]
        and n >= 4
        and summary["admitted_arms"] == len(ARMS) * n
        and summary["planned_arms"] == 60,
        "B15 fewer than four admitted new stations or wrong arm count",
    )


def accepted(root, rehash=False):
    folder = Path(root) / study.OUTPUT
    plan, selection, rows = study.plan_contract(folder)
    receipt, digest = reference.load_sealed(folder, "expand-reference")
    verify(
        selection == SELECTION and reference.summary(folder, rows, selection, rehash=rehash) == receipt,
        "B15 changed reference or selection",
    )
    check_slots(plan, rows, receipt)
    return receipt, digest


def check_short(root, row, entry):
    kind, path, labels, short = entry
    verify(
        kind == short["pool"] == row["pool"]
        and path.resolve() == labels.resolve() == reference.labels.source_path(root, row)
        and short["status"] == "admitted"
        and all(short[key] == row[key] for key in ("site", "case", "case_receipt", "arms"))
        and short["report"] == row["label_run"]
        and short["receipt"] == row["label_receipt"],
        "B15 original six-year provenance",
    )


def augment(root, inputs, years, summary, digest):
    """Return copies for the same 58 stations. Only admitted new slots gain a 24-year window."""
    root = Path(root)
    folder = root / study.OUTPUT
    plan, selection, rows = study.plan_contract(folder)
    verify(
        selection == SELECTION and reference.load_sealed(folder, "expand-reference") == (summary, digest),
        "B15 expansion changed",
    )
    check_slots(plan, rows, summary)
    groups, table, evidence = inputs
    paths = dict(table)
    updated = dict(years)
    verify(
        list(years) == list(groups["expanded"])
        and len(years) == 58
        and years == {s: 24 if s in plan["anchors"] else 6 for s in groups["expanded"]}
        and {s for s, y in paths if y == 24} == set(plan["anchors"])
        and len(plan["anchors"]) == 8
        and all((s, y) in paths and (s, 6) in paths for s, y in years.items()),
        "B15 original 58-site and eight-long training catalog",
    )
    for row, entry in zip(rows, summary["rows"], strict=True):
        site = row["site"]
        verify(years.get(site) == 6 and (site, 24) not in paths, "B15 extra station overlap")
        check_short(root, row, paths[site, 6])
        if entry["status"] != "admitted":
            continue
        source = folder / entry["input"]
        expected = reference.attempt_path(folder, row, len(entry["attempts"]))
        verify(
            source == expected
            and source.resolve().is_relative_to((folder / "sites" / site).resolve())
            and source.resolve().is_relative_to(folder.resolve()),
            "B15 training path",
        )
        paths[site, 24] = ("new_long", source, source, entry["training"])
        updated[site] = 24
    return (groups, paths, dict(evidence, expansion=digest)), updated


def check_prefix(short, long):
    """Compare the actual trainer's inputs and supervision, including discrete day fields."""
    import jax

    # The first three entries (static site, restart and arm parameters) do not carry a time axis.
    initial = replay.compare_tree(short[:3], long[:3])

    def cut(x):
        verify(x.shape[0] == DAYS, "B15 training array must end in 1986")
        return x[:2190]

    prefix = replay.compare_tree(short[3:], jax.tree.map(cut, long[3:]))
    check = replay.summarize([initial, prefix])
    verify(check["pass_all"] and check["max_abs"] <= replay.ATOL, "B15 changed six-year prefix")
    return check


def pilot_inputs(dataset, site):
    verify(site in dataset.extended, "B15 pilot station must be long")
    checks = {}
    for arm in ARMS:
        small = dataset.coupled(site, arm, 6)
        full = dataset.coupled(site, arm, 24)
        verify(int(full[1].clock) == 35040 and int(full[3].end_clock[-1]) == 455520, "B15 training clock")
        np.testing.assert_array_equal(full[3].end_clock, 35040 + 48 * np.arange(1, DAYS + 1))
        checks[arm] = check_prefix(small, full)
    return checks
