"""C1 admission and independent reference access for the next sixteen climate ranks."""

from pathlib import Path

from . import bridge_expand_data as previous
from . import bridge_scale_roster as roster
from . import bridge_scale_teacher as teacher
from .delivery_capture import verify

SELECTION = "dd7f38b2efae875e6002777bb04b69a826385fcf19ea2f4b536cf4553929f998"
PARENT = "aa14b7678f5e009dfadcc4c819e2c3375d21f5965dc2442ad47b4dc1b9d15a1d"
ARMS = previous.ARMS


def check_slots(plan, rows, summary):
    entries = summary["rows"]
    order = plan["order"]
    verify(
        summary["selection"] == SELECTION
        and plan["parent"] == previous.SELECTION
        and summary["denominator"] == len(rows) == len(entries) == len(set(order)) == roster.COUNT == 16
        and [r["site"] for r in rows] == [r["site"] for r in entries] == order
        and [r["rank"] for r in rows] == list(range(17, 33))
        and len(plan["anchors"]) == 8
        and len(plan["previous"]) == 12
        and len(plan["transfer"]) == 4
        and len(set(order + plan["anchors"] + plan["previous"] + plan["transfer"] + plan["excluded"])) == 42
        and plan["training_years"] == [1963, 1986]
        and plan["forecast_years"] == [1987, 2010]
        and plan["label_days"] == previous.DAYS == 8760,
        "C1 records must preserve ranks, short sites and training years",
    )
    n = 0
    for row, entry in zip(rows, entries, strict=True):
        ok = entry["status"] == "admitted"
        verify(
            entry["rank"] == row["rank"]
            and entry["selection"] == SELECTION
            and entry["status"] in teacher.engine.TERMINAL
            and ("training" in entry) == ("input" in entry) == ok
            and type(entry["physical_verified"]) is bool
            and entry["physical_verified"] == ("physical_attempt" in entry) == ("control" in entry),
            "C1 failed admissions keep the original six years",
        )
        if not ok:
            continue
        n += 1
        verify(
            entry["physical_verified"]
            and entry["physical_case"] == entry["case"]
            and entry["input"] == entry["attempt"] == entry["physical_attempt"]
            and entry["training"] == {k: entry[k] for k in ("site", "case", "report", "arms")}
            and set(entry["arms"]) == set(ARMS)
            and entry["arm_status"] == dict.fromkeys(ARMS, "admitted"),
            "C1 requires verified control and five complete training arms",
        )
    verify(
        n == summary["counts"]["admitted"]
        and n >= 8
        and summary["admitted_arms"] == len(ARMS) * n
        and summary["planned_arms"] == 80,
        "C1 requires at least eight newly admitted long records",
    )


def accepted(root, rehash=False):
    folder = Path(root) / roster.OUTPUT
    plan, selection, rows = roster.plan_contract(folder)
    receipt, digest = teacher.engine.load_sealed(folder, "expand-reference")
    with teacher.binding():
        verify(
            selection == SELECTION and teacher.engine.summary(folder, rows, selection, rehash=rehash) == receipt,
            "C1 changed teacher or climate selection",
        )
    check_slots(plan, rows, receipt)
    return receipt, digest


def augment(root, inputs20, years20):
    """All old records persist. Only the 24-year, five-arm label paths are added."""
    root = Path(root)
    folder = root / roster.OUTPUT
    plan, selection, rows = roster.plan_contract(folder)
    summary, digest = accepted(root)
    groups, table, evidence = inputs20
    old = set(plan["anchors"] + plan["previous"])
    verify(
        selection == SELECTION
        and evidence["expansion"] == PARENT
        and len(old) == 20
        and len(years20) == 58
        and list(years20) == list(groups["expanded"])
        and years20 == {s: 24 if s in old else 6 for s in groups["expanded"]}
        and {s for s, y in table if y == 24} == old
        and set(plan["transfer"] + plan["order"]) <= set(years20)
        and all((s, y) in table and (s, 6) in table for s, y in years20.items()),
        "C1 unchanged B15 58-site and 20-long catalog",
    )
    paths, years = dict(table), dict(years20)
    for row, entry in zip(rows, summary["rows"], strict=True):
        site = row["site"]
        verify(years[site] == 6 and (site, 24) not in paths, "C1 overlap")
        previous.check_short(root, row, paths[site, 6])
        if entry["status"] != "admitted":
            continue
        source = folder / entry["input"]
        expected = teacher.engine.attempt_path(folder, row, len(entry["attempts"]))
        verify(
            source == expected
            and source.resolve().is_relative_to((folder / "sites" / site).resolve())
            and source.resolve().is_relative_to(folder.resolve()),
            "C1 training path",
        )
        paths[site, 24] = ("new_long", source, source, entry["training"])
        years[site] = 24
    return (groups, paths, dict(evidence, scale_teacher=digest)), years, digest


def load_input(root, site, ident):
    """Forecast-only access to the original 48-year physical control of one registered site."""
    from . import bridge_expand_times as times

    folder = Path(root) / roster.OUTPUT
    plan, selection, rows = roster.plan_contract(folder)
    verify(selection == SELECTION and site in plan["order"], "C1 registered physical site")
    i = plan["order"].index(site)
    summary, _ = teacher.engine.load_sealed(folder, "expand-reference")
    check_slots(plan, rows, summary)
    row = summary["rows"][i]
    with teacher.binding():
        record, digest = teacher.engine.validate_site(folder, rows[i], selection, rehash=False)
    verify(dict(record, receipt_sha256=digest) == row, "C1 physical site release changed")
    row_sha = times.row_digest(row)
    if not row["physical_verified"]:
        return None, None, dict(status=row["status"], reason=row.get("reason"), row_sha=row_sha)
    path = times.attempt_path(folder, site, row)
    physical, stamp = teacher.engine.load_sealed(path, "physical")
    teacher.engine.validate_physical(path, rows[i], physical, rehash=True)
    control = row["control"]
    verify(
        stamp == row["physical_receipt"]
        and physical["case"]["case"] == row["physical_case"]
        and times.close(physical, row["checks"])
        and times.close(physical["control"], control)
        and control["last_clock"] == times.long.END_CLOCK
        and times.sha(path / "control" / site / "run.json") == control["receipt"],
        "C1 physical control changed",
    )
    data, origin, weather = times.package.load(
        path / "cases" / site, ident, times.long.long_panel.PHYSICS, learned=False
    )
    static, state, params, days, weights, norm = data
    verify(
        weights is None
        and norm is None
        and origin["case"] == row["physical_case"]
        and [r["year"] for r in weather["years"]] == list(range(1963, 2011)),
        "C1 physical 48-year case",
    )
    target = times.package.read_npz(path / "control" / site / "daily.npz", control["daily"])
    case = times.shared_data.Case(
        static, state, params, times.interval(days, int(state.clock), 0, times.long.DAYS), origin
    )
    times.long.verify_case(case, target)
    proof = dict(
        status=row["status"],
        physical=True,
        row_sha=row_sha,
        attempt=str(path),
        physical_receipt=stamp,
        case=row["physical_case"],
        control=control,
    )
    return case, target, proof
