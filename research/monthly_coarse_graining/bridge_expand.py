"""B15a. Extend the existing weather-only ranking and reserve its first four picks."""

import argparse
from pathlib import Path

import numpy as np

from . import bridge_reference_roster as previous
from . import scale2_roster as climate
from .compact_audit import sha
from .delivery_capture import verify
from .expand_teacher import load_sealed, publish
from .fit_water import scripts

BASE = previous.BASE
STUDY = BASE / "bridge_644ca7bf/expand"
OUTPUT = STUDY / "teacher"
TABLE = Path(__file__).with_name("BRIDGE_EXPAND_CANDIDATES.tsv")
PLAN = Path(__file__).with_name("BRIDGE_EXPAND_PROTOCOL.md")
PROTOCOL = "bda4dd7d594b07163623368fb66603d3a59ef19a16e7ef5256ce281345af8a6e"
REFERENCE = "1f901f5d84f14751212863402247ef76282bf6017b9bcad5a3334236bae3e7af"
SOURCES = ("bridge_expand", "bridge_reference_roster", "scale2_roster", "expand_teacher")
COUNT = 12
LABEL_YEARS = 24
SEEDS = (43, 71)


def extend(plan):
    rows = plan["population"]
    values = {row["site"]: row["values"] for row in rows}
    verify(
        len(values) == len(rows) == 56
        and len(plan["anchors"]) == 8
        and len(plan["order"]) == previous.COUNT
        and set(values).isdisjoint(previous.EXCLUDED),
        "B15a weather-only population",
    )
    order, dist, mean, scale, z = climate.rank(values, plan["anchors"], previous.COUNT + COUNT)
    verify(order[: previous.COUNT] == plan["order"], "B15a reserved four changed")
    np.testing.assert_array_equal(mean, plan["population_mean"])
    np.testing.assert_array_equal(scale, plan["population_sd"])
    selected = []
    for item in rows:
        site = item["site"]
        np.testing.assert_array_equal(z[site], item["standardized"])
        rank = order.index(site) + 1 if site in order else 0
        if 0 < rank <= previous.COUNT:
            verify(item["rank"] == rank and item["distance"] == dist[site], "B15a historical rank")
            role = "six_year_transfer"
        else:
            verify(item["rank"] == 0 and item["distance"] is None, "B15a historical remainder")
            role = "expand" if rank else ("anchor" if site in plan["anchors"] else "candidate")
        selected.append(dict(item, rank=rank, role=role, distance=dist.get(site)))
    return selected, order[previous.COUNT :]


def design(output):
    source, digest, _ = previous.plan_contract(output.parent.parent / "reference")
    verify(digest == REFERENCE and sha(PLAN) == PROTOCOL, "B15a protocol and reference lock")
    population, order = extend(source)
    return dict(
        source,
        source=scripts(SOURCES),
        protocol=PROTOCOL,
        reference=digest,
        table_parent=source["table"],
        population=population,
        order=order,
        transfer=source["order"],
        training_years=[1963, 1986],
        label_days=LABEL_YEARS * 365,
    )


def plan_contract(output):
    output = Path(output)
    plan, digest = load_sealed(output, "selection")
    expected = design(output)
    expected["table"] = sha(TABLE)
    verify(
        expected == plan and TABLE.read_text(encoding="utf8") == previous.table(plan),
        "B15a frozen climate selection or code changed",
    )
    rows = {row["site"]: row for row in plan["population"] if row["role"] == "expand"}
    chosen = [rows[k] for k in plan["order"]]
    verify(
        len(chosen) == len(rows) == COUNT
        and [r["rank"] for r in chosen] == list(range(5, 17))
        and set(rows).isdisjoint((*plan["excluded"], *plan["transfer"], *plan["anchors"])),
        "B15a coverage",
    )
    return plan, digest, chosen


def freeze(root):
    output = root / OUTPUT
    plan = design(output)
    content = previous.table(plan)
    if TABLE.exists():
        verify(TABLE.read_text(encoding="utf8") == content, "B15a changed candidate table")
    else:
        with TABLE.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(content)
    plan["table"] = sha(TABLE)
    output.mkdir(parents=True, exist_ok=True)
    digest = publish(output, "selection", plan)
    _, checked, chosen = plan_contract(output)
    verify(digest == checked, "B15a selection readback")
    return digest, chosen


if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    verify(args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "B15a data root")
    digest, chosen = freeze(args.root)
    print(digest, [(r["rank"], r["site"], r["pool"]) for r in chosen], flush=True)
