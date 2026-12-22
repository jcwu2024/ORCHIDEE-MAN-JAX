"""C1 continues the sealed B15 climate-only order without reassigning any previous site."""

import argparse
from pathlib import Path

import numpy as np

from . import bridge_expand as prior
from .compact_audit import sha
from .delivery_capture import verify
from .expand_teacher import load_sealed, publish
from .fit_water import scripts

BASE = prior.BASE
STUDY = prior.STUDY.parent / "scale"
OUTPUT = STUDY / "teacher"
TABLE = Path(__file__).with_name("BRIDGE_SCALE_CANDIDATES.tsv")
PLAN = Path(__file__).with_name("BRIDGE_SCALE_PROTOCOL.md")
PROTOCOL = "b45f3b5878fd6e86c0dd72099d7213aeb06ddea7cf1bfbbe6856ef27000ae5cd"
B15 = "c1c4af605dc9495136b725097084dfc31880c10f40bfe21f5d26fdced9c2bc88"
SOURCES = (*prior.SOURCES, "bridge_scale_roster")
COUNT = 16
LABEL_YEARS = prior.LABEL_YEARS
SEEDS = (43, 71)


def extend(plan):
    rows = plan["population"]
    values = {r["site"]: r["values"] for r in rows}
    prefix = plan["transfer"] + plan["order"]
    verify(
        len(values) == len(rows) == 56
        and len(plan["anchors"]) == 8
        and len(plan["transfer"]) == 4
        and len(plan["order"]) == 12
        and len(set(prefix + plan["anchors"])) == 24
        and set(values).isdisjoint(plan["excluded"]),
        "C1 original climate partition",
    )
    order, dist, mean, sd, z = prior.climate.rank(values, plan["anchors"], 16 + COUNT)
    verify(order[:16] == prefix, "C1 preserves all sixteen prior ranks")
    np.testing.assert_array_equal(mean, plan["population_mean"])
    np.testing.assert_array_equal(sd, plan["population_sd"])
    population = []
    for old in rows:
        site = old["site"]
        np.testing.assert_array_equal(z[site], old["standardized"])
        rank = order.index(site) + 1 if site in order else 0
        if rank > 16:
            verify(old["role"] == "candidate" and old["rank"] == 0 and old["distance"] is None, "C1 six-year station")
            population.append(dict(old, rank=rank, distance=dist[site], role="scale"))
        else:
            verify(old["rank"] == rank and old["distance"] == dist.get(site), "C1 retained original rank and distance")
            population.append(old)
    return population, order[16:]


def design(output):
    parent, digest, _ = prior.plan_contract(output.parent.parent / "expand" / "teacher")
    verify(digest == B15 and sha(PLAN) == PROTOCOL, "C1 frozen starting climate selection")
    population, order = extend(parent)
    return dict(
        parent,
        order=order,
        population=population,
        previous=parent["order"],
        protocol=PROTOCOL,
        parent=digest,
        source=scripts(SOURCES),
        table_parent=parent["table"],
    )


def plan_contract(output):
    output = Path(output)
    plan, stamp = load_sealed(output, "selection")
    expected = design(output)
    expected["table"] = sha(TABLE)
    verify(
        plan == expected and TABLE.read_text(encoding="utf8") == prior.previous.table(expected),
        "C1 changed climate or sources",
    )
    picked = {r["site"]: r for r in plan["population"] if r["role"] == "scale"}
    rows = [picked[k] for k in plan["order"]]
    verify(
        len(rows) == len(picked) == COUNT
        and [r["rank"] for r in rows] == list(range(17, 33))
        and set(picked).isdisjoint(plan["anchors"] + plan["previous"] + plan["transfer"] + plan["excluded"]),
        "C1 long candidates",
    )
    return plan, stamp, rows


def freeze(root):
    output = root / OUTPUT
    plan = design(output)
    text = prior.previous.table(plan)
    if TABLE.exists():
        verify(TABLE.read_text(encoding="utf8") == text, "C1 different ranking table")
    else:
        with TABLE.open("x", encoding="utf8", newline="\n") as f:
            f.write(text)
    plan["table"] = sha(TABLE)
    output.mkdir(parents=True, exist_ok=True)
    digest = publish(output, "selection", plan)
    _, stamp, rows = plan_contract(output)
    verify(digest == stamp, "C1 selection readback")
    return stamp, rows


if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    verify(args.root.resolve() == Path("E:/ORCHIDEE-MAN-JAX").resolve(), "C1 physical data root")
    key, rows = freeze(args.root)
    print(key, [(r["rank"], r["site"], r["pool"]) for r in rows], flush=True)
