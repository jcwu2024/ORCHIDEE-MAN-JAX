"""Read the trajectory losses of the paired six-year repeats, without re-running or choosing weights."""

import argparse
import csv
import json
import math
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import fmean

from .network_receipts import PHYSICS, digest, validate

BLOCKS = Path(__file__).with_name("SCALING_CANDIDATES.tsv")
LIST_SHA = "dc01e5a5c27ea3f0d1fb008aff512c65b7bad3c34471a8a195d02460340e0611"
ARMS = ("base", "vc90", "vc110", "slow_minus", "slow_plus")
TASKS = {"core29": 29, "expanded": 58}
FAMILIES = ("m48", "m96", "attention", "timescale")
SEEDS = (17, 43, 71)


def read_table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def geography():
    rows = read_table(BLOCKS)
    blocks = {r["site"]: (r["block_lon_index"], r["block_lat_index"]) for r in rows}
    core = {r["site"] for r in rows if r["pool"] == "existing"}
    validate(
        digest(BLOCKS) == LIST_SHA and len(blocks) == len(rows) and len(core) == len({blocks[s] for s in core}) == 29,
        "training blocks changed",
    )
    return core, blocks


def epoch_stats(steps, sites, core, blocks):
    losses = {}
    for step in steps:
        for sample in step["examples"]:
            key = tuple(sample["key"])
            parts = sample["parts"]
            validate(
                key not in losses
                and sample["years"] == 6
                and len(parts) == 15
                and all(math.isfinite(v) and v >= 0 for v in parts),
                "repeated or invalid trajectory",
            )
            carbon, aux = fmean(parts[:5]), fmean(parts[5:])
            validate(math.isclose(sample["loss"], carbon + aux, abs_tol=1e-12, rel_tol=1e-12), "objective has changed")
            losses[key] = (sample["loss"], carbon, aux)
    validate(set(losses) == set(product(sites, ARMS)), "incomplete five-arm epoch")
    site_means = {s: tuple(fmean(col) for col in zip(*(losses[s, k] for k in ARMS), strict=True)) for s in sites}
    by_block = defaultdict(list)
    for s, v in site_means.items():
        by_block[blocks[s]].append(v)
    averaged = [tuple(fmean(col) for col in zip(*items, strict=True)) for items in by_block.values()]
    row = dict(
        updates=len(steps),
        clipped=sum(s["norm"] > 1.0 for s in steps),
        examples=len(losses),
        blocks=len(averaged),
        update_cpu_s=math.fsum(s["cpu_s"] for s in steps),
    )
    for prefix, items in (
        ("station", list(site_means.values())),
        ("block", averaged),
        ("original", [v for s, v in site_means.items() if s in core]),
        ("added", [v for s, v in site_means.items() if s not in core]),
    ):
        for i, name in enumerate(("loss", "carbon", "aux")):
            row[prefix + "_" + name] = fmean(a[i] for a in items) if items else None
    return row


def history(record, task, seed, core, blocks):
    sites = record["contract"]["years"]
    validate(
        record["physics"] == PHYSICS
        and record["mode"] == "short"
        and record["network"]["seed"] == seed
        and record["roster"]["group"] == "train"
        and len(sites) == TASKS[task]
        and core <= sites.keys()
        and set(sites.values()) == {6}
        and {blocks[s] for s in sites} == {blocks[s] for s in core}
        and record["components"][:5] == ["daily_flux", "monthly_flux", "annual_flux", "stocks", "endpoints"],
        "wrong six-year run or training domain",
    )
    steps = (len(sites) * 5 + 1) // 2
    validate(len(record["history"]) == record["completed"] == 10 * steps, "training run incomplete")
    for epoch in range(1, 11):
        start = (epoch - 1) * steps
        batch = record["history"][start : start + steps]
        validate(
            all(r["epoch"] == epoch and r["step"] == i for i, r in enumerate(batch, start + 1)), "wrong update sequence"
        )
        yield dict(epoch=epoch, **epoch_stats(batch, sites, core, blocks))


def collect(folder):
    seal = json.loads((folder / "complete.json").read_bytes())
    for key, name in (("run", "run.json"), ("overview", "overview.tsv"), ("learning", "learning.tsv")):
        validate(digest(folder / name) == seal[key], "changed seed evidence")
    summary = json.loads((folder / "run.json").read_bytes())
    validate(summary["scope"] == "all", "full set of repeats needed")
    folders = {v: Path(k) for k, v in summary["proof"].items()}
    core, blocks = geography()
    overview = read_table(folder / "overview.tsv")
    learning = read_table(folder / "learning.tsv")

    def key(r):
        return r["family"], r["task"], int(r["seed"])

    reports = {key(r): r["joint_report"] for r in overview}
    expected = {(*key(r), int(r["epoch"])): float(r["mean_example_loss"]) for r in learning}
    validate(
        set(reports) == set(product(FAMILIES, TASKS, SEEDS))
        and len(set(reports.values())) == 24
        and len(overview) == 48
        and {(key(r), r["backend"]) for r in overview} == set(product(reports, ("strict", "signed")))
        and all(reports[key(r)] == r["joint_report"] for r in overview)
        and len(learning) == len(expected) == 240,
        "duplicate or incomplete grid",
    )
    for (family, task, seed), ident in reports.items():
        path = folders[ident]
        raw = (path / "run.json").read_bytes()
        validate(
            sha256(raw).hexdigest() == json.loads((path / "complete.json").read_bytes())["run"] == ident,
            "changed training history",
        )
        for item in history(json.loads(raw), task, seed, core, blocks):
            value = expected[family, task, seed, item["epoch"]]
            validate(math.isclose(item["station_loss"], value, rel_tol=1e-12, abs_tol=1e-12), "epoch loss mismatch")
            yield dict(family=family, task=task, seed=seed, **item, joint_report=ident)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("summary", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    records = list(collect(args.summary))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(len(records), digest(args.output))
