"""CPU-light checks against compact archived tables, no JAX import or simulation."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from ..d17 import c_config, route, split
from ..d17.split import require, sha
from ..d18 import eval_pins
from . import loss_reference, plan, selection, spec


def table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def read(path):
    r = json.loads(path.read_bytes())
    require(sha(route.encode(r["payload"])) == r["sha256"], "signature " + str(path))
    return r["payload"]


def inputs(root, design):
    groups = split.groups()
    pool = set(groups["train"])
    config = (design / "d19.json").read_bytes()
    require(json.loads(config) == spec.SPEC and sha(config.replace(b"\r\n", b"\n")) == spec.PIN, "design file")
    home = (root / "d18_fit_01/evidence/run-01").resolve()
    v, _ = eval_pins.weights(home, 2, groups["validation"])
    archive = eval_pins.signed(home, "validation-02.json")["results"]
    control = selection.baseline(archive)
    cfg = eval_pins.signed(home, "binding.json")
    require(
        cfg["scale"] == c_config.binding()
        and cfg["split"] == split.PIN
        and cfg["teacher"] == route.BIND
        and cfg["stats"] == spec.BASE["norm_sha256"],
        "lying parent contract",
    )
    raw = (root / "d17_20261231/fit-c-01/evidence/normalization.json").read_bytes()
    n = json.loads(raw)
    keys = sorted((s, y) for s in pool for y in route.YEARS)
    require(
        sha(raw) == spec.BASE["norm_sha256"]
        and n["keys"] == list(map(list, keys))
        and not n["unsupported"]
        and n["split"] == split.PIN
        and n["norm"][1][1] == spec.LOSS["sigma_q_day"],
        "D17 scales or source",
    )
    orders = []
    for epoch in range(1, 5):
        blocks = plan.order(epoch)
        require(
            sorted(k for b in blocks for k in b) == keys
            and all(len(b) == (32 if i < 160 else 23) for i, b in enumerate(blocks)),
            "station coverage",
        )
        orders.append(
            dict(epoch=epoch, pin=plan.PINS[epoch - 1], steps=len(blocks), windows=len(keys), tail=len(blocks[-1]))
        )
    loss_reference.check()
    target = [[loss_reference.lr(i)[k] for k in ("inherited", "new")] for i in range(1, 681)]
    dif = float(abs(np.asarray([spec.rates(i) for i in range(1, 681)]) - target).max())
    require(dif < 1e-18, "schedule")
    return dict(
        source_design=sha(config),
        design_lf=spec.PIN,
        split=split.PIN,
        parent=spec.BASE["weight_sha256"],
        original_width=int(v.size),
        normalized_by=sha(raw),
        humidity_day=n["norm"][1][1],
        old_definition=c_config.PIN,
        sigma_h=spec.LOSS["sigma_h_day"],
        inherited_scales=len(c_config.SCALE),
        control=control,
        orders=orders,
        max_rate_error=dif,
    )


def leaf_audit(tables, design):
    """Training rows only. Annual means are computed from 365 entering LAI values in D18-01."""
    pool = set(split.groups()["train"])
    years = set(range(1961, 2011))
    path = tables / "annual_process.tsv.gz"
    values = {}
    for row in table(path):
        if row["group"] != "train" or row["epoch"] != "2":
            continue
        key = row["site"], int(row["year"])
        require(key[0] in pool and key[1] in years and key not in values, "unassigned or duplicate LAI")
        values[key] = float(row["teacher_LAI"]), float(row["model_LAI"])
    require(len(values) == 26750 and len(pool) == 535, "LAI denominator")
    x = np.asarray([[values[s, y] for y in sorted(years)] for s in sorted(pool)])
    require(np.isfinite(x).all() and x.min() >= 0, "LAI data")
    data = np.log1p(x[:, :, 0])
    ref = {int(row["first"]): row for row in table(design / "lai_train.tsv")}
    blocks = []
    for i, year in enumerate(route.YEARS):
        a = data[:, i * 5 : i * 5 + 5]
        sd = float(a.std(ddof=0))
        np.testing.assert_allclose(sd, [spec.SIGMA[i], float(ref[year]["log1p_sd"])], rtol=1e-14)
        y = np.log1p(x[:, i * 5 : i * 5 + 5, 1])
        rho = float(loss_reference.rho_z((y - a) / sd).mean())
        np.testing.assert_allclose(rho, float(ref[year]["loss_age_2"]), rtol=1e-12)
        blocks.append(dict(start=year, n=int(a.size), sigma=sd, loss=rho))
    return dict(
        annual_source=sha(path.read_bytes()),
        n=len(values),
        stations=len(pool),
        global_sd=float(data.std()),
        blocks=blocks,
    )


def pilot(control, tables):
    physics = read(control / "r82-physics/physics.json")
    parity = read(control / "r82-parity/parity.json")
    f = read(control / "r83-forecast/forecast.json")
    require(all(r["design"] == spec.PIN for r in (physics, parity, f)), "wrong pilot definition")
    require(
        parity["keys"] == [[s, 1961] for s in spec.CASES]
        and parity["published"] == 0
        and parity["gaps"]["weight"] < 1e-9
        and parity["gaps"]["loss"] < 1e-9
        and parity["gaps"]["events"] == 0,
        "old objective control",
    )
    for (s, y), receipt in zip(parity["keys"], parity["receipts"], strict=True):
        require(
            [r["receipt"] for r in physics["blocks"] if (r["site"], r["first"]) == (s, y)] == [receipt["receipt"]],
            "parity teacher",
        )
    case = f["case"]
    require(case == spec.CASES[0] and f["results"]["strict"] == 1 and f["results"]["training_probe"], "control case")
    scores = f["results"]
    report = scores["rows"][case]

    def rows_for_case(name):
        return [r for r in table(tables / name) if r["epoch"] == "2" and r["site"] == case and r["group"] == "train"]

    rows = sorted(rows_for_case("annual.tsv"), key=lambda r: int(r["year"]))
    require([int(r["year"]) for r in rows] == list(range(1961, 2011)), "50 years first to last")
    gaps = {}
    for tag, prefix in (("predicted", "model"), ("reference", "teacher")):
        y = np.array([[float(row[prefix + "_" + k]) for k in ("AGB", "BGB")] for row in rows])
        gaps[tag] = np.max(np.abs(y - report[tag]), axis=0).tolist()
        require(max(gaps[tag]) <= (1e-6 if tag == "predicted" else 1e-12), "50-year gap")
    variables = {r["variable"]: r for r in rows_for_case("process_by_site.tsv.gz")}
    kin = dict(
        gpp="GPP",
        npp="NPP",
        lai="LAI",
        h="supply",
        q="qsurf",
        root_k="root_temp",
        roots="roots",
        us="uptake",
        mc="moisture",
        transpiration="transpiration",
        runoff="runoff",
    )
    process = {}
    for k, name in kin.items():
        prev = variables[name]
        cur = scores["process"][k]
        require(cur["n"] == int(prev["days_layers"]), "observation count")
        process[k] = max(abs(cur[j] - float(prev[j])) for j in ("mae", "bias"))
        require(process[k] <= 1e-7, "changed process " + k)
    for x in ("h", "q"):
        require(sum(scores["process"][x + p]["n"] for p in ("_lit", "_dark")) == 876000, "lit split")
    return dict(
        annual_gap=gaps,
        process_gap=process,
        strict=scores["strict"],
        training_id=case,
        end=report["predicted"][-1],
        teacher_end=report["reference"][-1],
        peak=report["peak"],
        physics=physics["days"],
        parity=parity,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    p.add_argument("design", type=Path)
    args = p.parse_args()
    out = args.campaign.resolve()
    root = out.parent
    tables = root / "d18_eval_01/tables"
    control = out / "receipts/controls/outputs/research/hybrid-d19-fit-01"
    results = inputs(root, args.design)
    results["lai"] = leaf_audit(tables, args.design)
    results["sample"] = pilot(control, tables)
    raw = (json.dumps(results, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()
    dest = out / "audit.json"
    if dest.exists():
        require(dest.read_bytes() == raw, "artifact changed")
    else:
        with dest.open("xb") as f:
            f.write(raw)
    print("passed", results["lai"]["n"], results["control"]["score"], results["sample"]["annual_gap"], sha(raw))


if __name__ == "__main__":
    main()
