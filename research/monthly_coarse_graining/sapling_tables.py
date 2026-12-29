"""Pair signed G2/G3 with F2/F3, keeping all station failures and the original denominators."""

import argparse
import json
import math
from pathlib import Path

from . import canopy_data as data
from . import replicate_tables as tb
from . import sapling_receive as rx
from . import succession_score as score
from .delivery_capture import sha, verify

STAGES = (2, 3)


def pair(name):
    s, arm, e = rx.EPOCHS[name]
    return f"s{s}-{arm}-F{e}", name


def records(old, review, epochs):
    hist, rows = tb.read_summary(old, "stations", "training")
    controls, pack, order = {}, {}, {}
    for name, (s, arm, e) in rx.EPOCHS.items():
        if e not in epochs:
            continue
        left, _ = pair(name)
        p = review / name
        r = pack[name] = json.loads((p / "verified.json").read_bytes())
        f = data.sealed(p / "fit/release", r["fit"])
        ev = data.sealed(p / "eval/release", r["eval"])
        cfg = f["config"]
        prior = tb.plan.history()["packages"][arm + f"-F{e}"] if s == 43 else hist["packages"][left]
        sr = tb.plan.schedule(f"F{e}")
        verify(
            r["seen"] == prior["seen"] == 363
            and r["seed"] == prior["seed"] == sr["seed"]
            and r["order"] == sha(data.encoded(sr["order"]))
            and cfg["order"] == sr["order"]
            and not f["pilot"]
            and f["runtime"]["checked"] == rx.PROOF
            and ev["binding"]["endpoint"] == r["fit"]
            and ev["tables"] == r["tables"]
            and ev["success"] == r["counts"]
            and f["adam"] == r["restored"]["adam"]
            and r["initial"] + r["updates"] == f["adam"]
            and f["coverage"] == sum(sr["order"], []),
            "order or terminal state",
        )
        if e == 2:
            verify(
                all(r[k] == prior[k] for k in ("initial", "start_weights", "parent"))
                and r["start_moments"] == prior["start_adam"],
                "not a matched F1 start",
            )
        else:
            prev = pack[name[:-1] + "2"]
            verify(
                r["parent"] == prev["fit"]
                and r["start_weights"] == prev["weights"]
                and r["start_moments"] == prev["moments"]
                and r["initial"] == prev["restored"]["adam"],
                "broken G2",
            )
        controls[left] = prior["fit"]
        values = tb.read(p / "eval/release/stations.tsv", ev["tables"]["stations"])
        verify(len(values) == 272 and {v["model"] for v in values} == {name}, "dev table")
        rows.setdefault("new", []).extend(values)
        trained = set(f["trained"])
        for i, sites in enumerate(sr["order"], 1):
            for site in sites:
                record = order.setdefault(site, dict(site=site))
                verify(
                    record.setdefault(f"batch_{e}", i) == i and (site in trained) == (str(i) not in r["failures"]),
                    "update coverage",
                )
                record[name] = int(site in trained)
    rows["stations"] = [r for r in rows["stations"] if r["model"] in controls] + rows.pop("new")
    rows["training"] = [r for r in rows["training"] if r["model"] in controls]
    for name, r in pack.items():
        rows["training"].append(
            dict(
                model=name,
                init=r["init"],
                arm=r["arm"],
                stage=r["stage"],
                seed=r["seed"],
                years=50,
                adam=r["restored"]["adam"],
                initial=r["initial"],
                seen=363,
                stations=r["stations"],
                updates=r["updates"],
                opportunities=91,
                loss=r["online_loss"],
                fit_s=r["fit_wall_s"],
                eval_s=r["eval_wall_s"],
                wall_batches_s=r["batch_s"],
                read_s=r["read_s"],
                rejected=",".join(r["failures"]),
                peak_mib=r["peak_mib"],
                station_days=r["stations"] * 18250,
            )
        )
        verify(sum(row[name] for row in order.values()) == r["stations"], "update count")
    verify(len(rows["training"]) == len(pack) * 2 and set(order) == set(tb.pool.pool()), "incomplete coverage")
    rows["coverage"] = [order[k] for k in sorted(order)]
    return rows, pack, controls


def summarize(stations, epochs):
    panels = tb.panel_index(stations)
    sets = {}
    tables = dict(metrics=[], changes=[], failures=[], losses=[])
    for (ref, mode), panel in panels.items():
        success = {name: {s for s, x in d.items() if x["ok"]} for name, d in panel.items()}
        if ref == "compact":
            for name in sorted(panel):
                for s in sorted(set(panel[name]) - success[name]):
                    row = panel[name][s]["info"]
                    tables["failures"].append(
                        {k: row[k] for k in ("model", "mode", "site", "soil", "block", "rejection", "first_clock")}
                    )
        for e in epochs:
            pairs = [pair(k) for k, v in rx.EPOCHS.items() if v[-1] == e]
            for left, right in pairs:
                if ref == "compact":
                    tables["losses"].append(
                        dict(
                            mode=mode,
                            before=left,
                            after=right,
                            lost=",".join(sorted(success[left] - success[right])),
                            gained=",".join(sorted(success[right] - success[left])),
                        )
                    )
            for both in (0, 1):
                valid = {
                    n: {s: x["values"] for s, x in panel[n].items() if x["values"] and (not both or x["both"])}
                    for p in pairs
                    for n in p
                }
                fixed = sorted(set.intersection(*(set(v) for v in valid.values())))
                for scope in ("fixed", "pair"):
                    for left, right in pairs:
                        common = fixed if scope == "fixed" else sorted(valid[left].keys() & valid[right].keys())
                        tag = f"{ref}/{mode}/{both}/{e}/{scope}" + ("/" + right if scope == "pair" else "")
                        verify(len(common) > 1 and sets.setdefault(tag, common) == common, "incomparable sites")
                        base = dict(reference=ref, mode=mode, both=both, epoch=e, scope=scope, n=len(common))
                        for name, other in ((left, right), (right, left)):
                            values = score._summary([valid[name][s] for s in common])
                            tables["metrics"].append(
                                dict(
                                    **base,
                                    model=name,
                                    against=other,
                                    success=len(success[name]),
                                    paired=len(valid[name]),
                                    **values,
                                )
                            )
                        for key in score.ERRORS:
                            delta = score._change(common, valid[left], valid[right], key)
                            verify(delta["improved"] + delta["worse"] + delta["tied"] == len(common), "change counts")
                            tables["changes"].append(dict(**base, before=left, after=right, metric=key, **delta))
    return tables, sets


def audit(tables, packages, sets):
    """Independently recompute mean and single-station influence from unrounded rows."""
    d = {(r["reference"], r["mode"], r["model"], r["site"]): r for r in tables["stations"]}
    for r in tables["changes"]:
        ref, mode, m = r["reference"], r["mode"], r["metric"]
        key = f"{ref}/{mode}/{r['both']}/{r['epoch']}/{r['scope']}"
        if r["scope"] == "pair":
            key += "/" + r["after"]
        stations = sets[key]
        vals = [float(d[ref, mode, r["after"], s][m]) - float(d[ref, mode, r["before"], s][m]) for s in stations]
        total = math.fsum(vals)
        n = len(vals)
        for calc, estimate in (
            ("delta", total / n),
            ("drop_min_delta", (total - max(vals)) / (n - 1)),
            ("drop_max_delta", (total - min(vals)) / (n - 1)),
        ):
            verify(math.isclose(r[calc], estimate, abs_tol=1.0e-10, rel_tol=0), "mean or sensitivity")
    for r in tables["metrics"]:
        if r["model"] in packages:
            verify(r["success"] == packages[r["model"]]["counts"][r["mode"]], "success/68")


def render(old, review, dest, epochs=STAGES):
    verify(epochs in ((2,), STAGES), "registered epochs")
    tables, packages, controls = records(old, review, epochs)
    closed, sets = summarize(tables["stations"], epochs)
    tables.update(closed)
    audit(tables, packages, sets)
    dest.mkdir(parents=True)
    pins = {k: tb.save(dest / (k + ".tsv"), rows) for k, rows in tables.items()}
    doc = dict(
        campaign=rx.plan.TAG,
        execution=rx.EXECUTION,
        proof=rx.PROOF,
        protocol=rx.train.CONTRACT,
        epochs=epochs,
        old=tb.pool.digest(old / "summary.json"),
        controls=controls,
        packages=packages,
        panels=sets,
        tables=pins,
    )
    rx.write_once(dest / "summary.json", doc)
    print(len(packages), len(tables["stations"]), len(sets), tb.pool.digest(dest / "summary.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "review", "dest"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--midpoint", action="store_true")
    a = p.parse_args()
    render(a.old, a.review, a.dest, (2,) if a.midpoint else STAGES)
