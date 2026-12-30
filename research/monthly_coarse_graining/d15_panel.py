"""D15. Read recovered tables; never evaluate checkpoints or impute biomass on failed stations."""

import argparse
import itertools
from pathlib import Path
from statistics import fmean, median

from . import d15_plan as plan
from . import replicate_tables as tables
from . import succession_score as score
from .delivery_capture import verify
from .succession_receive import write_once

KEYS = ("compact", "native")
MODES = ("strict", "signed")
BASES = {f"{a}-{k}": tuple(f"s{s}-{a}-{k}" for s in (43, 17, 71)) for k in ("F3", "G3") for a in ("intraday", "m96")}
HIST = sum(BASES.values(), ())
PRIMARY = BASES["intraday-F3"]
ROSTER = set(plan.data.plan.DEV)


def check(rows, model):
    keys = [(x["reference"], x["mode"], x["site"]) for x in rows]
    verify(
        len(rows) == len(set(keys)) == 272 and set(keys) == set(itertools.product(KEYS, MODES, ROSTER)),
        "incomplete development data",
    )
    for x in rows:
        valid = int(x["success"])
        verify(
            x["model"] == model and valid in (0, 1) and int(x["paired"]) == int(valid and not x["missing"]), "pairing"
        )
        if valid:
            verify(not x["rejection"], "ambiguous success")
        else:
            verify(bool(x["rejection"]), "unreported failure")
    return plan.selection(rows)


def history(root):
    old = {}
    for tag, folder in (("REPLICATE", "replicate_18ece7ee"), ("SAPLING", "sapling_8b333478")):
        doc = plan.jread(plan.pool.HERE / (tag + "_MANIFEST.json"))
        verify(doc["physics"] == plan.pool.PHYSICS and doc["split"] == plan.data.plan.SPLIT_SHA, "baseline version")
        source = root / folder / "summary"
        plan.data.checked(source / "summary.json", doc["summary"])
        rows = tables.read(source / "stations.tsv", doc["original"]["stations"])
        for name in HIST:
            saved = [x for x in rows if x["model"] == name]
            if not saved:
                continue
            check(saved, name)
            if name in old:
                verify(
                    sorted(saved, key=lambda x: tuple(x.values()))
                    == sorted(old[name], key=lambda x: tuple(x.values())),
                    "baseline drift",
                )
            old[name] = saved
    verify(old.keys() == set(HIST), "missing predecessor")
    return old


def proofs(review):
    """Read the prefix through the latest recovered stage; no best-epoch stopping in this reader."""
    data, train, ranking = {}, {}, []
    for k in plan.STAGES:
        base = review / k
        if not (base / "verified.json").is_file():
            break
        row = plan.jread(base / "verified.json")
        verify(row["key"] == k and row["summary"]["seen"] == 363, "wrong epoch")
        train[k] = row
        if k[0] == "P":
            continue
        data[k] = tables.read(base / "eval/release/stations.tsv", row["tables"]["stations"])
        points = check(data[k], k)
        verify(points == row["selection"], "selection score")
        ranking.append(dict(key=k, fit=row["fit"], eval=row["eval"], **points))
        doc = plan.jread(base / "selection.json")
        verify(doc == dict(best=plan.rank(ranking), last=ranking[-1], history=ranking), "history or rank")
    return data, train, ranking


def aggregate(panel, models, sites):
    # One vote per site. The historical arm contributes the mean of three seeds.
    return {s: {k: fmean(float(panel[m][s][k]) for m in models) for k in score.FIELDS} for s in sorted(sites)}


def paired(panel, base, comparator, sites, meta):
    left = aggregate(panel, base, sites)
    right = aggregate(panel, comparator, sites)
    if not sites:
        yield dict(**meta, n=0, metric="", reason="no paired station")
        return
    for k in score.FIELDS:
        a = [x[k] for x in left.values()]
        b = [x[k] for x in right.values()]
        x, y = fmean(a), fmean(b)
        out = dict(**meta, n=len(a), metric=k, baseline=x, candidate=y, median_candidate=median(b), delta=y - x)
        if k in score.ERRORS:
            gains = [i - j for i, j in zip(a, b, strict=True)]
            out.update(
                improved=sum(g > 0 for g in gains),
                tied=sum(g == 0 for g in gains),
                relative_gain_pct=(100 * (1 - y / x) if x else ""),
            )
            if len(sites) > 1:
                out.update(
                    min_gain_without_one=(sum(gains) - max(gains)) / (len(sites) - 1),
                    max_gain_without_one=(sum(gains) - min(gains)) / (len(sites) - 1),
                )
        yield out


def compare(old, new):
    metrics, failures, coverage = [], [], []
    members = {}
    models = {**old, **new}
    for ref, mode in itertools.product(KEYS, MODES):
        panel = {
            m: {x["site"]: x for x in xs if x["reference"] == ref and x["mode"] == mode} for m, xs in models.items()
        }
        samples = {m: {s for s, x in block.items() if int(x["paired"])} for m, block in panel.items()}
        fixed = set.intersection(*(samples[m] for m in (*PRIMARY, *new)))
        all_refs = set.intersection(*samples.values())
        for m, block in panel.items():
            ok = {s for s, x in block.items() if int(x["success"])}
            coverage.append(
                dict(
                    reference=ref,
                    mode=mode,
                    model=m,
                    success=len(ok),
                    denominator=len(block),
                    paired=len(samples[m]),
                    reference_count=sum(not r["missing"] for r in block.values()),
                    strict_score=plan.selection(models[m])["score"] if ref == "compact" and mode == "strict" else "",
                )
            )
            for s in sorted(ROSTER - ok):
                entry = block[s]
                failures.append(
                    dict(
                        reference=ref, mode=mode, model=m, site=s, reason=entry["rejection"], clock=entry["first_clock"]
                    )
                )
        for k in new:
            for label, base in BASES.items():
                pair = set.intersection(*(samples[m] for m in (*base, k)))
                groups = {"paired": pair, "all": all_refs}
                if base == PRIMARY:
                    groups["primary"] = fixed
                for scope, sites in groups.items():
                    meta = dict(reference=ref, mode=mode, scope=scope, baseline_name=label, key=k)
                    members["/".join(meta.values())] = sorted(sites)
                    metrics.extend(paired(panel, base, (k,), sites, meta))
                for m in base:
                    meta = dict(reference=ref, mode=mode, scope="by_seed", baseline_name=m, key=k)
                    both = samples[m] & samples[k]
                    members["/".join(meta.values())] = sorted(both)
                    metrics.extend(paired(panel, (m,), (k,), both, meta))
    return dict(coverage=coverage, failures=failures, metrics=metrics), members


def render(root, review, dest):
    old = history(root)
    new, train, ranking = proofs(review)
    records, members = compare(old, new)
    if train:
        records["training"] = [
            dict(
                key=k,
                initial=v["initial"],
                updates=v["updates"],
                adam=v["adam"],
                eval_s=v.get("eval_s", ""),
                **v["summary"],
            )
            for k, v in train.items()
        ]
    if new:
        records["stations"] = sum(new.values(), [])
    dest.mkdir(parents=True)
    pins = {k: tables.save(dest / (k + ".tsv"), v) for k, v in records.items() if v}
    result = dict(
        contract=plan.CONTRACT,
        base=BASES,
        development=68,
        test_open=False,
        epochs=list(new),
        best=plan.rank(ranking) if ranking else None,
        last=ranking[-1] if ranking else None,
        history=ranking,
        tables=pins,
        archives={k: v["archive"] for k, v in train.items()},
        members=members,
    )
    write_once(dest / "index.json", result)
    print("recovered", list(train), "best", result["best"], "latest", result["last"])
    for r in records["metrics"]:
        if (
            r["scope"] == "primary"
            and r["mode"] == "strict"
            and r["metric"] in plan.SCALES
            and r["key"] == ranking[-1]["key"]
        ):
            print(
                r["reference"],
                r["n"],
                r["key"],
                r["metric"],
                round(r["baseline"], 3),
                round(r["candidate"], 3),
                r["improved"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    render(a.root, a.review, a.dest)
