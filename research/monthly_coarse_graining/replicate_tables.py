"""Read signed *station tables*, never forecast arrays or observations. All station scores came from Explore1000."""

import argparse
import csv
import json
import math
from itertools import pairwise, product
from pathlib import Path

from . import canopy_data as data
from . import forge_pool as pool
from . import replicate_plan as plan
from . import replicate_receive as rx
from . import succession_score as score
from .delivery_capture import verify

SEEDS = (43, *plan.SEEDS)
ARMS = pool.ARMS
REFS = ("compact", "native")
GATES = ("strict", "signed")
STOCK = ("mae_AGB", "mae_BGB")
LATE = ("late_net_abs_AGB", "late_net_abs_BGB")
FOCUS = (*STOCK, *LATE)
WATCH = ("089.0-109.0", "167.0-101.0", "261.0-097.0")
HISTORIC = tuple(f"{a}-{k}" for a in ARMS for k in ("J", "F1", "F2", "F3"))


def read(path, pin):
    with data.checked(path, pin).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    verify(fields, "no records " + str(path))
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return pool.digest(path)


def load(old, review, partial=False):
    h = plan.history()
    rows = [
        dict(x, model="s43-" + x["model"])
        for x in read(old / "stations.tsv", h["original"]["stations"])
        if x["model"] in HISTORIC
    ]
    costs = {}
    for x in read(old / "training.tsv", h["original"]["training"]):
        if x["model"] not in HISTORIC:
            continue
        arm, key = x["model"].split("-")
        r = plan.prior.history()["run"]["arms"][arm] if key == "F1" else h["packages"][x["model"]]
        costs["s43-" + x["model"]] = dict(
            init=43,
            arm=arm,
            stage=key,
            fit_s=r["fit_wall_s"],
            eval_s=r["eval_wall_s"],
            **{k: v for k, v in x.items() if k not in ("model", "last_session_s")},
        )
    for x in read(pool.HERE / "FORGE_FIT.tsv", data.manifest()["tables"]["FORGE_FIT.tsv"]):
        if x["stage"] in ("P", "J"):
            costs["s43-" + x["arm"] + "-" + x["stage"]] = dict(
                init=43,
                arm=x["arm"],
                stage=x["stage"],
                fit_s=x["wall_s"],
                eval_s="",
                seed=x["seed"],
                years=x["years"],
                initial=0,
                adam=x["updates"],
                loss=x["online_loss"],
                seen=x["seen"],
                stations=x["full_update"],
                opportunities=x["opportunities"],
                updates=x["updates"],
                rejected="",
                station_days=x["station_days"],
                cpu_batches_s=x["cpu_s"],
                wall_batches_s=x["batch_seconds"],
                read_s=x["read_s"],
                peak_mib=x["peak_mib"],
            )
    packages = {}
    for name in rx.EPOCHS:
        directory = review / name
        if partial and not (directory / "verified.json").is_file():
            continue
        r = packages[name] = json.loads((directory / "verified.json").read_bytes())
        verify(r["group"] == name and r["seen"] == 363 and r["step"] + r["initial"] == r["restored"]["adam"], "receipt")
        costs[name] = dict(
            init=r["init"],
            arm=r["arm"],
            stage=r["stage"],
            fit_s=r["fit_wall_s"],
            eval_s=r.get("eval_wall_s", ""),
            seed=r["seed"],
            years=r["years"],
            initial=r["initial"],
            adam=r["restored"]["adam"],
            loss=r["mean_loss"],
            seen=r["seen"],
            stations=r["full_update"],
            opportunities=r["opportunities"],
            updates=r["step"],
            rejected=",".join(map(str, r["failed_batches"])),
            station_days=r["station_days"],
            cpu_batches_s=r["cpu_all_batches_s"],
            wall_batches_s=r["wall_all_batches_s"],
            read_s=r["read_s"],
            peak_mib=r["peak_mib"],
        )
        if r["stage"] == "P":
            continue
        folder = directory / "eval/release"
        ev = data.sealed(folder, r["eval"])
        verify(ev["binding"]["endpoint"] == r["fit"] and ev["tables"] == r["tables"], "score origin")
        values = read(folder / "stations.tsv", r["tables"]["stations"])
        verify({v["model"] for v in values} == {name} and len(values) == 272, "development size")
        rows.extend(values)
    if not partial:
        p = [r for r in packages.values() if r["stage"] == "P"]
        verify(len(p) == 4 and len({r["conditional"] for r in p}) == 1, "prescribed inputs differ")
        verify(len(costs) == 34 and len(rows) == 28 * 68 * 4, "endpoint count")
    for name, x in costs.items():
        key = x["stage"]
        ss = plan.schedule(key)
        verify(
            (int(x["seed"]), int(x["years"])) == (ss["seed"], ss["schedule"][0])
            and int(x["seen"]) == 363
            and int(x["adam"]) == int(x["initial"]) + int(x["updates"])
            and int(x["updates"]) <= int(x["opportunities"])
            and int(x["opportunities"]) == (2300 if key == "P" else 91),
            "training receipt " + name,
        )
    return rows, costs, packages


def panel_index(rows):
    by_panel = {(r, m): {} for r, m in product(REFS, GATES)}
    geography, availability = {}, {}
    for row in rows:
        ref, gate, model, s = [row[k] for k in ("reference", "mode", "model", "site")]
        d = by_panel[ref, gate].setdefault(model, {})
        verify(s in data.plan.DEV and s not in d and int(row["soil"]) == data.plan.SITES[s], "roster or duplicate")
        verify(all(row[k] in ("0", "1") for k in ("success", "paired", "both_refs")), "nonbinary flags")
        verify(geography.setdefault(s, row["block"]) == row["block"], "station changed spatial block")
        verify(availability.setdefault((ref, s), row["missing"]) == row["missing"], "reference set changed")
        ok, measured = bool(int(row["success"])), bool(int(row["paired"]))
        verify(bool(row["rejection"]) != ok and measured == (ok and not row["missing"]), "missing status")
        z = {k: float(row[k]) for k in score.FIELDS if row.get(k, "") != ""}
        verify(
            len(z) == (len(score.FIELDS) if measured else 0) and all(math.isfinite(v) for v in z.values()), "metrics"
        )
        if measured:
            for metric, bias in zip(score.ERRORS, score.FIELDS[len(score.ERRORS) :], strict=True):
                verify(z[metric] + 1e-10 >= abs(z[bias]), "MAE and bias")
                if metric.startswith(("late_net_abs", "end_abs")):
                    verify(abs(z[metric] - abs(z[bias])) < 1e-10, "signed scalar and absolute error")
        d[s] = dict(ok=ok, both=bool(int(row["both_refs"])), observed=not row["missing"], values=z, info=row)
    names = set(next(iter(by_panel.values())))
    for (ref, mode), panel in by_panel.items():
        verify(names and set(panel) == names, "mismatched panels")
        for model, d in panel.items():
            verify(
                set(d) == set(data.plan.DEV)
                and sum(v["observed"] for v in d.values()) == (63 if ref == "compact" else 18)
                and sum(v["both"] for v in d.values()) == 14,
                "reference denominator",
            )
            for s, v in d.items():
                status = by_panel["compact", mode][model][s]["info"]
                verify(
                    all(status[k] == v["info"][k] for k in ("success", "rejection", "first_clock", "negative_days"))
                    and v["both"] == all(not availability[r, s] for r in REFS),
                    "status or overlap changed across references",
                )
                if mode == "strict" and v["ok"]:
                    y = by_panel[ref, "signed"][model][s]
                    verify(
                        y["ok"] and all(abs(y["values"][k] - x) < 1e-7 for k, x in v["values"].items()), "sign control"
                    )
    return by_panel


def cohorts(names):
    """Only F endpoints define long-run fixed panels. J never selects them."""
    old = [f"s43-{arm}-F{epoch}" for arm in ARMS for epoch in range(1, 6)]
    f3 = [f"s{seed}-{arm}-F3" for seed in SEEDS for arm in ARMS]
    long = [f"s{seed}-{arm}-F{e}" for seed in SEEDS for arm in ARMS for e in (1, 2, 3)]
    for label, members in (("long43", old), ("initF3", f3), ("initCurve", long)):
        if set(members) <= names:
            yield label, members
    for seed in SEEDS:
        for e in ("J", "F1", "F2", "F3", "F4", "F5"):
            pair = [f"s{seed}-{a}-{e}" for a in ARMS]
            if set(pair) <= names:
                yield "pair", pair
        for a in ARMS:
            line = [f"s{seed}-{a}-{k}" for k in ("J", "F1", "F2", "F3", "F4", "F5")]
            for left, right in [*pairwise(line), (1, 3), (3, 5), (1, 5)]:
                pair = [line[left], line[right]] if isinstance(left, int) else [left, right]
                if set(pair) <= names:
                    yield "pair", pair


def contrasts(scope, members):
    if scope == "pair":
        return [tuple(members)]
    pairs = []
    for seed in SEEDS:
        for e in range(1, 6):
            pair = tuple(f"s{seed}-{arm}-F{e}" for arm in ARMS)
            if set(pair) <= set(members):
                pairs.append(pair)
        for arm in ARMS:
            for i, j in ((1, 2), (2, 3), (1, 3), (3, 4), (4, 5), (3, 5), (1, 5)):
                pair = (f"s{seed}-{arm}-F{i}", f"s{seed}-{arm}-F{j}")
                if set(pair) <= set(members):
                    pairs.append(pair)
    return pairs


def sign_counts(common, values):
    """Drop the same station for all seeds, once per station. None uses each pair's own intersection."""
    totals = {}
    universe = set()
    for seed in SEEDS:
        left, right = (values[f"s{seed}-{a}-F3"] for a in ARMS)
        sites = sorted(left.keys() & right.keys()) if common is None else common
        verify(len(sites) > 1, "growth sensitivity denominator")
        universe.update(sites)
        totals[seed] = {k: {s: left[s][k] - right[s][k] for s in sites} for k in LATE}

    def better(exclude):
        return [
            seed
            for seed, t in totals.items()
            if all(math.fsum(g for s, g in x.items() if s != exclude) > 0 for x in t.values())
        ]

    return {s or "all": better(s) for s in [None, *sorted(universe)]}


def summarize(rows):
    by_panel = panel_index(rows)
    tables = dict(metrics=[], changes=[], losses=[], failures=[])
    sets, votes = {}, {}
    for (ref, mode), d in by_panel.items():
        names = set(d)
        good = {n: {s for s, x in r.items() if x["ok"]} for n, r in d.items()}
        if ref == "compact":
            for name in sorted(names):
                for s in sorted(set(d[name]) - good[name]):
                    r = d[name][s]["info"]
                    tables["failures"].append(
                        {k: r[k] for k in ("model", "mode", "site", "soil", "block", "rejection", "first_clock")}
                    )
        for cross in (False, True):
            values = {
                n: {s: y["values"] for s, y in x.items() if y["values"] and (not cross or y["both"])}
                for n, x in d.items()
            }
            for scope, members in [("own", [n]) for n in sorted(names)] + list(cohorts(names)):
                common = sorted(set.intersection(*(set(values[n]) for n in members)))
                verify(len(common) > 1, "insufficient common sites")
                tag = f"{ref}/{mode}/{'both' if cross else 'own'}/{scope}"
                if scope in ("pair", "own"):
                    tag += "/" + "_to_".join(members)
                verify(tag not in sets, "duplicate panel")
                sets[tag] = dict(models=members, common=common)
                if scope == "initF3":
                    votes[tag] = sign_counts(common, values)
                    votes[tag + "_pair"] = sign_counts(None, values)
                base = dict(reference=ref, mode=mode, both=int(cross), scope=scope, n=len(common))
                for name in members:
                    fields = score._summary([values[name][s] for s in common])
                    tables["metrics"].append(
                        dict(
                            **base,
                            model=name,
                            success=len(good[name]),
                            paired=len(values[name]),
                            against=next((n for n in members if n != name), "") if scope == "pair" else "",
                            **fields,
                        )
                    )
                for left, right in contrasts(scope, members):
                    pair = dict(**base, before=left, after=right)
                    if scope == "pair" and not cross and ref == "compact":
                        tables["losses"].append(
                            dict(
                                **pair,
                                lost=",".join(sorted(good[left] - good[right])),
                                gained=",".join(sorted(good[right] - good[left])),
                            )
                        )
                    for field in score.ERRORS:
                        delta = score._change(common, values[left], values[right], field)
                        tables["changes"].append(dict(**pair, metric=field, **delta))
    return tables, sets, votes


def continue_rule(measures):
    """Apply the registered rule to the two matched seed-43 trajectories only."""
    a, b, c = (measures[x] for x in (3, 4, 5))
    joint = all(c[k] < a[k] for k in FOCUS)
    progress = [k for k in FOCUS if c[k] < b[k]]
    valid = (
        len(progress) >= 3
        and any(k in progress for k in STOCK)
        and any(k in progress for k in LATE)
        and all(c[k] <= b[k] * 1.02 for k in FOCUS)
    )
    stable = c["success"] >= max(a["success"], b["success"])
    return dict(
        joint=joint, fifth_lower=progress, still_improving=valid, stable=stable, suggest_more=joint and valid and stable
    )


def decisions(tables, votes):
    picked = {
        (r["scope"], r["model"]): r
        for r in tables["metrics"]
        if r["mode"] == "strict"
        and r["reference"] == "compact"
        and not r["both"]
        and r["scope"] in ("long43", "initF3")
    }
    out = {}
    if ("long43", "s43-m96-F5") in picked:
        out["continuation"] = {
            arm: continue_rule({e: picked["long43", f"s43-{arm}-F{e}"] for e in (3, 4, 5)}) for arm in ARMS
        }
    if "compact/strict/own/initF3" in votes:
        v = votes["compact/strict/own/initF3"]
        direct = []
        for seed in SEEDS:
            changes = [
                r
                for r in tables["changes"]
                if r["scope"] == "pair"
                and not r["both"]
                and r["reference"] == "compact"
                and r["mode"] == "strict"
                and r["metric"] in LATE
                and r["before"] == f"s{seed}-m96-F3"
                and r["after"] == f"s{seed}-intraday-F3"
            ]
            verify(len(changes) == 2, "pair")
            if all(x["delta"] < 0 for x in changes):
                direct.append(seed)
        p = votes["compact/strict/own/initF3_pair"]
        verify(direct == p["all"], "inconsistent matched votes")
        same = {s: sorted(set(favor) & set(v.get(s, v["all"]))) for s, favor in p.items()}
        out["attention"] = dict(
            fixed=v["all"],
            paired=direct,
            min_without_one=min(len(x) for s, x in v.items() if s != "all"),
            paired_min_without_one=min(len(x) for s, x in p.items() if s != "all"),
            matched_min_without_one=min(len(x) for s, x in same.items() if s != "all"),
            breaks_fixed=sorted(s for s, x in v.items() if s != "all" and len(x) < 2),
            breaks_matched=sorted(s for s, x in same.items() if s != "all" and len(x) < 2),
            repeatable=len(set(v["all"]) & set(direct)) >= 2 and all(len(x) >= 2 for x in v.values()),
        )
    return out


def read_summary(folder, *keys):
    doc = json.loads((folder / "summary.json").read_bytes())
    verify(
        (doc["protocol"], doc["execution"], doc["history"]) == (plan.PLAN, rx.EXECUTION, plan.HISTORY), "table source"
    )
    return doc, {k: read(folder / (k + ".tsv"), doc["tables"][k]) for k in keys}


def render(old, review, dest, partial=False):
    rows, costs, packages = load(old, review, partial)
    tables, sets, votes = summarize(rows)
    rules = decisions(tables, votes)
    tables.update(stations=rows, training=[dict(model=k, **r) for k, r in sorted(costs.items())])
    dest.mkdir(parents=True)
    pins = {k: save(dest / (k + ".tsv"), v) for k, v in tables.items()}
    doc = dict(
        history=plan.HISTORY,
        protocol=plan.PLAN,
        execution=rx.EXECUTION,
        partial=partial,
        packages=packages,
        tables=pins,
        panels=sets,
        votes=votes,
        decisions=rules,
    )
    rx.write_once(dest / "summary.json", doc)
    print(len(packages), len(costs), len(rows), len(sets), rules, pool.digest(dest / "summary.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "review", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    render(args.old, args.review, args.dest, args.partial)
