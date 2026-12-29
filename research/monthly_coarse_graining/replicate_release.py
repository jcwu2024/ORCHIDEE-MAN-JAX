"""Audit the D13 transfer and reproduce the portable report from tabular, already-scored evidence."""

import argparse
import json
from math import fsum, isclose
from pathlib import Path

from . import replicate_tables as tb
from .delivery_capture import sha, verify
from .succession_release import table

plan, rx, pool = tb.plan, tb.rx, tb.pool
PRIMARY = {"long43", "initF3", "initCurve"}


def old_table(filename, manifest):
    fields = tb.read(pool.HERE / filename, manifest["tables"][filename])
    out = {x["site"]: x for x in fields}
    verify(len(fields) == len(out) == 363 and set(out) == set(pool.pool()), "old roster")
    return out


def coverage(review, training, packages):
    """Keep one row per station with its update opportunities and actual updates. Do not count D10's F trial."""
    old = old_table("FORGE_COVERAGE.tsv", tb.data.manifest())
    f = old_table("SUCCESSION_COVERAGE.tsv", plan.history())
    ledger = {s: dict(site=s, soil=r["soil"]) for s, r in sorted(old.items())}
    for r in training:
        key, arm, k = r["model"], r["arm"], r["stage"]
        prefix = k + "_batch"
        stage = plan.schedule(k)
        order = stage["order"]
        slots = 50 if k == "P" else 1
        if key in packages:
            logged = tb.data.sealed(review / key / "fit/release", packages[key]["fit"])
            cov = logged["summary"]["coverage"]
            verify(logged["config"]["order"] == order and set(cov) == ledger.keys(), "actual batch order")
        else:
            verify(
                int(r["init"]) == 43 and (k in ("P", "J") or k in ("F1", "F2", "F3")), "unexpected historic training"
            )
        updates, full, days = 0, 0, 0
        for batch, sites in enumerate(order, 1):
            seen = set()
            for s in sites:
                if key in packages:
                    v = cov[s]
                    i, steps = v["batch"], v["updated"]
                    verify(
                        v["slots"] == slots
                        and steps <= v["tried"] <= slots
                        and v["days"] == int(r["years"]) * 365 // slots * steps,
                        "training window",
                    )
                elif k in ("P", "J"):
                    i, steps = int(old[s][prefix]), int(old[s][arm + "_" + k + "_updated"])
                else:
                    i, steps = int(f[s]["batch-" + k]), int(f[s][arm + "-" + k])
                verify(i == batch == ledger[s].setdefault(prefix, batch) and 0 <= steps <= slots, "station order")
                ledger[s][key] = steps
                seen.add(steps)
                full += int(steps == slots)
                days += steps * (365 * int(r["years"]) // slots)
            verify(len(seen) == 1, "partial update inside a batch")
            updates += seen.pop()
        verify(
            (full, updates, days) == tuple(int(r[x]) for x in ("stations", "updates", "station_days")),
            "update accounting",
        )
    return list(ledger.values())


def audit_panels(doc, rows):
    """Independently verify denominators and signs using the per-station ledger."""
    panels = tb.panel_index(rows["stations"])
    history = plan.history()["development"]
    models = set(panels["compact", "strict"])
    status = {name: {} for name in sorted(models)}
    missing = set()
    for (ref, gate), data in panels.items():
        for name, d in data.items():
            verify(
                sorted(s for s, x in d.items() if x["observed"]) == history["eligible"][ref]
                and sorted(s for s, x in d.items() if x["both"]) == history["both"],
                "reference population changed",
            )
            counts = doc["packages"][name]["counts"] if name in doc["packages"] else history["success"][name[4:]]
            n = sum(x["ok"] for x in d.values())
            verify(n == counts[gate], "discrepant success")
            status[name][gate] = n
            for s, x in d.items():
                if not x["ok"]:
                    missing.add((name, s, gate, x["info"]["rejection"], x["info"]["first_clock"]))
    verify(
        missing
        == {tuple(x[k] for k in ("model", "site", "mode", "rejection", "first_clock")) for x in rows["failures"]}
        and len(missing) == len(rows["failures"]),
        "failure ledger",
    )
    rosters, ids = {}, {}
    for label, p in sorted(doc["panels"].items()):
        ref, gate, group = label.split("/")[:3]
        d = panels[ref, gate]
        sites = sorted(
            set.intersection(
                *({s for s, x in d[n].items() if x["values"] and (group == "own" or x["both"])} for n in p["models"])
            )
        )
        verify(sites == p["common"], "wrong sites " + label)
        if group == "both":
            twin = "compact/" + label.split("/", 1)[1]
            verify(doc["panels"][twin]["common"] == sites, "reference overlap")
        code = "s" + str(len(sites)) + "-" + sha(tb.data.encoded(sites))[:12]
        verify(rosters.setdefault(code, sites) == sites, "roster conflict")
        ids[label] = code
    for x in rows["changes"]:
        left, right, k = x["before"], x["after"], x["metric"]
        d = panels[x["reference"], x["mode"]]
        tag = "/".join((x["reference"], x["mode"], "both" if int(x["both"]) else "own", x["scope"]))
        if x["scope"] == "pair":
            tag += "/" + left + "_to_" + right
        common = rosters[ids[tag]]
        vals = [d[right][s]["values"][k] - d[left][s]["values"][k] for s in common]
        n = int(x["n"])
        verify(
            len(common) == n == sum(int(x[g]) for g in ("improved", "tied", "worse"))
            and sum(y < 0 for y in vals) == int(x["improved"]),
            "change count",
        )
        total = fsum(vals)
        for field, v in (
            ("delta", total / n),
            ("drop_min_delta", (total - max(vals)) / (n - 1)),
            ("drop_max_delta", (total - min(vals)) / (n - 1)),
        ):
            verify(isclose(v, float(x[field]), abs_tol=1e-10, rel_tol=0), "invalid delta " + field)
    return dict(eligible=history["eligible"], both=history["both"], success=status), ids, rosters


def keep(r):
    """Compact Git extract. All rows and station sets remain in the external archive."""
    if r["scope"] in PRIMARY:
        return r["both"] == "0" or r["scope"] != "initCurve"
    if r["scope"] == "own":
        return r["both"] == "0"
    if r["both"] == "1":
        return False
    names = (r["model"], r["against"]) if "model" in r else (r["before"], r["after"])
    ends = {n.rsplit("-", 1)[-1] for n in names}
    return ends in ({"F3"}, {"F5"}, {"F3", "F5"}, {"F4", "F5"})


def summaries(home, folder):
    doc, rows = tb.read_summary(folder, "stations", "failures", "losses", "training", "changes", "metrics")
    review = home / "review"
    verify(not doc["partial"] and set(doc["packages"]) == set(rx.EPOCHS), "incomplete lane")
    packages = {k: json.loads((review / k / "verified.json").read_bytes()) for k in rx.GROUPS}
    pre = packages["preflight"]
    verify(pre["common"] == pre["seeds"]["m96"] and len(set(pre["common"].values())) == 2, "paired seeds")
    for name, (lane, seed, arm, k) in rx.EPOCHS.items():
        r = packages[name]
        verify(
            r == doc["packages"][name] and r["init"] == seed and r["arm"] == arm and r["stage"] == k, "wrong package"
        )
        if k == "P":
            verify(r["start_weights"] == pre["seeds"][arm][str(seed)] and r["initial"] == 0, "random seed")
            continue
        parent = plan.PARENT[k]
        prev = plan.history()["packages"][arm + "-F3"] if k == "F4" else packages[plan.name(seed, arm, parent)]
        verify(r["parent"] == prev["fit"], "training parent")
        if k not in ("J", "F1"):
            verify(r["initial"] == prev["restored"]["adam"], "continuous Adam")
        else:
            verify(r["initial"] == 0, "stage reset")
    dev, ids, sets = audit_panels(doc, rows)
    cov = coverage(review, rows["training"], packages)
    facts = dict(
        training=rows["training"],
        coverage=cov,
        metrics=[r for r in rows["metrics"] if keep(r)],
        changes=[r for r in rows["changes"] if keep(r)],
        failures=rows["failures"],
        losses=rows["losses"],
        cases=[x for x in rows["stations"] if x["site"] in tb.WATCH],
    )
    bill = json.loads((home / "receipts/slurm-final.json").read_bytes())
    jobs = {j["job"] for j in bill["jobs"]}
    verify({j for r in packages.values() for j in r["jobs"]} == jobs == set(packages["results"]["jobs"]), "wrong jobs")
    verify(
        len(jobs) in (2, 3)
        and bill["estimated_cny"] <= bill["approved_cny"] == 5.90
        and bill["jobs"][-1]["state"] == "COMPLETED",
        "resources",
    )
    verify(
        set(doc["decisions"]) == {"continuation", "attention"}
        and len(dev["success"]) == 28
        and len(facts["training"]) == 34,
        "decision scope",
    )
    result = dict(
        campaign=plan.TAG,
        execution=rx.EXECUTION,
        protocol=plan.PLAN,
        previous=plan.HISTORY,
        physics=pool.PHYSICS,
        split=tb.data.plan.SPLIT_SHA,
        dataset=plan.history()["dataset"],
        shards=plan.prior.d11.SHARDS,
        supplement=plan.EXTRA,
        summary=pool.digest(folder / "summary.json"),
        original=doc["tables"],
        development=dev,
        historical=plan.history()["original"],
        endpoints={k: r["fit"] for k, r in packages.items() if "fit" in r},
        inputs={k: r["eval"] for k, r in packages.items() if "eval" in r},
        packages=packages,
        panels=ids,
        station_sets=sets,
        decisions=doc["decisions"],
        slurm=bill,
    )
    return facts, result


def publish(home, folder, dest):
    facts, result = summaries(home, folder)
    files = {}
    for key, items in facts.items():
        filename = "REPLICATE_" + key.upper() + ".tsv"
        table(dest / filename, items)
        files[filename] = pool.digest(dest / filename)
    manifest = dest / "REPLICATE_MANIFEST.json"
    with manifest.open("x", encoding="utf8", newline="\n") as out:
        json.dump(dict(**result, tables=files), out, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    print({k: len(v) for k, v in facts.items()}, pool.digest(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("home", "summary", "dest"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    publish(a.home, a.summary, a.dest)
