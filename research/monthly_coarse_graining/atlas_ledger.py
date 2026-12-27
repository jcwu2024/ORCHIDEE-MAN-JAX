"""D9 production and actual fit exposure. Run after any sealed epoch, without reading validation targets."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import atlas_audit as audit
from . import atlas_batches as batches
from . import atlas_data as data
from . import atlas_fit as fit
from . import atlas_fleet as fleet
from . import atlas_panel as panel
from . import atlas_plan as plan
from . import atlas_remote as remote
from . import multisoil_common as common
from . import multisoil_physical as physical
from . import teacher50_store as store
from .delivery_capture import sha, verify

SOURCES = ("atlas_ledger", "atlas_panel", "atlas_audit", "atlas_batches", "atlas_fit", "atlas_data")
QUARANTINE = {**plan.meta.KNOWN, **plan.meta.LATE, plan.meta.COLD: "warm branch"}
SOILS = (1, 2, 3, 4, 5, 7)


def history(root, epoch, attempt, pin):
    """Follow predecessor pins, including the optimizer chain. Count attempts separately from updates."""
    runs = []
    assignments = defaultdict(list)
    latest = {}
    source = common.scripts(fit.SOURCES)
    while epoch:
        path = fit.folder(root, epoch, attempt)
        row, actual = store.sealed(path, pin)
        b = row["binding"]
        verify(
            row["physics"] == plan.meta.TREE
            and row["protocol"] == plan.PROTOCOL
            and row["source"] == b["source"] == source
            and row["signature"] == fit.ck.fingerprint(b)
            and row["epoch"] == epoch == b["epoch"]
            and row["attempt"] == attempt
            and b["seed"] == fit.SEED + epoch - 1
            and b["base"] == fit.old.PACKAGE
            and b["rate"] == fit.old.RATE
            and b["clip"] == 1
            and b["order"] == fit.schedule(epoch, b["sites"])
            and row["completed"] == len(b["order"]),
            "training manifest",
        )
        if not runs:
            latest = b["sites"]
            norm = b["normalization"]
        verify(b["normalization"] == norm, "fixed normalization")
        last = row["last"]
        h = fit.ck.history(path, row["completed"], last["history"])
        failures = {}
        for s, item in zip(b["order"], h, strict=True):
            verify(item["key"] == [epoch, s] and item["days"] == 18250, "complete assigned horizon")
            if item["updated"]:
                verify(
                    np.isfinite(item["loss"]) and np.isfinite(item["grad_norm"]) and len(item["terms"]) == 15, "update"
                )
            else:
                failures[s] = item["failure"]
            assignments[s].append((epoch, b["sites"][s]["pin"], item["updated"]))
        verify(
            len(h) - len(failures) == row["updates"]
            and (b["parent"] or {}).get("total_updates", 0) + row["updates"] == row["total_updates"],
            "exposure",
        )
        if runs:
            link = runs[-1]["parent"]
            verify(
                link["network"] == last["network"]
                and link["adam"] == last["adam"]
                and link["total_updates"] == row["total_updates"],
                "predecessor state",
            )
        times = [x["compute"]["wall_s"] for x in h if x["updated"]]
        runs.append(
            dict(
                epoch=epoch,
                attempt=attempt,
                final=actual,
                start=row["started"],
                end=row["finished"],
                completed=len(h),
                updates=row["updates"],
                total_updates=row["total_updates"],
                failures=failures,
                seed=b["seed"],
                median_wall_s=float(np.median(times)),
                wall_s=row["wall_s"],
                cpu_s=row["cpu_s"],
                peak_mib=row["peak_mib"],
                parent=b["parent"],
                network=last["network"],
                adam=last["adam"],
            )
        )
        if epoch == 1:
            verify(b["parent"] is None and len(h) == 92, "initial pool")
            break
        prior = b["parent"]
        verify(prior["epoch"] == epoch - 1, "epoch order")
        epoch, attempt, pin = prior["epoch"], prior["attempt"], prior["pin"]
    return runs[::-1], assignments, latest


def tally(rows):
    taken = [r for r in rows if r["in_last"]]
    updated = [r for r in rows if r["updates"]]
    missing = [r for r in rows if not r["in_last"]]

    def counts(g, k):
        return dict(Counter(x[k] for x in g))

    return dict(
        total=len(rows),
        pool=len(taken),
        updated_unique=len(updated),
        last_updates=sum(r["last_update"] for r in rows),
        index=sum(bool(r["index"]) for r in rows),
        soil=counts(taken, "soil"),
        soil_total=counts(rows, "soil"),
        new_soil=counts([x for x in taken if x["provider"] == plan.NAME], "soil"),
        categories=counts(taken, "evidence"),
        providers=counts(taken, "provider"),
        update_counts=counts(taken, "updates"),
        origins=counts(taken, "historical_role"),
        short_full=[x["site"] for x in taken if int(x["short_before"])],
        d7_internal=[x["site"] for x in taken if int(x["d7_diag"])],
        rejected=counts(missing, "reason"),
        missing=len(missing),
        outside_last=[r["site"] for r in updated if not r["in_last"]],
        sites_with_negative_gpp=sum(x["negative_gpp"] > 0 for x in taken),
        sites_with_negative_root=sum(x["negative_root"] > 0 for x in taken),
        by_reason_soil={
            x: counts([r for r in missing if r["reason"] == x], "soil") for x in sorted({r["reason"] for r in missing})
        },
    )


def breakdown(rows):
    """Separate old evidence, production, actual tensor access, sampling decisions and accepted steps."""
    old = [r for r in rows if r["batch"] == "prior" and r["index"]]
    fresh = [r for r in rows if r["batch"] != "prior"]
    counts = {stage: sum(r["made_" + stage] for r in fresh) for stage in fleet.STAGES}
    verify(list(counts.values()) == sorted(counts.values(), reverse=True), "broken production chain")
    readable = len(old) + counts["index"]
    used = [r for r in rows if r["in_last"]]
    verify(
        readable == sum(bool(r["index"]) for r in rows)
        and all(r["index"] and r["attempts"] for r in used)
        and all(r["in_last"] or not r["last_update"] for r in rows),
        "unaccounted training input",
    )
    return dict(
        assigned=len(rows),
        prior_readable=len(old),
        prior_not_queued=len(rows) - len(old) - len(fresh),
        new_scheduled=len(fresh),
        new_completed=counts,
        readable=readable,
        readable_but_excluded=dict(Counter(r["reason"] for r in rows if r["index"] and not r["in_last"])),
        with_training_attempt=sum(bool(r["attempts"]) for r in rows),
        ever_updated=sum(bool(r["updates"]) for r in rows),
        last_attempts=len(used),
        last_success=sum(r["last_update"] for r in used),
        excluded=dict(Counter(r["specific_reason"] or r["reason"] for r in rows if not r["in_last"])),
    )


def production(home, result, failure):
    """Check sealed stages without rereading targets. Never infer a trigger from coordinates or climate."""
    s = result["site"]
    folder = home / "sites" / s
    stages = {stage: int((folder / (stage + "-01/complete.json")).is_file()) for stage in fleet.STAGES}
    if result["batch"] != "prior":
        verify(list(stages.values()) == sorted(stages.values(), reverse=True), "partial new chain " + s)
    result.update(**{"made_" + k: v for k, v in stages.items()}, specific_reason="", domain_pin="", failure_doy="")
    if not (home / "domain" / s / "complete.json").is_file():
        return
    row, pin = store.sealed(home / "domain" / s)
    verify(
        failure
        and failure.parent.name == "physical-01"
        and row["failure"] == result["detail"]
        and row["site"] == s
        and row["njsc"] == result["soil"]
        and row["protocol"] == plan.PROTOCOL
        and row["sources"] == common.scripts((*physical.SOURCES, "atlas_domain"))
        and row["year"] == int(result["failure_year"])
        and row["clock"] == ((row["year"] - 1961) * 365 + row["doy"]) * 48
        and not stages["index"]
        and not result["attempts"],
        "failure replay mismatch " + s,
    )
    result.update(specific_reason="|".join(row["reasons"]), domain_pin=pin, failure_doy=row["doy"])


def local_cost(home):
    """Receipt CPU and elapsed time by stage, including recorded failures. Excludes transfer and training."""
    durations = defaultdict(list)
    for s in plan.SITES:
        site = home / "sites" / s
        split = plan.ROWS[s]["role"]
        for stage in fleet.STAGES:
            folder = site / (stage + "-01")
            if (folder / "complete.json").is_file():
                r, _ = store.sealed(folder)
            elif (folder / "failure.json").is_file():
                r = json.loads((folder / "failure.json").read_bytes())
            else:
                continue
            verify(r["site"] == s and r["stage"] == stage, "cost receipt")
            durations[split + "_" + stage].append([float(r["cpu_s"]), float(r["wall_s"]), float(r.get("peak_mib", 0))])
    return {
        k: dict(
            n=len(v),
            cpu_hours=sum(x[0] for x in v) / 3600,
            wall_sum_hours=sum(x[1] for x in v) / 3600,
            peak_mib=max(x[2] for x in v),
        )
        for k, v in durations.items()
    }


def build(root, epoch, attempt, pin, closed):
    data.active(root)
    home = root / data.OUT
    runs, assignments, last = history(root, epoch, attempt, pin)
    current = panel.assemble(root, audit.pending(root, closed=closed))
    batch = {s: key for key, group in batches.groups(root).items() for s in group}
    rows = []
    closure = Counter()
    for s in plan.TRAIN:
        folder = home / "sites" / s
        src = plan.ROWS[s]
        exposures = assignments.get(s, [])
        active = s in last
        ref = next((d for d in folder.glob("*-01/failure.json") if d.parent.name.split("-")[0] in fleet.STAGES), None)
        flag = "included" if active else current["excluded"].get(s, "ready after last freeze")
        result = dict(
            site=s,
            soil=plan.SITES[s],
            batch=batch.get(s, "prior"),
            **{
                k: src[k]
                for k in (
                    "longitude",
                    "latitude",
                    "block_lon_index",
                    "block_lat_index",
                    "historical_role",
                    "short_before",
                    "d7_diag",
                    "default_soil",
                    "rain_mm_yr_1961",
                    "tmean_C_1961",
                )
            },
            provider="",
            evidence="",
            paired_strict="",
            index="",
            inputs="",
            train_batch_hash="",
            in_last=int(active),
            attempts=len(exposures),
            updates=sum(x[2] for x in exposures),
            last_update=int(any(x[0] == epoch and x[2] for x in exposures)),
            reason=flag,
            detail="",
            failure_year="",
            negative_gpp="",
            negative_root="",
            audit="",
        )
        if ref:
            failure = json.loads(ref.read_bytes())
            msg = failure["reason"]
            verify(not exposures and failure["site"] == s and failure["plan"] == plan.PROTOCOL, "failed dataset used")
            result.update(
                reason=msg.split(" (`check`")[0], detail=sha(ref.read_bytes()), failure_year=failure.get("active", "")
            )
        if s in QUARANTINE:
            verify(not exposures, "quarantined update")
            result.update(reason="known quarantined", detail=QUARANTINE[s])
        if (folder / "index-01/complete.json").is_file():
            r, digest = data.index(root, s)
            verify(all(x[1] == digest for x in exposures), "changed training index")
            if active:
                verify(last[s]["batch"] == r["batch"] and r["eligible"], "different training tensors")
                for k, v in r["closure"].items():
                    closure[k] = max(closure[k], abs(v))
            counts = r["signed"]["counts"]
            result.update(
                index=digest,
                provider=r["provider"],
                evidence=r["category"],
                paired_strict=r["strict"] if r["strict"] is not None else "",
                inputs=r["pins"]["inputs"],
                train_batch_hash=r["batch"],
                negative_gpp=counts["negative_gpp"],
                negative_root=counts["negative_root"],
            )
            if s in current["assess"]:
                q = current["assess"][s]
                a, _ = store.sealed(home / "assess" / q["permit_dir"], q["permit"])
                result.update(
                    paired_strict=a["strict"],
                    evidence="strict" if a["strict"] else "method" if a["method_pass"] else "failed",
                )
        else:
            verify(not exposures, "missing fitted data")
        if s in remote.TRAIN:
            ix = remote.SITES.index(s)
            if ix == 0:
                result.update(audit="platform control only")
            elif (home / "checks" / f"native-{ix:02}" / "complete.json").is_file():
                check, _ = audit.reviewed(home, s)
                result.update(
                    audit="no compact"
                    if "comparison" not in check
                    else "alert"
                    if check["comparison"]["alert"]
                    else "six daily fields within budget"
                )
            else:
                result.update(audit="not verified")
        production(home, result, ref)
        rows.append(result)
    summary = tally(rows)
    verify(
        summary["total"] == 451
        and sum(x["updates"] for x in rows) == runs[-1]["total_updates"]
        and summary["last_updates"] == runs[-1]["updates"],
        "all assignments",
    )
    return rows, dict(
        runs=runs,
        summary=summary,
        supply=breakdown(rows),
        max_closure=dict(closure),
        available=len(current["sites"]),
        late_added=sorted(set(current["sites"]) - set(last)),
        withdrawn=sorted(set(last) - set(current["sites"])),
        local=local_cost(home),
        endpoint=pin,
        closed=closed,
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        split=plan.SPLIT_SHA,
        source=common.scripts(SOURCES),
    )


def main(a):
    rows, report = build(a.root, a.epoch, a.attempt, a.pin, a.closed)
    print(report["summary"], "available", report["available"], "withdrawn", report["withdrawn"])
    if a.label:
        verify(a.label.isascii() and a.label.isalnum(), "ledger name")
        folder = a.root / data.OUT / "ledger" / a.label
        folder.mkdir(exist_ok=False, parents=True)
        path = folder / "training.tsv"
        with path.open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(store.seal(folder, dict(report, table=sha(path.read_bytes()))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--closed", action="store_true")
    p.add_argument("--label")
    main(p.parse_args())
