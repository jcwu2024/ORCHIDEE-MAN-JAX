"""D3 release builder. Only complete, independently rechecked training cohorts are eligible."""

import argparse
import hashlib
import json
from pathlib import Path

from . import teacher50_report as pilot
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_batch as batch
from . import teacher_bulk_design as design
from . import teacher_bulk_inputs as inputs
from .delivery_capture import sha, verify
from .fit_water import scripts

SOURCES = (*batch.SOURCES, "teacher50_report", "teacher_bulk_release", "teacher_bulk_report")
NAMES = ("P1", "P2", "P3")


def candidates(cohort):
    verify(cohort in NAMES, "cohort")
    return tuple(site for name in batch.BATCHES[: NAMES.index(cohort) + 1] for site in batch.sites(name))


def read_batches(root, cohort):
    evidence, results = {}, {}
    for group in batch.BATCHES[: NAMES.index(cohort) + 1]:
        paths = sorted((root / bulk.OUT).glob("batch-" + group[:2] + "-[0-9][0-9]"))
        done = [p for p in paths if (p / "complete.json").is_file()]
        verify(len(done) == 1 and done[0] == paths[-1], "need a single completed batch " + group)
        report, digest = store.sealed(done[0])
        verify(
            report["contract"] == bulk.contract()
            and report["design"] == design.TABLE_SHA256
            and report["source"] == scripts(batch.SOURCES)
            and report["batch"] == group
            and tuple(report["sites"]) == tuple(report["results"]) == batch.sites(group),
            "batch identity",
        )
        evidence[group] = dict(
            path=done[0].name,
            digest=digest,
            wall_s=report["wall_s"],
            cpus=report["cpus"],
            previous=[p.name for p in paths[:-1]],
        )
        results.update(report["results"])
    verify(tuple(results) == candidates(cohort), "incomplete cohort")
    return evidence, results


def tally(rows):
    verify(len(rows) == len({row["site"] for row in rows}), "duplicate site")
    accepted = [r for r in rows if r["base"]]
    extra = [r for r in accepted if r["extra"]]
    verify(
        all(
            (r["base"] or not r["extra"])
            and (r["fit_last"] in (1966, 1995))
            and (not r["extra"] or r["site"] in design.selected_sites())
            for r in rows
        ),
        "invalid arm membership",
    )
    eligible = set(design.selected_sites()) & {r["site"] for r in rows}
    return dict(
        candidates=len(rows),
        base_sites=len(accepted),
        extra_eligible=len(eligible),
        extra_sites=len(extra),
        failed_base=len(rows) - len(accepted),
        unavailable_extra=len(eligible) - len(extra),
        short_sites=sum(1 for r in accepted if r["fit_last"] == 1966),
        nominal_arms=len(rows) * 5 + len(eligible) * 4,
        accepted_arms=len(accepted) * 5 + len(extra) * 4,
        training_years=sum((r["fit_last"] - 1960) * (9 if r["extra"] else 5) for r in accepted),
    )


def summarize_site(row, group):
    failure = row["failure"] or {}
    active = failure.get("active") or {}
    return dict(
        site=row["site"],
        priority=group,
        last=row["fit_last"],
        base=5 if row["base"] else 0,
        extra=4 if row["extra"] else 0,
        extra_planned=4 if row["site"] in design.selected_sites() else 0,
        failed=failure.get("stage") or "NA",
        arm=active.get("arm") or "NA",
        year=active.get("year") or failure.get("first_unfinished_year") or "NA",
        reason=" ".join(str(failure.get("reason") or "OK").split()),
    )


def costs(root, site, entries):
    """Count successful, failed and interrupted attempts without charging the D2 pilot twice."""
    out = []
    for stage, terminal in entries.items():
        parent = bulk.station(root, site)
        paths = sorted(parent.glob(stage + "-[0-9][0-9]"))
        verify(paths and paths[-1].name == terminal["folder"], "unregistered attempt")
        for folder in paths:
            if (folder / "complete.json").exists():
                r, digest = store.sealed(folder, terminal["digest"])
                status = "passed"
            elif (folder / "failure.json").exists():
                raw = (folder / "failure.json").read_bytes()
                r, digest = json.loads(raw), sha(raw)
                status = (
                    "unsupported"
                    if terminal.get("digest") == digest and terminal["status"] == "unsupported"
                    else "failed"
                )
            else:
                r, digest, status = {}, None, "interrupted"
            out.append(
                dict(
                    site=site,
                    stage=stage,
                    attempt=folder.name,
                    status=status,
                    cpu=r.get("cpu", "NA"),
                    cpu_s=r.get("cpu_s", "NA"),
                    wall_s=round(r["wall_s"], 5) if "wall_s" in r else "NA",
                    peak_mib=round(r["peak_mib"], 3) if "peak_mib" in r else "NA",
                    digest=digest or "NA",
                    **pilot.size(folder),
                )
            )
        if stage in ("base", "extra"):
            archive = parent / (stage + "-blocks")
            if archive.exists():
                out.append(
                    dict(
                        site=site,
                        stage=stage,
                        attempt=archive.name,
                        status="archive",
                        cpu="NA",
                        cpu_s=0,
                        wall_s=0,
                        peak_mib="NA",
                        digest="NA",
                        **pilot.size(archive),
                    )
                )
    return out


def profile(root, site, row, checks):
    """Keep actual parameter values, endpoint stocks and physical checks in one row per trajectory."""
    expected = [*bulk.BASE] if row["base"] else []
    if row["extra"]:
        expected.extend(bulk.EXTRA)
    by_arm = {item["arm"]: item for item in checks}
    verify(len(by_arm) == len(checks) and set(by_arm) == set(expected), "validated arm count")
    result = []
    for group in ("base", "extra"):
        if not row[group]:
            continue
        if site in store.SITES and group == "base":
            directory = root / bulk.D2 / site / "accept01"
        else:
            directory = inputs.successful(root, site, "accept" if group == "base" else "augment")
        accepted, _ = store.sealed(directory, row[group])
        for key, arm in accepted["arms"].items():
            verify(key in by_arm and arm["audit"]["last_clock"] == 876000, "verified endpoint")
            checked = by_arm[key]
            audit, link = arm["audit"], arm["link"]
            verify(
                checked["site"] == site and checked["days"] == 18250 and checked["fields"] == 54, "trajectory evidence"
            )
            values = dict(zip(bulk.AXES, link["params"], strict=True))
            result.append(
                dict(
                    site=site,
                    group=group,
                    arm=key,
                    **values,
                    days=checked["days"],
                    clock=audit["last_clock"],
                    fields=checked["fields"],
                    first_max_abs=arm["first"]["max_abs"],
                    base_max_abs=arm.get("daily", {}).get("max_abs", "NA"),
                    **audit["closure"],
                    min_soil_K=audit["min_soil_K"],
                    AGB2010=audit["endpoint"]["AGB"],
                    BGB2010=audit["endpoint"]["BGB"],
                    **audit["sums"],
                    zero_days=audit["zero_days"],
                )
            )
    return result


def storage(root, cohort):
    folder = root / bulk.OUT
    # Job subdirectories under 021 may also contain network measurements.
    paths = [folder / "files-01"]
    for group in batch.BATCHES[: NAMES.index(cohort) + 1]:
        paths.extend(folder.glob("batch-" + group[:2] + "-[0-9][0-9]"))
    paths.extend(bulk.station(root, site) for site in candidates(cohort) if batch.schedule(site))
    items = [pilot.size(p) for p in paths]
    return dict(
        bytes=sum(a["bytes"] for a in items),
        files=sum(a["files"] for a in items),
        directories=len(paths) + sum(a["directories"] for a in items),
    )


def render(root, cohort):
    from .teacher_bulk_release import verify_site

    _, files = inputs.checked_files(root)
    source, _ = store.sealed(root / bulk.OUT / "files-01", files)
    evidence, results = read_batches(root, cohort)
    rows, checks, resources, outcomes = [], [], [], []
    for group in evidence:
        for site in batch.sites(group):
            entries = results[site]
            row, verified = verify_site(root, site, entries, deep=True)
            verify(site == row["site"], "identity")
            rows.append({k: row[k] for k in ("site", "fit_last", "inputs", "base", "extra", "failure")})
            checks.extend(profile(root, site, row, verified))
            resources.extend(costs(root, site, entries))
            outcomes.append(summarize_site(row, group))
            print(group, site, len(verified), outcomes[-1]["reason"], flush=True)
    total = tally(rows)
    verify(total["accepted_arms"] == len(checks), "accepted count")
    tables = {"sites.tsv": pilot.table(outcomes), "checks.tsv": pilot.table(checks), "cost.tsv": pilot.table(resources)}
    record = dict(
        contract=bulk.contract(),
        design=design.TABLE_SHA256,
        cohort=cohort,
        batches=evidence,
        files=files,
        source=scripts(SOURCES),
        totals=total,
        sites=rows,
        cpu_s=source["cpu_s"] + sum(r["cpu_s"] for r in resources if r["cpu_s"] != "NA"),
        incomplete_cpu=sum(1 for r in resources if r["cpu_s"] == "NA"),
        d3=storage(root, cohort),
        d2=bulk.pilot()["totals"],
        tables={k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in tables.items()},
    )
    return record, tables


def folder(root, cohort):
    verify(cohort in NAMES, "cohort")
    return root / bulk.OUT / ("release-" + cohort + "-01")


def read(root, cohort, digest):
    verify(isinstance(digest, str) and len(digest) == 64, "external release pin")
    path = folder(root, cohort)
    record, _ = store.sealed(path, digest)
    rows = record["sites"]
    verify(
        record["contract"] == bulk.contract()
        and record["design"] == design.TABLE_SHA256
        and record["cohort"] == cohort
        and tuple(r["site"] for r in rows) == candidates(cohort)
        and record["totals"] == tally(rows)
        and record["files"] == inputs.FILES
        and set(record["tables"]) == {"sites.tsv", "checks.tsv", "cost.tsv"},
        "unrecognized release",
    )
    for name, pin in record["tables"].items():
        pilot.asset(path / name, pin)
    return record


def release(root, cohort, create=False):
    target = folder(root, cohort)
    verify(target.exists() != create, "release already exists or missing")
    report, tables = render(root, cohort)
    if create:
        target.mkdir()
        for name, value in tables.items():
            with (target / name).open("xb") as stream:
                stream.write(value.encode("utf-8"))
        digest = store.seal(target, report)
    else:
        _, digest = store.sealed(target)
    verify(read(root, cohort, digest) == json.loads(json.dumps(report)), "release changed")
    print("release", cohort, digest, report["totals"], report["d3"], report["cpu_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--cohort", choices=NAMES, required=True)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    release(args.root, args.cohort, args.create)
