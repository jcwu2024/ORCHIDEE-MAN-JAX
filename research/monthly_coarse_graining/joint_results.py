"""Rebuild D7 annual and station scores from sealed forecasts, training traces and input receipts."""

import csv
import io

import numpy as np

from . import joint_archive as backup
from . import joint_common as jc
from . import joint_eval as ev
from . import joint_plan as plan
from . import joint_scores as scores
from . import multisoil_bundle as bundle
from . import teacher50_store as store
from .delivery_capture import sha, verify

SOURCES = tuple(dict.fromkeys((*ev.SOURCES, *backup.SOURCES, "joint_scores", "joint_results")))


def tsv(rows):
    """No rounded columns, including the very small physical discrepancies."""
    verify(rows, "empty table")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, delimiter="\t", lineterminator="\n", restval="NA")
    writer.writeheader()
    for row in rows:
        verify(all(np.isfinite(x) for x in row.values() if isinstance(x, float)), "nonfinite table")
        writer.writerow({k: "NA" if v is None or v == "" else v for k, v in row.items()})
    return buf.getvalue().encode("utf8")


def block_exposure(rows):
    """Other training sites in the same historical block, independent of forecast success."""
    roster = {r["site"]: r for r in plan._rows(plan.HERE / "MULTISOIL_ROSTER.tsv", plan.ROSTER)}
    d4 = {r["site"] for r in ev.table("TEACHER_BULK_SITES.tsv", ev.ORIGINAL) if r["reason"] == "OK"}
    accepted = {r["site"] for r in rows if r["fit_allowed"]}
    verify(len(roster) == 669 and len(d4) == 78 and len(rows) == len(jc.SITES), "roster length")
    verify({r["site"] for r in rows} == set(jc.SITES), "missing station in exposure table")
    verify((accepted | d4).isdisjoint(plan.UNSEEN), "internal diagnostic station used for training")

    def block(s):
        return tuple(int(roster[s][k]) for k in ("block_lon_index", "block_lat_index"))

    for row in rows:
        site = row["site"]
        verify(roster[site]["block_roles"] == "train", "unexpected block")
        lon, lat = block(site)
        row.update(block_lon_index=lon, block_lat_index=lat)
        for k, group in (
            ("d4", d4),
            ("old", accepted.intersection(plan.OLD)),
            ("expanded", accepted),
            ("unseen", set(plan.UNSEEN)),
        ):
            row["same_block_other_" + k] = sum(block(v) == (lon, lat) for v in group if v != site)


def uses(root):
    result = []
    for site in jc.SITES:
        r, pin = jc.use(root, site)
        b = r["budget"]
        signed = r["signed"]
        result.append(
            dict(
                site=site,
                usda=r["njsc"],
                provider=r["provider"],
                group=r["group"],
                original_pass=int(r["strict"]),
                stock_pass=int(b["biomass"]),
                process_pass=int(b["processes"]),
                signed_pass=int(signed["passed"]),
                method_pass=int(r["supervision"]),
                fit_allowed=int(r["train"]),
                over_days=b["over_days"],
                bad_years="|".join(map(str, r["strict_bad_years"])),
                gpp_sign_mismatch=b["signs"],
                worst_scaled_boundary=b["scaled"],
                max_abs_daily=b["max_daily"],
                **{f"daily_{k}": v for k, v in b["by_field"].items()},
                **{
                    f"{kind}_{k}": v
                    for kind, a in b["changes"].items()
                    if kind != "daily"
                    for k, v in zip(scores.STOCK, a, strict=True)
                },
                **{f"sum_abs_{k}": v for k, v in zip(ev.COLUMNS[2:], b["annual_abs_flux"], strict=True)},
                **{f"boundary_{k}": v for k, v in b["boundary"].items()},
                **{f"closure_{k}": v for k, v in r["closure"].items()},
                **signed["counts"],
                nominal_days=signed["days"],
                negative_half_hours=signed["totals"]["negative_half_hours"],
                **dict(zip(("vcmax25", "maint_resp_slope_c", "alloc_min", "residence_time"), r["params"], strict=True)),
                arjv=r["arjv"],
                pin=pin,
                native=r["pins"]["native"],
                cache=r["pins"]["cache"],
                batch=r["batch"],
            )
        )
    block_exposure(result)
    return result


def archived(root, archive):
    rows = []
    verify(archive.name == backup.NAME, "D7 only")
    for site in plan.SITES:
        source, _ = jc.use(root, site)
        for part, keys in backup.PARTS.items():
            name = f"{part}-{site}-01"
            report, token = jc.receipt(root / jc.OUT / "storage" / name, "archive")
            verify(report["site"] == site and report["batch"] == name and report["part"] == part, "bundle ID")
            members = bundle.inspect(archive / name, report["index"])
            verify(set(report["pins"]) == set(keys) and len(members) == len(keys), "archive stages")
            for k in keys:
                entry = members[site + "/" + source["stages"][k]]
                verify(
                    entry["files"]["run.json"]["sha256"] == report["pins"][k] == source["pins"][k],
                    "archived independent evidence",
                )
            row = {
                k: report[k]
                for k in (
                    "site",
                    "part",
                    "batch",
                    "files",
                    "payload",
                    "disk_bytes",
                    "disk_files",
                    "pack_s",
                    "second_read_s",
                    "wall_s",
                    "cpu_s",
                    "free_before",
                    "free_after",
                    "free_n",
                    "index",
                )
            }
            if part == "data":
                for last in ("1995", "2010"):
                    view = report["restored"][last]
                    cold = view["checked"]["base"]
                    verify(view["arms"] == ["base"] and cold["days"] == (int(last) - 1960) * 365, "recovery")
                    row.update({f"{k}_{last}": view[k] for k in ("files", "bytes", "digest")})
                    row["joint_values_" + last] = cold["joint"]["values"]
            rows.append(dict(**row, receipt=token))
    return rows


def runs(root):
    listings = []
    base = root / jc.OUT
    for site in plan.SITES:
        row, _ = jc.use(root, site)
        for k, stage in row["stages"].items():
            listings.append((site, base / "sites" / site / stage, k, row["pins"][k]))
    listings.extend((s, base / "use" / f"{s}-01", "nominal", None) for s in jc.SITES)
    listings.extend((s, base / "storage" / f"{p}-{s}-01", "archive", None) for s in plan.SITES for p in backup.PARTS)
    listings.extend(("pool", base / "fit" / f"{arm}-01", "fit", None) for arm in ev.joint_fit.ARMS)
    listings.extend(
        ("pool", base / "eval" / f"{panel}-{m}-01", "forecast", None) for panel in ev.PANELS for m in ev.MODELS
    )
    result = []
    for site, path, stage, expected in listings:
        record, token = store.sealed(path, expected)
        verify(record["stage"] == stage and record["physics"] == jc.common.native.PHYSICS, "stage")
        files = [p for p in path.rglob("*") if p.is_file()]
        row = dict(
            site=site,
            stage=stage,
            path=path.relative_to(base).as_posix(),
            receipt=token,
            git=record["git"],
            cpu=record["cpu"],
            cpu_s=record["cpu_s"] + record.get("child_cpu_s", 0),
            wall_s=record["wall_s"],
            peak_mib=max(record["peak_mib"], record.get("child_peak_mib", 0)),
            files=len(files),
            bytes=sum(f.stat().st_size for f in files),
        )
        if stage == "native":
            memory = list(record["headroom"].values())
            verify(len(memory) == 50 and record["last_clock"] == 876000, "full reference")
            row.update(
                wait_s=sum(x["wait_s"] for x in memory),
                min_mem=min(x["ram_free_gib"] for x in memory),
                min_commit=min(x["commit_free_gib"] for x in memory),
            )
        result.append(row)
    return result


def annual_rows(proof):
    for (site, model, mode), data in proof.items():
        if data["metrics"] is None:
            continue
        for i, year in enumerate(store.YEARS):
            row = dict(site=site, group=jc.group(site), model=model, mode=mode, year=year)
            for label, key in (("jax", "physical"), ("network", "annual")):
                series = data[key]
                for k, x in zip(ev.COLUMNS, series[i], strict=True):
                    row[f"{label}_{k}"] = x
                for length in (1, 5):
                    if i + 1 < length:
                        continue
                    change = series[i, :2] - (series[i - length, :2] if i >= length else 0)
                    for k, x in zip(scores.STOCK, change, strict=True):
                        row[f"{label}_net{length}_{k}"] = x
            for k, (mae, bias) in zip(ev.PROCESS, data["process"][i], strict=True):
                row[f"mae_{k}"], row[f"bias_{k}"] = mae, bias
            yield row


def collect(root, archive):
    tables = dict(USE=uses(root), FITS=scores.audit_fits(root), STORAGE=archived(root, archive), RUNS=runs(root))
    proof = {}
    for panel in ev.PANELS:
        for m in ev.MODELS:
            scores.read_panel(root, panel, m, proof)
    tables["SCORES"] = [dict(**v["row"], **(v["metrics"] or {})) for v in proof.values()]
    tables["GROUPS"], tables["CHANGES"] = scores.summaries(proof)
    tables["ANNUAL"] = list(annual_rows(proof))
    verify(len(proof) == len(jc.SITES) * len(ev.MODELS) * 2, "incomplete endpoint comparison")
    return tables


def run(args, report):
    tables = collect(args.root, args.archive)
    report["tables"] = {}
    for key, rows in tables.items():
        path = args.output / f"JOINT_{key}.tsv"
        data = tsv(rows)
        with path.open("xb") as file:
            file.write(data)
        verify(path.read_bytes() == data, "publication bytes")
        report["tables"][key] = dict(sha256=sha(data), rows=len(rows), bytes=len(data))
    report["training_hours"] = sum(r["cpu_s"] for r in tables["FITS"]) / 3600
    report["native_hours"] = sum(r["cpu_s"] for r in tables["RUNS"] if r["stage"] == "native") / 3600
    report["total_hours"] = sum(r["cpu_s"] for r in tables["RUNS"]) / 3600


if __name__ == "__main__":
    from pathlib import Path

    p = jc.parser(__doc__)
    p.add_argument("--archive", type=Path, required=True)
    args = p.parse_args()
    jc.job(args, "summary", args.root / jc.OUT / f"report-{args.attempt:02}", SOURCES, run)
