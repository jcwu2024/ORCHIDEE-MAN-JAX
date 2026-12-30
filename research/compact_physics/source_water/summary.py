"""Read-only audit of the old strict dispositions and the independent source-water arms.

Use only the pinned paper columns and the two dated original restart records.
The separate physical group remains separate from all training uses.
"""

import argparse
import csv
import io
import math
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory, oracle
from ..renewal import judge, records
from . import evidence, excerpts, ledger, portable, replay, worker

LABEL = "nine-01"
KEYS = oracle.FIELDS
ROLES = ("train", "test")


def write_rows(path, rows):
    verify(len(rows) > 0, "no rows")
    cols = dict.fromkeys(k for row in rows for k in row)
    stream = io.StringIO(newline="")
    dest = csv.DictWriter(stream, fieldnames=cols, delimiter="\t", lineterminator="\n")
    dest.writeheader()
    dest.writerows(rows)
    buf = stream.getvalue().encode()
    verify(all(len(row) == len(cols) for row in csv.reader(io.StringIO(buf.decode()), delimiter="\t")), "tsv")
    return records.write(path, buf)


def anchors(root, cases):
    """Read only the selected Fortran series and authenticate every available endpoint."""
    catalog = root / oracle.PHYSICAL
    paper = {k: np.full((50, 4), np.nan) for k in evidence.WATER}
    ends = {k: np.full((2, 2), np.nan) for k in evidence.WATER}
    pins = []
    for row in oracle.catalog(catalog, "annual-evidence.csv.gz"):
        k = row["site"]
        if k not in paper:
            continue
        y = int(row["year"])
        i = y - 1961
        verify(y in oracle.YEARS and np.isnan(paper[k][i]).all(), "paper date")
        paper[k][i] = [float(row[name + "_model_F"]) for name in KEYS]
    for row in oracle.catalog(catalog, "original-endpoints.csv"):
        k = row["site"]
        if k not in ends:
            continue
        y = int(row["year"])
        idx = y - 2009
        source = Path(row["path"].replace("\\", "/"))
        path = root / source
        verify(
            y in (2009, 2010)
            and row["status"] == "ok"
            and int(row["k"]) == (y - 1960) * 17520
            and source.parent == Path(cases[k]["actual"]).parent.parent
            and path.resolve(strict=True) == path
            and np.isnan(ends[k][idx]).all()
            and sha(path.read_bytes()) == row["sha"],
            "restart owner",
        )
        ends[k][idx] = [float(row[name]) for name in KEYS[:2]]
        pins.append(dict(site=k, year=y, k=row["k"], path=source.as_posix(), sha=row["sha"]))
    verify(len(pins) == 2 * len(paper) and all(np.isfinite(v).all() for v in (*paper.values(), *ends.values())), "gaps")
    return paper, ends, pins


def clocks(k):
    y, offset = divmod(int(k) - 1, 17520)
    d, t = divmod(offset, 48)
    return dict(k=int(k), year=y + 1961, day=d + 1, step=t + 1)


def biology(key, role, h, paper, ends):
    """200 annual and 4 time-series votes. No endpoint invented from an annual mean."""
    days = h["days"]
    means = oracle.year_means(days)
    dec = days[364::365, 2:4]
    score = oracle.original_score(means, paper)
    bad = judge.deviations(days, paper, score)
    row = dict(site=key, role=role, paper=score["passed"], annual=score["annual"], series=score["series"], **bad)
    summary = []
    for j, k in enumerate(KEYS):
        summary.append(
            dict(
                site=key,
                field=k,
                annual=score["annual_by_field"][j],
                peak_diff=score["peak_signed"][j],
                year_peak=score["year"][j],
                bias=score["bias"][j],
                nrmse=score["nrmse"][j],
                mean_compact=float(means[:, j].mean()),
                mean_paper=float(paper[:, j].mean()),
                mean_diff=float((means[:, j] - paper[:, j]).mean()),
            )
        )
    growth = []
    for j, k in enumerate(KEYS[:2]):
        pair = dec[-2:, j] - ends[:, j]
        growth.append(
            dict(
                site=key,
                stock=k,
                dec1961=dec[0, j],
                dec1995=dec[-16, j],
                dec2009=dec[-2, j],
                dec2010=dec[-1, j],
                paper2009=ends[0, j],
                paper2010=ends[1, j],
                d2009=pair[0],
                d2010=pair[1],
                growth2010=dec[-1, j] - dec[-2, j],
                paper_growth2010=ends[1, j] - ends[0, j],
                d_growth2010=pair[1] - pair[0],
                net_1995_2010=dec[-1, j] - dec[-16, j],
                net_1961_2010=dec[-1, j] - dec[0, j],
                d_change_of_means_1995_2010=(means[-1, j] - means[-16, j]) - (paper[-1, j] - paper[-16, j]),
                d_change_of_means_1961_2010=(means[-1, j] - means[0, j]) - (paper[-1, j] - paper[0, j]),
            )
        )
    annual = list(judge.stocks(dict(key=key, role=role), None, h, paper, ends))
    for i, r in enumerate(annual):
        for j, k in enumerate(KEYS):
            r[k + "_within"] = abs(r[k + "_diff"]) <= 1e-5 + 1e-3 * abs(paper[i, j])
    return row, summary, growth, annual


def details(site, x, proof):
    """One row per distinct half-hour, even when multiple thresholds fire."""
    z = x["clock"]
    verify(len(z) == proof["total"] and (np.diff(z) > 0).all(), "clock order")
    soil, snow, combined = (abs(x[k]) >= ledger.LIMIT for k in ledger.CHANNELS)
    verify(
        (soil | snow | combined).all()
        and int(soil.sum()) == proof.get("soil", {}).get("fortran", {}).get("rows", 0)
        and int(snow.sum()) == proof["snow_count"],
        "coverage",
    )
    q = (x["a"] * x["tri"][:, -1] + x["b"]) / 48
    zeros = ("previous_snow", "snow_mass", "vevapsno", "melt", "subsinksoil")
    allgone = (x["snowfall"] > 0) & (x["snow_balance"] == -x["snowfall"])
    for name in zeros:
        allgone &= x[name] == 0
    capped = (x["init_drain"] > 0) & (x["corrected"] == 0) & (x["check_tr"] > x["init_drain"])
    for i, k in enumerate(z):
        yield dict(
            site=site,
            **clocks(k),
            bad_soil=soil[i],
            bad_snow=snow[i],
            bad_combined=combined[i],
            **{
                name: x[name][i]
                for name in (
                    *ledger.CHANNELS,
                    "canopy_balance",
                    "init_drain",
                    "check_tr",
                    "correction",
                    "corrected",
                    "drainage",
                    "runoff",
                    "defect",
                    "ground",
                    "top",
                    "snowfall",
                    *zeros,
                )
            },
            bottom_bin=x["bin"][i, -1],
            bottom_in=x["mc"][i, -1],
            bottom_after=x["tri"][i, -1],
            implicit=q[i],
            implicit_plus_soil=q[i] + x["soil_balance"][i],
            post_correction_minus_soil=x["check_tr"][i] + x["correction"][i] - x["soil_balance"][i],
            zero_drain_capped=bool(capped[i]),
            snow_flux_pattern=bool(allgone[i]),
        )


def source_replays(site, ev, proof):
    soil = proof.get("soil")
    thin = proof.get("thin")
    soil_rows = [r for r in ev if r["bad_soil"]]
    snow_rows = [r for r in ev if r["bad_snow"]]
    out = dict(
        site=site,
        warnings=len(ev),
        snow=len(snow_rows),
        soil=len(soil_rows),
        snow_gone_flux=sum(r["snow_flux_pattern"] for r in snow_rows),
        soil_capped=sum(r["zero_drain_capped"] for r in soil_rows),
        extra_only=sum(not (r["bad_soil"] or r["bad_snow"]) for r in ev),
    )
    if thin is not None:
        verify(
            thin["k"] == ev[0]["k"] and thin["pin"] == replay.THIN[site[:3]] and thin["repeat_bits_changed"] == 0,
            "thin reset",
        )
        out.update({"thin_" + k: v for k, v in thin.items()})
    if soil:
        for name in ("fortran", "full"):
            data = soil[name]
            verify(data["repeat_bits_changed"] == 0, "local repeat")
            out.update(
                {
                    name + "_" + k: data[k]
                    for k in (
                        "rows",
                        "above",
                        "negative",
                        "zero_corrected",
                        "signed",
                        "absolute",
                        "peak_remaining_gap",
                        "peak_implicit_gap",
                        "max_cancel_error",
                        "peak_check_difference",
                    )
                }
            )
            out[name + "_different"] = ",".join(map(str, data["different"]))
            out[name + "_tri_gap"] = data["max_delta"]["tri"]
        out.update(
            full_k=",".join(str(z["compact"]["clock"]) for z in soil["samples"]),
            dense_gap=soil["peak_dense_delta"],
            dense_plus_soil=soil["peak_dense_mass"],
            compact_plus_implicit=max(abs(r["implicit_plus_soil"]) for r in soil_rows),
            peak_post_correction_gap=max(abs(r["post_correction_minus_soil"]) for r in soil_rows),
            with_ice=soil["frozen"],
            peak_runoff=soil["peak_runoff"],
        )
    return out


def checks(site, m, result, hist):
    """Retain the old vote even for new full-length integrations."""
    observed = m["strict_replay"]["observed"]
    old = m["prior"]
    verify(
        old["k"] == result["first"] == m["strict_replay"]["k"]
        and not result["disposition"]
        and old["through"] == clocks(old["k"])["year"] - 1,
        "changed onset",
    )
    annual = m["annual_water"]
    out = dict(
        site=site,
        old_pin=old["receipt"],
        pin=result["pin"],
        role=old["role"],
        old_safe=old["through"],
        first_k=old["k"],
        strict_message=observed["message"],
        inlet=observed["inlet_hash"],
        same_year_steps=observed["observed_steps"],
        inlet_values=observed["before"]["values"],
        **{k + "_bit_changes": d["bits_different"] for k, d in m["prefix"].items()},
        **{
            k + "_bit_changes": observed[k]["bits_different"]
            for k in ("before", "through", "source_terms", "old_terms")
        },
        cuts=",".join(sorted(m["restarts"])),
        cuts_passed=len(m["restarts"]),
        restart_bits=sum(r["bits_different"] for r in m["restarts"].values()),
        restart_water_bits=sum(r["bits_different"] for r in m["water_restarts"].values()),
        producer_control=result["producer_control"],
        uptake_error=float(abs(hist["uptake_error"]).max()),
        solve_defect=max(v["solve_defect"] for v in annual.values()),
        **m["closure"]["closure"],
        wall_s=m["wall_s"],
        cpu_s=m["cpu_s"],
        peak_kib=m["rss_kib"],
    )
    return out


def transport(folder, label, cases, issued_pin):
    original = records.data(folder / "results" / ("portable-" + label + ".json"), issued_pin)
    local = portable.report(folder / "results" / label, label, cases)
    verify(
        original["system"] == "Linux"
        and not original["reduction_differences"]
        and all(local[k] == original[k] for k in ("script", "hash", "verified")),
        "not bit-reproducible canonical records",
    )
    return local


def local_replays(root, folder, label, pin):
    result = records.data(folder / "results" / ("equations-" + label + ".json"), pin)
    verify(
        result["code"] == replay.EXEC
        and result["label"] == label
        and result["script"] == sha(Path(replay.__file__).read_bytes())
        and result["source"] == replay.SOURCE
        and sha(excerpts.hydrol(root).encode("ascii")) == replay.SOURCE["soil"]
        and sha(excerpts.snow(root).encode("ascii")) == replay.SOURCE["thin"],
        "local source identity",
    )
    return result["sites"]


def analyze(root, tag, eq_pin, linux_pin):
    folder = root / inventory.ROOT / evidence.NEW
    dest = folder / tag
    verify(re.fullmatch("assessment-[0-9]{2}", tag) and not dest.exists(), "new assessment directory required")
    plan = records.data(folder / "deploy/cases.json", worker.CASES)
    verify(evidence.bindings(root) == plan, "changed prior runs")
    cases = plan["cases"]
    ref, ends, pins = anchors(root, cases)
    pilots = transport(folder, "pilot-01", cases, "881e78e3dfbb8cd3efd45da64d9a7f2027eb6a977edc4e934494724be11a6f82")
    sample = local_replays(root, folder, "pilot-01", "5ed94058d4c9bb6c4256ecf06a9b3235ea95ffe9e285d07d789a85f516b0a0ef")
    verify(all(v["producer_control"] for v in pilots["verified"]["sites"].values()), "pilot")
    verify(all(v["pin"] == pilots["verified"]["sites"][k]["pin"] for k, v in sample.items()), "local pilot")
    checksums = transport(folder, LABEL, cases, linux_pin)
    answers = local_replays(root, folder, LABEL, eq_pin)
    table = {
        r: {
            k: []
            for k in (
                "sites",
                "controls",
                "source",
                "events",
                "water",
                "annual-water",
                "fields",
                "growth",
                "annual",
                "endpoints",
            )
        }
        for r in ROLES
    }
    for key in evidence.WATER:
        site = checksums["verified"]["sites"][key]
        matched = answers[key]
        role = cases[key]["role"]
        home = folder / "results" / LABEL / role / key
        m, pin = records.read(home, portable.CODE, key, "nine", tables=False)
        verify(m["through"] == 2010 and pin == site["pin"] == matched["pin"], "incomplete or incorrect replay")
        hist = records.load(home, m, "history")
        ev = list(details(key, records.load(home, m, "events"), matched))
        verify(len(ev) == site["warnings"], "scope")
        controls = checks(key, m, site, hist)
        record, stats, growth, annual = biology(key, role, hist, ref[key], ends[key])
        source = source_replays(key, ev, matched)
        joint = site["fsum"]["combined_balance"]
        record.update(
            through=m["through"],
            strict_water=site["disposition"],
            first_warning=site["first"],
            original_stop=cases[key]["k"],
            distinct_steps=len(ev),
            soil=source["soil"],
            snow=source["snow"],
            peak_mm=joint["peak_signed"],
            k_peak=joint["peak_k"],
            signed_mm=joint["signed"],
            absolute_mm=joint["absolute"],
            controls=site["producer_control"],
            permit_teacher=False,
            permit_assimilation=False,
            full_chain=False,
        )
        out = table[role]
        out["sites"].append(record)
        out["controls"].append(controls)
        out["events"].extend(ev)
        out["source"].append(source)
        out["fields"].extend(stats)
        out["growth"].extend(growth)
        out["annual"].extend(annual)
        out["endpoints"].extend(row for row in pins if row["site"] == key)
        for k, r in site["fsum"].items():
            out["water"].append(dict(site=key, channel=k, **r))
            for year, report in m["annual_water"].items():
                out["annual-water"].append(
                    dict(site=key, channel=k, year=year, **report[k], solve_defect=report["solve_defect"])
                )
        print(
            key,
            site["producer_control"],
            len(ev),
            joint["peak_signed"],
            joint["signed"],
            record["annual"],
            record["series"],
            record["first"],
        )
    dest.mkdir()
    manifest = {}
    for role, data in table.items():
        target = dest / role
        target.mkdir()
        for name, entries in data.items():
            manifest[role + "/" + name + ".tsv"] = write_rows(target / (name + ".tsv"), entries)
    for name, report in (("pilot-01", pilots), (LABEL, checksums)):
        # Reproducibility diagnostics only. Never change the producer's votes.
        manifest[name + "-transport.json"] = records.write(dest / (name + "-transport.json"), records.encode(report))
        gaps = report["reduction_differences"]
        if gaps:
            manifest[name + "-gaps.tsv"] = write_rows(dest / (name + "-gaps.tsv"), gaps)
        print("transfer", name, report["hash"], len(gaps), max((math.fabs(r["gap"]) for r in gaps), default=0))
    receipt = dict(
        files=manifest,
        job=portable.JOBS[LABEL],
        deck_list=worker.CASES,
        source=portable.CODE,
        equations=eq_pin,
        reader=linux_pin,
        paper={k: oracle.PINS[k] for k in ("annual-evidence.csv.gz", "original-endpoints.csv")},
        script=sha(Path(__file__).read_bytes()),
        release=False,
        teacher=False,
        gradient=False,
    )
    print("report", records.write(dest / "report.json", records.encode(receipt)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tag")
    cli.add_argument("equations")
    cli.add_argument("reader")
    a = cli.parse_args()
    analyze(a.root.resolve(strict=True), a.tag, a.equations, a.reader)
