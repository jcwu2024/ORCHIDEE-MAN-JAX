"""Reconcile two independent cold runs and the local Fortran/JAX replays.

Receipt validation and agreement are separate. A local physical match never
updates a strict vote, an annual threshold, a training split or a release.
"""

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory, oracle
from ..renewal import records
from . import coefficients, contract, evidence, guard, replay, summary, thin_check, worker

ASSESS = "105ccda6e35f15e86e21cd847bfebe33b337b89b8ccce1088128374012479ffa"
SAMPLE = "509d37324c73afa72ef915c80a1a1c4eaf2f097afb178c6d769d375727c1c88f"
SAMPLE_LOCAL = "027d90c1e26a6d5485b5c232d7197b01e9d5f29b5824a6635676ef7895512f5f"
JOB = "17804586"
RESTARTS = "481aa7b5ce7031479cf6e8d4498c46c1f60cf5f042a5c8741d02b3880aa79ee0"
ARCHIVE = "6a006d79808fc4a14f967239fd4938bc7e5ecbfe"
PROVENANCE = "d8a6da75bfaa0ba0b365e98514c2e2673a80550eb735ebda32c99ea420c04d54"
INDEPENDENT = "ea820e6653a5840d311d446b5c92d1b6158837e6886bed75121ee8cdae7a3cca"


def check_bounds(years, bounds):
    verify(sorted(map(int, bounds)) == list(years), "incomplete infiltration record")
    for x in bounds.values():
        low, high, flux, over = (x[k] for k in ("min_total", "maximum", "min_flux", "max_over"))
        verify(
            x["steps"] == 17520
            and re.fullmatch("[a-f0-9]{64}", x["arrays"])
            and all(map(math.isfinite, [low, high, flux, over]))
            and -contract.MIN_SECHIBA <= low <= high
            and over <= contract.MIN_SECHIBA,
            "invalid infiltration record",
        )
    return dict(
        steps=sum(x["steps"] for x in bounds.values()),
        min_total=min(x["min_total"] for x in bounds.values()),
        max_total=max(x["maximum"] for x in bounds.values()),
        min_flux=min(x["min_flux"] for x in bounds.values()),
        max_over=max(x["max_over"] for x in bounds.values()),
    )


def same_branch(row, snow):
    """Did both local replays show the same mechanism and cross the original threshold?"""
    verify(all(math.isfinite(v) for v in row.values()), "non-finite replay")
    if snow:
        return (
            row["tiny"]
            and row["before"] > 0
            and row["after"] == row["melt"] == row["source_melt"] == 0
            and row["compact"] <= -contract.LIMIT
            and row["fortran"] <= -contract.LIMIT
            and row["full_changed"] == row["full_repeat"] == 0
        )
    return (
        row["delta"] > row["before"] >= 0
        and row["after"] == 0
        and max(row["implicit"], row["dense_implicit"]) < 0
        and min(row["compact"], row["fortran"], row["full"]) >= contract.LIMIT
        and row["full_bin"] == row["fortran_bin"] == 0
    )


def voted(home, role):
    folder = home / "assessment-01"
    proof = records.data(folder / "report.json", ASSESS)
    name = role + "/sites.tsv"
    raw = inventory.pinned(folder / name, proof["files"][name])
    rows = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))
    return {row["site"]: row for row in rows}


def verify_tables(prev, m, check, run):
    """All shared tables are content-addressed. The expanded event table has a separate pin."""
    verify(m["files"].keys() == run["files"].keys() == check["compared"].keys(), "different tables")
    values = 0
    for k, old in m["files"].items():
        proof = check["compared"][k]
        verify(
            proof["equal"]
            and proof["fields"] == old["fields"]
            and proof["arrays"] == old["arrays"]
            and (k == "events" or run["files"][k]["arrays"] == old["arrays"]),
            "unequal " + k,
        )
        # Prior arrays were individually verified in assessment-01. Check the archived bytes here.
        inventory.pinned(prev / (k + ".npz"), old["sha"])
        values += proof["count"]
    return values


def event_rows(key, check, result, folder, prev, m):
    if result is None:
        verify(key == guard.PILOT[0] and not check["files"] and m["audit"]["strict"], "missing event")
        return []
    x = records.load(prev, m, "events")
    obs = records.load(folder, check, "events")
    snow = result["kind"] == "snow"
    verify(snow == (key in evidence.GROUPS[0]) and result["prior"] == check["prior_pin"], "wrong source")
    for field in ("clock", "soil_balance", "snow_balance"):
        np.testing.assert_array_equal(obs[field], x[field])
    verify(contract.infiltration_ok(obs["infilt_tot"], obs["flux_infilt"], np), "event infiltration")
    out = []
    for i, (k, row) in enumerate(zip(x["clock"], result["rows"], strict=True)):
        verify(
            k == row["k"]
            and x[result["kind"] + "_balance"][i] == row["compact"]
            and row["gap"] == row["fortran"] - row["compact"],
            "local alignment",
        )
        out.append(
            dict(
                site=key,
                **summary.clocks(k),
                kind=result["kind"],
                same_branch=same_branch(row, snow),
                bin_bottom=x["bin"][i, -1],
                infilt_tot=obs["infilt_tot"][i],
                flux_infilt=obs["flux_infilt"][i],
            )
        )
        out[-1].update(row)
    verify(out and out[0]["k"] == m["prior"]["k"], "onset")
    return out


def inspect(results, meta, key, receipt, case, local, vote):
    part = Path(case["role"]) / key
    folder, prev = results / meta["label"] / part, results / meta["base"] / part
    check = records.data(folder / "check.json", receipt)
    run = records.data(folder / "observed.json", check["run"])
    m, pin = records.read(prev, guard.CODE, key, meta["scope"], tables=False)
    verify(
        receipt == (folder / "receipt").read_text().strip()
        and all(check[k] == run[k] == v for k, v in meta.items())
        and check["key"] == run["key"] == key
        and check["prior_pin"] == pin
        and check["no_change"]
        and check["controls_ok"]
        and check["ok"]
        and not any(obj[p] for obj in (check, m, run) for p in ("release", "teacher", "assimilation"))
        and m["prior"] == run["prior"] == case
        and m["input"] == run["input"]
        and sha(records.encode(m["input"])) == case["inputs"]
        and m["status"] == run["status"] == ("complete" if vote else "probe")
        and m["annual_water"] == run["annual_water"]
        and run["infiltration"] == check["bounds"]
        and (local is None or local["added"] == receipt),
        "identity or control " + key,
    )
    count = verify_tables(prev, m, check, run)
    rows = event_rows(key, check, local, folder, prev, m)
    if rows:
        verify(
            worker.compare_valid(run, vanilla=not vote) and run["strict_replay"]["k"] == case["k"],
            "strict counterfactual",
        )
    if "section" in m:
        years = [summary.clocks(case["k"])["year"]]
        verify(run["section_restart"]["bits_different"] == 0, "non-repeatable short window")
    else:
        years = range(1961, 2011 if vote else 1963)
        verify(
            m["audit"] == run["audit"]
            and m["audit"]["warnings"] == len(rows)
            and run["restarts"]
            and run["restarts"].keys() == run["water_restarts"].keys() == m["restarts"].keys()
            and all(
                x["bits_different"] == 0
                for name in ("prefix", "restarts", "water_restarts")
                for x in run[name].values()
            ),
            "discontinuous",
        )
    if vote:
        verify(
            vote["strict_water"] == "False"
            and int(vote["distinct_steps"]) == len(rows)
            and int(vote["first_warning"]) == case["k"]
            and run["validated_days"] == 18250
            and run["through"] == 2010
            and run["closure"] == m["closure"],
            "votes",
        )
    status = dict(
        site=key,
        role=case["role"],
        **check_bounds(years, check["bounds"]),
        restarts=len(run.get("restarts", {})),
        window_replay="section" in m,
        first=case["k"],
        common_tables=len(m["files"]),
        common_values=count,
        warnings=len(rows),
        local_match=sum(x["same_branch"] for x in rows),
        peak_gap_mm=max((abs(x["gap"]) for x in rows), default=None),
        strict=not rows,
        paper=vote.get("paper"),
        full_chain=False,
        teacher=False,
        gradient=False,
        previous=pin,
        guard=receipt,
        observation=check["run"],
    )
    return status, rows


def combine(home, label, pins, eq):
    pilot = label == "sentinel-01"
    target = set(guard.PILOT if pilot else evidence.WATER)
    verify(len(pins) == (1 if pilot else 2), "rank count")
    cases = records.data(home / "deploy/cases.json", worker.CASES)["cases"]
    results = home / "results"
    src = records.data(results / ("equations-" + label + ".json"), eq)
    verify(
        src["execution"] == guard.CODE
        and src["source"] == replay.SOURCE
        and src["label"] == label
        and src["worker"] == sha(Path(thin_check.__file__).read_bytes())
        and src["tickets"] == list(pins)
        and src["replay"] == thin_check.REPLAY
        and not src["release"]
        and set(src["results"]) == target - {guard.PILOT[0]}
        and sha(Path(guard.__file__).read_bytes()) == thin_check.GUARD
        and sha(Path(contract.__file__).read_bytes()) == thin_check.CONTRACT,
        "wrong replay",
    )
    votes = {} if pilot else {k: v for role in summary.ROLES for k, v in voted(home, role).items()}
    seen, status, rows = set(), [], []
    for rank, pin in enumerate(pins):
        folder = results / label
        read = records.data(folder / f"read-{rank}.json", pin)
        m = records.data(folder / f"rank-{rank}.json", read["rank_sha"])
        meta = dict(
            job=None if pilot else JOB,
            label=label,
            rank=rank,
            proof="-" if pilot else SAMPLE,
            scope="pilot" if pilot else "nine",
            cases=worker.CASES,
            script=thin_check.GUARD,
            guard=thin_check.CONTRACT,
            release=False,
            code=guard.CODE,
            base=guard.TEST if pilot else guard.BASE,
        )
        verify(
            all(read[k] == m[k] == v for k, v in meta.items())
            and read["verified"] == m["results"]
            and not seen.intersection(m["results"]),
            "rank",
        )
        for key, token in m["results"].items():
            verify(key in target, "out of scope")
            entry, detail = inspect(
                results, meta, key, token, cases[key], src["results"].get(key), {} if pilot else votes[key]
            )
            status.append(entry)
            rows.extend(detail)
            seen.add(key)
            print(key, entry["steps"], entry["restarts"], len(detail), entry["local_match"], entry["peak_gap_mm"])
    verify(seen == target, "coverage")
    return status, rows


def independent(root, rows):
    """Match the second mineral replay by station, receipt and clock, never by row number alone."""
    home = root / inventory.ROOT / evidence.NEW
    new = records.data(home / "results/coefficients-01.json", INDEPENDENT)
    config = records.data(home / "deploy/tables.json", new["plan"])
    verify(
        new["script"] == sha(Path(coefficients.__file__).read_bytes())
        and new["soil"] == coefficients.BINARY
        and new["replay"] == thin_check.REPLAY
        and not new["release"]
        and not config["release"]
        and config["code"] == guard.CODE
        and set(evidence.WATER) == new["cases"].keys() == config["cases"].keys()
        and config["program"]
        == sha(coefficients.emit(root).encode("ascii"))
        == sha((home / "deploy/tables.f90").read_bytes()),
        "table rebuild",
    )
    extra = {}
    for key, item in new["cases"].items():
        plan = config["cases"][key]
        verify(item["pin"] == plan["pin"], "source run")
        for row in item["events"]:
            slot = key, row["k"]
            verify(slot not in extra and all(math.isfinite(x) for x in row.values()), "invalid rebuilt replay")
            extra[slot] = row
    for row in rows:
        if row["kind"] == "soil":
            y = extra.pop((row["site"], row["k"]))
            verify(
                row["compact"] == y["compact"]
                and row["bin_bottom"] == y["bottom"]
                and y["gap"] == y["fortran"] - y["compact"],
                "different table replay event",
            )
            row.update(
                rebuilt_mm=y["fortran"],
                rebuilt_gap_mm=y["gap"],
                rebuilt_implicit_mm=y["implicit"],
                rebuilt_tri_abs=y["tri_abs"],
                rebuilt_bins_changed=y["bin_changes"],
                rebuilt_branch=(
                    y["bin_changes"] == 0
                    and y["implicit"] < 0
                    and y["check"] > y["drain"] >= 0
                    and y["after"] == 0
                    and y["fortran"] >= contract.LIMIT
                ),
            )
    verify(not extra, "unclaimed rebuild events")


def historical_means(root):
    """Five training sites only. Shared onset years are leads, never same-input certification."""
    folder = root / inventory.ROOT / evidence.NEW
    paper = root / oracle.PHYSICAL
    doc = inventory.pinned(paper.parent / "REPRODUCE.md", PROVENANCE).decode()
    verify(ARCHIVE in doc, "historical run")
    prior = folder / "assessment-01"
    manifest = records.data(prior / "report.json", ASSESS)["files"]
    table = inventory.pinned(prior / "train/annual.tsv", manifest["train/annual.tsv"])
    values = list(csv.DictReader(table.decode().splitlines(), delimiter="\t"))
    compact = {(r["key"], int(r["year"])): r for r in values}
    votes = voted(folder, "train")
    verify(
        len(values) == len(compact) == len(votes) * 50 and set(votes) == set(sum(evidence.GROUPS[:2], ())),
        "training only",
    )
    specs = {r["site"]: r for r in oracle.catalog(paper, "station-evidence.csv") if r["site"] in votes}
    old = [r for r in oracle.catalog(paper, "annual-evidence.csv.gz") if r["site"] in votes]
    historical = {(r["site"], int(r["year"])): r for r in old}
    verify(len(old) == len(historical) and historical.keys() == compact.keys(), "annual clock")

    def first_fields(x, y):
        over = abs(x - y) > 1e-5 + 1e-3 * abs(y)
        if not over.any():
            return ""
        return ",".join(k for k, f in zip(oracle.FIELDS, over[over.any(axis=1)][0], strict=True) if f)

    for site, vote in votes.items():
        original = specs[site]
        m, _ = records.read(folder / "results/nine-01/train" / site, guard.CODE, site, "nine", tables=False)
        verify(
            original["def_sha"] == m["prior"]["original"]
            and all(float(original[k]) == v for k, v in m["input"]["effective"].items()),
            "deck identity",
        )

        def annual(data, suffix):
            return np.array([[float(data[site, y][name + suffix]) for name in oracle.FIELDS] for y in oracle.YEARS])

        reference = annual(historical, "_model_F")
        np.testing.assert_array_equal(reference, annual(compact, "_paper"))
        current, previous = annual(compact, "_mean"), annual(historical, "_model_J")
        lhs = oracle.original_score(current, reference)
        rhs = oracle.original_score(previous, reference)
        pair = oracle.original_score(current, previous)
        verify(
            (lhs["first"] or "") == (int(vote["first"]) if vote["first"] else "")
            and str(lhs["passed"]) == vote["paper"],
            "wrong paper result",
        )
        yield dict(
            site=site,
            old_code=ARCHIVE,
            def_sha=original["def_sha"],
            warning=summary.clocks(vote["first_warning"])["year"],
            compact_first=lhs["first"],
            historical_first=rhs["first"],
            compact_fields=first_fields(current, reference),
            historical_fields=first_fields(previous, reference),
            first_between_means=pair["first"],
            annual_match=pair["annual"],
            series_match=pair["series"],
            **{k + "_peak_abs": gap for k, gap in zip(oracle.FIELDS, pair["peak"], strict=True)},
            driver_hash_matched=False,
            same_tree=False,
            full_chain=False,
            teacher=False,
        )


def physical_ends(root):
    """Direct paired endpoints only. Never initialize the research trajectory from a paper restart."""
    from netCDF4 import Dataset

    home = root / inventory.ROOT / evidence.NEW
    cases = records.data(home / "deploy/cases.json", worker.CASES)["cases"]
    pins, rows = {}, []
    for key in evidence.WATER:
        case = cases[key]
        folder = home / "results/nine-01" / case["role"] / key
        m, receipt = records.read(folder, guard.CODE, key, "nine", tables=False)
        verify(m["prior"] == case and m["status"] == "complete", "paper endpoint scope")
        dec = records.load(folder, m, "dec")
        dz = np.array(m["input"]["dz_mm"])
        width = (dz + np.r_[dz[1:], 0.0]) * 0.5
        end = (root / case["actual"]).parent
        lon, lat = map(float, key.split("-"))
        pins[key] = []
        for year, path in [(2009, end.parent / "sechiba_start.nc"), (2010, end / "sechiba_restart.nc")]:
            verify(path.resolve(strict=True) == path, "aliased restart")
            raw = path.read_bytes()
            token = sha(raw)
            pins[key].append(token)
            if year == 2009:
                verify(token == m["input"]["templates"]["sechiba_start.nc"], "changed final-year input")
            else:
                inventory.pinned(end.parent / "sechiba_restart.nc", token)
            i = year - 1961
            clock = (i + 1) * 17520
            with Dataset("sechiba.nc", mode="r", memory=raw) as file:
                verify(
                    file["time"].calendar == "noleap"
                    and file["time"].units == "seconds since 1961-01-01 00:00:00"
                    and file["time"][:].item() == clock * 1800
                    and file["time_steps"][:].item() == clock
                    and file["nav_lon"][:].item() == lon - 180
                    and file["nav_lat"][:].item() == lat - 90
                    and dec["column.clock"][i] == clock
                    and file["njsc"][:].item() == case["njsc"],
                    "clock or location",
                )

                def get(name):
                    x = np.ma.asarray(file[name][0, ..., 0, 0])
                    verify(not np.ma.getmaskarray(x).any() and np.isfinite(x.data).all(), name)
                    return x.data

                np.testing.assert_array_equal(get("veget_max"), np.eye(14)[13])
                mc = get("moistc")
                verify(
                    mc.shape == (6, 11)
                    and get("us").shape == (11, 6, 14)
                    and get("free_drain_coef")[3] == 1
                    and get("water2infilt")[3] == 0,
                    "tile or drainage",
                )
                np.testing.assert_array_equal(np.flatnonzero((mc > 0).any(1)), [3])
                pairs = dict(
                    mc=(mc[3], dec["column.fast.soil.soil.mc"][i]),
                    liquid=(get("moistcl")[3], dec["liquid"][i]),
                    us=(get("us")[:, 3, 13], dec["column.fast.soil.soil.us"][i]),
                    humrel=(get("humrel")[13], dec["column.fast.humrel"][i]),
                    ptn=(get("ptn")[13], dec["column.fast.thermal.ptn"][i, 0, :, 1]),
                    snowdz=(get("snowdz"), dec["pack.snowdz"][i, 0]),
                )
                row = dict(
                    site=key,
                    year=year,
                    k=clock,
                    tile=4,
                    pft=14,
                    free_drain=get("free_drain_coef")[3],
                    paper=path.relative_to(root).as_posix(),
                    sha=token,
                    compact=receipt,
                )
                for field, (ref, x) in pairs.items():
                    verify(x.shape == ref.shape and np.isfinite(x - ref).all(), "restart shape")
                    diff = np.ravel(x - ref)
                    row[field + "_peak_signed"] = diff[abs(diff).argmax()]
                    if field in ("mc", "liquid"):
                        row[field + "_tmc_gap_mm"] = float(np.sum(diff * width))
                    if field == "humrel":
                        row.update(full_paper_humrel=ref, compact_humrel=x)
                rows.append(row)
    verify(sha(records.encode(pins)) == RESTARTS, "paper endpoint set")
    return rows


def main(root, tag, eq, pins):
    home = root / inventory.ROOT / evidence.NEW
    verify(re.fullmatch("guard-review-[0-9]{2}", tag) and not (home / tag).exists(), "fresh report")
    pilot, sample = combine(home, "sentinel-01", [SAMPLE], SAMPLE_LOCAL)
    status, rows = combine(home, "guard-01", pins, eq)
    independent(root, rows)
    history = list(historical_means(root))
    ends = physical_ends(root)
    target = home / tag
    target.mkdir()
    files = {}
    for role in summary.ROLES:
        group = [v for v in status if v["role"] == role]
        keys = {v["site"] for v in group}
        (target / role).mkdir()
        for name, table in (
            ("status", group),
            ("local", [x for x in rows if x["site"] in keys]),
            ("sechiba", [x for x in ends if x["site"] in keys]),
        ):
            rel = f"{role}/{name}.tsv"
            files[rel] = summary.write_rows(target / rel, sorted(table, key=lambda x: (x["site"], x.get("k", 0))))
    files["train/historical-means.tsv"] = summary.write_rows(target / "train/historical-means.tsv", history)
    doc = dict(
        script=sha(Path(__file__).read_bytes()),
        annual_comparator=ARCHIVE,
        sechiba=RESTARTS,
        annual_provenance=PROVENANCE,
        catalog={k: oracle.PINS[k] for k in ("station-evidence.csv", "annual-evidence.csv.gz")},
        job=JOB,
        files=files,
        assessment=ASSESS,
        pilot=pilot,
        pilot_local=len(sample),
        pins=pins,
        equations=eq,
        steps=sum(x["steps"] for x in status),
        restarts=sum(x["restarts"] for x in status),
        warnings=len(rows),
        matches=sum(x["same_branch"] for x in rows),
        table_replay=INDEPENDENT,
        rebuilt=sum("rebuilt_branch" in x for x in rows),
        rebuilt_matches=sum(x.get("rebuilt_branch", False) for x in rows),
        teacher=False,
        release=False,
    )
    print("report", records.write(target / "report.json", records.encode(doc)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tag")
    cli.add_argument("equations")
    cli.add_argument("pins", nargs=2)
    args = cli.parse_args()
    main(args.root, args.tag, args.equations, args.pins)
