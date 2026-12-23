"""Rebuild the frozen 669-site eligibility inventory from roster metadata only.

No per-site artifacts, NetCDF data, meteorology, checkpoints or labels are
opened. The roster preserves all historical spatial assignments. Only the 58
admitted training stations and the 26 unused, preordered training candidates
are eligible for the next cold Teacher's admission checks.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
TABLE = HERE / "TEACHER50_STATIONS.tsv"
TABLE_SHA256 = "034320ff2736a7518ae2b0e174e3d8ac34561f226f4b568d78c794c3e2b4be2b"
BASE = Path("outputs/research/monthly_coarse_graining")
PAPER = Path("reference/OUT/orc_calibrate_250919_sen/arg2_1.0")
ID = re.compile(r"\d{3}\.0-\d{3}\.0")
ARMS = {"base", "vc90", "vc110", "slow_minus", "slow_plus"}
PRIORITIES = ("P1_train24", "P2_train6", "P3_unused26")
EARLY_DEV = {"109.0-103.0", "359.0-071.0"}
FIELDS = (
    "site",
    "longitude",
    "latitude",
    "block_lon_index",
    "block_lat_index",
    "block_roles",
    "historical_role",
    "historical_rank",
    "static_status",
    "reference_njsc",
    "static_reason",
    "c108_history",
    "labels6_c108",
    "labels24_c108",
    "base48_c108",
    "cold50",
    "failure_category",
    "failure_reason",
    "evidence",
    "priority",
    "labels25_cold",
)
FROZEN = {
    "compact_20261219/panel/selection.json": "9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1",
    "shared_20261219/confirmation/panel/selection.json": "3ef8b59ee1f550097f663d0090fb8af2c668799e855dd7a62c5f0e23f1aa11b6",
    "scaling_round1_3fed736e/expansion/expansion.json": "b87125158bb019250af0e3bdc44e1699fccd9154afca03460ec7a67e01e3f307",
    "scaling_round1_3fed736e/cohorts/run.json": "052ba3062e46b86aee33fe73e54865b3b3fca09cbdd8d286ce3f271a47ef43a7",
    "scaling_round2_dbca2c43/catalog/training.tsv": "081dce59bb6f30b717c110ca8d818020347678afb816a6575751a1eb0582d238",
    "scaling_round2_dbca2c43/long_ext/long-ext.json": "007281550060e3abff9e7f4eee7131dc6d864710b0955b425e0af30a8d7b5008",
    "shared_20261219/long_panel/manifest.json": "c73ac926d622388adb532e19753e8357fcd5fb7a2bead24f4c26953ba40b80ba",
    "bridge_644ca7bf/reference/reference.json": "282b2751ae2a9dbd91e914969093c621a84175a6676ce972891389ceef096e32",
    "bridge_644ca7bf/expand/teacher/expand-reference.json": "aa14b7678f5e009dfadcc4c819e2c3375d21f5965dc2442ad47b4dc1b9d15a1d",
    "bridge_644ca7bf/scale/teacher/expand-reference.json": "3526a8ec964008e743b0d90239c28138f6cb1e773ff89753f879031386a523b7",
    "SCALING_CANDIDATES.tsv": "dc01e5a5c27ea3f0d1fb008aff512c65b7bad3c34471a8a195d02460340e0611",
    "BRIDGE_COLD_MANIFEST.json": "acceba45dd724c6695cf4b2b10b4cdef532434de8efdd3a43f1979bd98be0f16",
    "BRIDGE_ORIGIN_MANIFEST.json": "1966689f6d081883b878ecced01055d84564d4df7b27d4e68989af06d44d2a47",
    "BRIDGE_ORIGIN_TEACHERS.tsv": "9767ba40f5f08ddab26cf3ba1d88354c1c62f2e2d7cc012a3e2c8361016bb21a",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen(root, name):
    directory = root / BASE if "/" in name else HERE
    data = (directory / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == FROZEN[name], f"changed historical metadata: {name}")
    return (
        json.loads(data)
        if name.endswith(".json")
        else list(csv.DictReader(io.StringIO(data.decode("utf8")), delimiter="\t"))
    )


def coords(site):
    x, y = map(float, site.split("-"))
    return int(x - 180), int(y - 90)


def block(site):
    lon, lat = coords(site)
    return math.floor(lon / 10), math.floor(lat / 10)


def order_key(tag, value):
    return hashlib.sha256(f"man-scale-v1|{tag}|{value}".encode("ascii")).hexdigest()


def extra_order(screened, groups, early):
    """Reproduce the historical training-only expansion rule."""
    train_blocks = set(map(block, groups["train"]))
    forbidden = set(map(block, groups["validation"] + groups["test"] + groups["confirm"] + early))
    selected = {site for members in groups.values() for site in members}
    buckets = defaultdict(list)
    for site, row in screened.items():
        if site not in selected and not row["failures"] and block(site) in train_blocks - forbidden:
            buckets[block(site)].append(site)
    keys = sorted(buckets, key=lambda b: order_key("block", f"{b[0]},{b[1]}"))
    for sites in buckets.values():
        sites.sort(key=lambda site: order_key("extra", site))
    return [
        site
        for index in range(max(map(len, buckets.values()), default=0))
        for key in keys
        for site in buckets[key][index : index + 1]
    ]


def training_metadata(root, groups, early, screened):
    """Read only aggregates whose rows are all the historical training sites."""
    catalog = frozen(root, "SCALING_CANDIDATES.tsv")
    core = {r["site"]: r for r in catalog if r["pool"] == "existing"}
    extra = {r["site"]: r for r in catalog if r["pool"] == "candidate"}
    require(
        len(core) == 29
        and len(extra) == 57
        and set(core) <= set(groups["train"])
        and list(extra) == extra_order(screened, groups, early),
        "historical expansion order or scope changed",
    )
    require(
        [int(r["rank_in_pool"]) for r in extra.values()] == list(range(1, 58)),
        "historical candidate rank changed",
    )
    attempted = set(list(extra)[:31])
    unused = set(extra) - attempted
    cohort = frozen(root, "scaling_round1_3fed736e/cohorts/run.json")
    admitted = {r["site"] for r in cohort["rows"] if r["status"] == "admitted"}
    old_failed = {r["site"]: r["reason"] for r in cohort["original_failed"]}
    expansion = frozen(root, "scaling_round1_3fed736e/expansion/expansion.json")["rows"]
    extra_failed = {r["site"]: r["reason"] for r in expansion if r["status"] != "admitted"}
    require(
        set(groups["train"]) - set(core) == set(old_failed)
        and {r["site"] for r in expansion} == attempted
        and set(extra_failed) <= attempted
        and admitted == set(core) | (attempted - set(extra_failed))
        and len(admitted) == 58
        and len(unused) == 26
        and len(old_failed) == 3
        and len(extra_failed) == 2,
        "historical training admission changed",
    )
    return core, extra, admitted, unused, old_failed, extra_failed


def long_metadata(root, admitted):
    """Get complete five-arm coverage and only aggregate status of base runs."""
    labels = defaultdict(set)
    for row in frozen(root, "scaling_round2_dbca2c43/catalog/training.tsv"):
        require(row["site"] in admitted and row["arm"] in ARMS, "nontraining label catalog row")
        labels[row["site"], int(row["years"])].add(row["arm"])
    require(
        {site for site, years in labels if years == 6} == admitted and all(arms == ARMS for arms in labels.values()),
        "incomplete historical training catalog",
    )
    long24 = {site for site, years in labels if years == 24}
    require(len(long24) == 8, "original long training catalog")
    base48 = set(long24)
    prior = frozen(root, "shared_20261219/long_panel/manifest.json")
    long_failures = {
        site: ("warm_forcing_and_soil", "48y warm/no-snow atmosphere; 20y fallback warm soil", "LONG_PANEL.md")
        for site, status in prior["primary_status"].items()
        if status != "pass"
    }
    require(set(long_failures) == {"083.0-113.0"}, "original long failure differs")
    base48.update(site for site, status in prior["primary_status"].items() if status == "pass")
    old_ext = frozen(root, "scaling_round2_dbca2c43/long_ext/long-ext.json")["rows"]
    for row in old_ext:
        require(row["site"] in admitted, "nontraining SCALE2 long row")
        if row["physical_verified"]:
            base48.add(row["site"])
        if row["status"] != "admitted":
            long_failures[row["site"]] = ("warm_soil", row["reason"], "SCALE2_LONG_RESULTS.md")
    transfer = frozen(root, "bridge_644ca7bf/reference/reference.json")["rows"]
    require(
        len(transfer) == 4 and all(r["site"] in admitted and r["status"] == "admitted" for r in transfer),
        "B1 transfer admission",
    )
    base48.update(r["site"] for r in transfer)
    for name in ("expand", "scale"):
        summary = frozen(root, f"bridge_644ca7bf/{name}/teacher/expand-reference.json")
        for row in summary["rows"]:
            site = row["site"]
            require(site in admitted and site not in long24, "nontraining or repeated long site")
            if row["physical_verified"]:
                base48.add(site)
            if row["status"] == "admitted":
                long24.add(site)
            else:
                require(name == "scale" and "unsupported daily plant transition" in row["reason"], "C1 long failure")
                long_failures[site] = (
                    "daily_plant_domain",
                    "48y base: unsupported daily plant transition",
                    "BRIDGE_SCALE_TEACHER.md",
                )
    require(
        len(long24) == 35
        and len(base48) == 40
        and long24 <= base48 <= admitted
        and set(long_failures) == {"083.0-113.0", "249.0-111.0", "273.0-101.0"},
        "long training totals changed",
    )
    cold = frozen(root, "BRIDGE_COLD_MANIFEST.json")["stations"]
    require(
        set(cold) == {"021.0-111.0", "189.0-093.0", "313.0-079.0"}
        and set(cold) <= long24
        and all("physical50" in r and "hybrid50" in r for r in cold.values()),
        "historical cold trial",
    )
    return long24, base48, long_failures, set(cold), cold25_metadata(root, set(cold))


def cold25_metadata(root, cold):
    manifest = frozen(root, "BRIDGE_ORIGIN_MANIFEST.json")
    teachers = manifest["teachers"]
    require(
        set(teachers) == cold
        and manifest["physics"] == "6219279e75803ed1d36847771e56e18689a55001"
        and all(re.fullmatch(r"[0-9a-f]{64}", r["train"]) for r in teachers.values()),
        "historical D1 cold training manifests",
    )
    rows = frozen(root, "BRIDGE_ORIGIN_TEACHERS.tsv")
    require({r["site"] for r in rows} == cold, "historical D1 training scope")
    train = [r for r in rows if r["kind"] == "train"]
    require(
        len(train) == 15
        and {(r["site"], r["arm"]) for r in train} == {(site, arm) for site in cold for arm in ARMS}
        and all(r["years"] == "25" and re.fullmatch(r"[0-9a-f]{64}", r["sha"]) for r in train),
        "historical D1 five cold 25-year arms",
    )
    return {r["site"] for r in train}


def short_failure(site, reason):
    """Classify the historically observed process gate without inferring cold success."""
    if "warm no-snow forcing" in reason:
        return "warm_forcing", reason, "scaling_round1/cohorts"
    if "new heat profile is outside warm branch" in reason:
        return "warm_soil", reason, "EXPAND_TEACHER_RESULTS.md"
    require("unsupported daily plant transition" in reason, f"unclassified historical failure: {site}")
    require(site in {"219.0-109.0", "221.0-107.0"}, "historical leaf-floor evidence")
    return "leaf_floor", f"{reason}; new leaf carbon <= 1e-8", "PANEL_DOMAIN.md"


def build_inventory(root):
    """Generate rows from fixed assignments, completed training metadata and paper directory names."""
    root = Path(root)
    paper = sorted(p.name for p in (root / PAPER).iterdir() if p.is_dir() and ID.fullmatch(p.name))
    require(len(paper) == len(set(paper)) == 669, "paper station roster")
    original = frozen(root, "compact_20261219/panel/selection.json")
    confirmation = frozen(root, "shared_20261219/confirmation/panel/selection.json")
    groups = dict(original["groups"], confirm=confirmation["groups"]["confirm"])
    require(
        {k: len(v) for k, v in groups.items()} == {"train": 32, "validation": 8, "test": 16, "confirm": 16},
        "frozen group counts",
    )
    early = original["excluded"]
    screened = {r["site"]: r for r in original["screened"]}
    require(len(screened) == 653 and set(screened) <= set(paper) and len(early) == 9, "original static roster")
    require(sum(not r["failures"] for r in screened.values()) == 280, "original static pass total")
    core, extra, admitted, unused, old_failed, extra_failed = training_metadata(root, groups, early, screened)
    long24, base48, long_failures, cold, cold25 = long_metadata(root, admitted)
    failures = {
        site: short_failure(site, reason) for site, reason in (old_failed | extra_failed).items()
    } | long_failures
    assignments = {site: group for group, sites in groups.items() for site in sites}
    block_groups = defaultdict(list)
    for group, members in (*groups.items(), ("early_exclusion", early)):
        for key in sorted(set(map(block, members))):
            block_groups[key].append(group)

    rows = []
    for site in paper:
        lon, lat = coords(site)
        roles = block_groups.get(block(site), [])
        rank = ""
        priority = ""
        if site in core or site in extra:
            rank = (core.get(site) or extra[site])["rank_in_pool"]
        if site in admitted:
            role = "train_core" if site in core else "train_expansion"
            priority = PRIORITIES[0] if site in long24 else PRIORITIES[1]
        elif site in unused:
            role = "unused_training_candidate"
            priority = PRIORITIES[2]
        elif site in failures:
            role = "train_core_failed" if site in old_failed else "train_expansion_failed"
        elif site in assignments:
            role = {"validation": "development", "test": "independent_test", "confirm": "confirmation"}[
                assignments[site]
            ]
        elif site in early:
            role = "early_development" if site in EARLY_DEV else "early_holdout"
        elif site not in screened:
            role = "early_pilot_other"
        elif "early_exclusion" in roles:
            role = "early_exclusion_block"
        elif "validation" in roles:
            role = "development_block"
        elif "test" in roles:
            role = "independent_test_block"
        elif "confirm" in roles:
            role = "confirmation_block"
        elif "train" in roles:
            role = "unselected_training_block"
        else:
            role = "reserved_unassigned_block"

        static = screened.get(site)
        static_reason = "; ".join(static["failures"]) if static else "not part of original rolling screen"
        if static is None or site in early:
            static_status = "not_screened"
        elif static["failures"]:
            static_status = "outside_static_domain"
        else:
            static_status = "static_pass"
        if priority:
            require(static_status == "static_pass" and "train" in roles, f"out-of-scope candidate: {site}")
            if site in unused:
                require(roles == ["train"], f"protected expansion block: {site}")
        historic_train = site in admitted or site in failures or site in unused
        if historic_train:
            labels6 = "admitted" if site in admitted else "not_started" if site in unused else "failed"
            labels24 = "not_started"
            if site in long24:
                labels24 = "admitted"
            elif site == "249.0-111.0":
                labels24 = "failed"
            elif site in long_failures:
                labels24 = "blocked_by_base48"
            old_base = "admitted" if site in base48 else "failed" if site in long_failures else "not_started"
            cold50 = "base_physical_and_hybrid_50y" if site in cold else "not_started"
            labels25_cold = "admitted" if site in cold25 else "not_started"
        else:
            labels6 = labels24 = old_base = cold50 = labels25_cold = "not_queried"
        failure_category, failure_reason, evidence = failures.get(site, ("", "", ""))
        if not historic_train and (not static or static_status != "static_pass"):
            failure_category = (
                "static_domain" if static_status == "outside_static_domain" else "historical_screen_scope"
            )
            failure_reason = static_reason
        source = ["paper_directory_names", "original_selection"]
        if role == "confirmation" or "confirm" in roles:
            source.append("confirmation_selection_groups")
        if site in core or site in extra:
            source.append("scaling_candidates")
        if historic_train:
            source.append("training_status_metadata")
        if evidence:
            source.append(evidence)
        if site in cold:
            source.append("BRIDGE_COLD_MANIFEST.json")
        if site in cold25:
            source.extend(("BRIDGE_ORIGIN_MANIFEST.json", "BRIDGE_ORIGIN_TEACHERS.tsv"))
        block_lon, block_lat = block(site)
        rows.append(
            {
                "site": site,
                "longitude": str(lon),
                "latitude": str(lat),
                "block_lon_index": str(block_lon),
                "block_lat_index": str(block_lat),
                "block_roles": "|".join(roles) or "reserved",
                "historical_role": role,
                "historical_rank": rank,
                "static_status": static_status,
                "reference_njsc": str((static or {}).get("njsc", "")),
                "static_reason": static_reason,
                "c108_history": "rolling_653_listed" if static else "early_pilot_not_rolling",
                "labels6_c108": labels6,
                "labels24_c108": labels24,
                "base48_c108": old_base,
                "cold50": cold50,
                "failure_category": failure_category,
                "failure_reason": failure_reason,
                "evidence": "|".join(source),
                "priority": priority,
                "labels25_cold": labels25_cold,
            }
        )
    validate(rows)
    return rows


def validate(rows):
    require(len(rows) == 669 and len({r["site"] for r in rows}) == 669, "inventory must have 669 unique stations")
    require(
        Counter(r["priority"] for r in rows if r["priority"]) == dict(zip(PRIORITIES, (35, 23, 26), strict=True)),
        "candidate totals",
    )
    require(
        Counter(r["static_status"] for r in rows)
        == {"static_pass": 280, "outside_static_domain": 372, "not_screened": 17},
        "frozen static totals",
    )
    require(sum(r["base48_c108"] == "admitted" for r in rows) == 40, "frozen 48-year total")
    require(sum(r["cold50"] == "base_physical_and_hybrid_50y" for r in rows) == 3, "frozen cold trial total")
    require(
        {r["site"] for r in rows if r["labels25_cold"] == "admitted"} == {"021.0-111.0", "189.0-093.0", "313.0-079.0"},
        "frozen cold 25-year training total",
    )
    for row in rows:
        site = row["site"]
        require(ID.fullmatch(site), "station identifier")
        require(
            tuple(map(int, (row["longitude"], row["latitude"]))) == coords(site)
            and tuple(map(int, (row["block_lon_index"], row["block_lat_index"]))) == block(site),
            "station coordinates",
        )
        priority = row["priority"]
        roles = row["block_roles"].split("|")
        if priority:
            require("train" in roles and not set(roles) & {"validation", "test", "confirm"}, "protected candidate")
            require(row["static_status"] == "static_pass" and row["reference_njsc"] == "2", "candidate static gate")
            if priority == PRIORITIES[2]:
                require(
                    row["historical_role"] == "unused_training_candidate"
                    and roles == ["train"]
                    and row["labels6_c108"] == "not_started"
                    and int(row["historical_rank"]) in range(32, 58),
                    "unused candidate",
                )
            else:
                require(
                    row["historical_role"] in {"train_core", "train_expansion"}
                    and row["labels6_c108"] == "admitted"
                    and (row["labels24_c108"] == "admitted") == (priority == PRIORITIES[0]),
                    "admitted candidate",
                )
        elif row["historical_role"] not in {"train_core_failed", "train_expansion_failed"}:
            require(
                row["labels6_c108"]
                == row["labels24_c108"]
                == row["base48_c108"]
                == row["cold50"]
                == row["labels25_cold"]
                == "not_queried",
                "protected site history should remain unqueried",
            )
    return rows


def load_inventory(path=TABLE):
    """Read and validate the published TSV without accessing the project archive."""
    with Path(path).open("rb") as stream:
        raw = stream.read()
    require(hashlib.sha256(raw).hexdigest() == TABLE_SHA256, "unverified station inventory")
    reader = csv.DictReader(io.StringIO(raw.decode("utf8")), delimiter="\t")
    require(reader.fieldnames == list(FIELDS), "inventory header")
    return validate(list(reader))


def candidate_sites(rows=None, *, priority=None):
    """Return only the current training and preordered unused candidate IDs."""
    if priority is not None:
        require(priority in PRIORITIES, f"unknown priority: {priority}")
    rows = load_inventory() if rows is None else validate(rows)
    selected = [r for r in rows if r["priority"] and (priority is None or r["priority"] == priority)]

    def order(row):
        return (
            PRIORITIES.index(row["priority"]),
            bool(row["failure_category"]),
            row["historical_role"] != "train_core",
            int(row["historical_rank"]),
        )

    return tuple(r["site"] for r in sorted(selected, key=order))


def candidate_assets(root, rows):
    """File-presence check for permitted candidates and shared yearly forcing only."""
    root = Path(root)
    original = frozen(root, "compact_20261219/panel/selection.json")
    screened = {r["site"]: r for r in original["screened"]}
    names = ("run.def", "z1/used_run.def", "driver_start.nc", "sechiba_start.nc", "stomate_start.nc")
    missing_start = {}
    for site in candidate_sites(rows):
        folder = (root / screened[site]["original_deck"].replace("\\", "/")).parent
        require(folder.resolve().is_relative_to((root / PAPER / site).resolve()), "candidate asset directory")
        missing_start[site] = tuple(name for name in names if not (folder / name).is_file())
    missing_forcing = tuple(
        year for year in range(1961, 2011) if not (root / "data/forcing" / f"cruncep_twodeg_{year}.nc").is_file()
    )
    return missing_start, missing_forcing


def render(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ORCHIDEE_REPO_ROOT", "E:/ORCHIDEE-MAN-JAX")))
    parser.add_argument("--write", action="store_true", help="write the new inventory TSV")
    args = parser.parse_args()
    rows = build_inventory(args.root)
    expected = render(rows)
    require(hashlib.sha256(expected.encode("utf8")).hexdigest() == TABLE_SHA256, "changed station roster")
    if args.write:
        with TABLE.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(expected)
    else:
        require(load_inventory() == rows, "published inventory mismatch")
    print("priorities", dict(Counter(r["priority"] for r in rows if r["priority"])))
    print("static", dict(Counter(r["static_status"] for r in rows)))
    print("roles", dict(Counter(r["historical_role"] for r in rows)))
    start, forcing = candidate_assets(args.root, rows)
    print("candidate start-file groups complete", sum(not missing for missing in start.values()), "/", len(start))
    print("candidate start-file groups missing", {site: missing for site, missing in start.items() if missing})
    print("shared forcing file names complete", 50 - len(forcing), "/ 50", "missing years", forcing)


if __name__ == "__main__":
    main()
