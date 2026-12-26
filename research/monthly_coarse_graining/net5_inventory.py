"""D8. Inspect registered metadata only. Never load weather, labels or simulation arrays."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("outputs/research/monthly_coarse_graining")
CAMPAIGN = BASE / "net5_a57d8bd6"
D3 = "teacher_bulk_f660541f"
D2 = "teacher50_e5c0e4eb"
D2_PILOTS = ("021.0-111.0", "281.0-103.0")
D3_RELEASE = "8cdb9e43258d914e7afc9df420ffb1f7e1f19a0c5f6e75c1f8599f9bf823fa09"
D7_MANIFEST = "167263fd0445b012e08bc2ae1c7754bf26a5e272aa6ddaee66fa4fd778fdc33e"
ROSTER = "efe8709e5af39cbaf26173df7b58233a4236b16bd3577cc6ebed566f5f42e8c3"
STATIC = "034320ff2736a7518ae2b0e174e3d8ac34561f226f4b568d78c794c3e2b4be2b"
CORE = "dcd8a09a2fa302ac67428b32df48fe173a6c913cae90911a2d69ac9f68bfb979"
CONFIG = "3e3ec5c4518ebf4d470c60eda3e9bd6ddfd22e5c6dee473694f2409f17e619af"
TREE = "6219279e75803ed1d36847771e56e18689a55001"
PACKAGE = "b3cd41866f31d9fd569d08232f307b14ae1034cafe765f7c0d6c4fb021998361"
AXES = ("vcmax25", "maint_resp_slope_c", "alloc_min", "residence_time")
LATE = {"255.0-101.0": "post1995_compact", "277.0-105.0": "2004_compact"}
KNOWN = {"221.0-087.0": "sand_divergence", "281.0-089.0": "state_rstruct"}
COLD = "249.0-113.0"
SOURCES = {"multisoil_631620da", "expand_837c9fb5", "joint_ac0e292d"}
OVERLAP = {"109.0-107.0", "189.0-093.0", "227.0-077.0"}
HOLDOUT_DIAGNOSTIC = {"323.0-083.0", "307.0-087.0", "329.0-085.0", "219.0-087.0", "143.0-079.0"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def key(x):
    return sha(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def checked(path, digest):
    need(path.suffix in (".json", ".tsv"), "metadata only")
    raw = path.read_bytes()
    need(sha(raw) == digest, f"wrong digest {path}")
    return raw


def table(path, digest):
    return list(csv.DictReader(checked(path, digest).decode("utf8").splitlines(), delimiter="\t"))


def sealed(folder, pin):
    need(not (folder / "failure.json").exists(), f"failed {folder}")
    need(json.loads((folder / "complete.json").read_bytes()) == {"report": pin}, f"seal {folder}")
    return json.loads(checked(folder / "run.json", pin))


def index(rows, n):
    data = {x["site"]: x for x in rows}
    need(len(data) == len(rows) == n, "missing or repeated station")
    return data


def d7table(tag):
    release = json.loads(checked(HERE / "JOINT_MANIFEST.json", D7_MANIFEST))
    entry = release["tables"][tag]
    rows = table(HERE / f"JOINT_{tag}.tsv", entry["sha256"])
    need(len(rows) == entry["rows"] and release["physics"] == TREE, "D7 table")
    return rows


def pure_blocks(geo, old):
    """Select entire historical training blocks before any station-directory lookup."""
    need(set(geo) == set(old), "unmatched historical roster")
    blocks = defaultdict(set)
    for s, r in geo.items():
        fields = ("longitude", "latitude", "block_lon_index", "block_lat_index", "block_roles", "historical_role")
        need(all(r[a] == old[s][a] for a in fields), "historical role or location changed " + s)
        block = tuple(int(r[x]) for x in ("block_lon_index", "block_lat_index"))
        need(block == (int(r["longitude"]) // 10, int(r["latitude"]) // 10), "wrong spatial block")
        blocks[block].add((r["block_roles"], r["candidate_split"]))
    need(all(len(v) == 1 for v in blocks.values()), "mixed block assignment")
    need(all(("train", "train") in b for b in blocks.values() if any(v[0] == "train" for v in b)), "draft conflict")
    return {s: r for s, r in geo.items() if r["block_roles"] == "train"}


def static(root):
    geo = index(table(HERE / "MULTISOIL_ROSTER.tsv", ROSTER), 669)
    old = index(table(HERE / "TEACHER50_STATIONS.tsv", STATIC), 669)
    pure = pure_blocks(geo, old)
    need(
        len(pure) == 219
        and Counter(x["candidate_split"] for x in geo.values()) == {"train": 451, "dev": 68, "test": 150},
        "split snapshot",
    )
    core = table(root / BASE / "multisoil_631620da/params-final/core_plan.tsv", CORE)
    base = index([x for x in core if x["arm"] == "base" and x["candidate_split"] == "train"], 451)
    d7 = index(d7table("USE"), 19)
    need(
        set(d7) <= pure.keys() and {s for s, r in d7.items() if r["fit_allowed"] == "0"} == HOLDOUT_DIAGNOSTIC,
        "D7 sites or roles",
    )
    release = sealed(root / BASE / D3 / "release-P3-01", D3_RELEASE)
    d3 = index(release["sites"], 84)
    admitted = index(table(HERE / "TEACHER_BULK_SITES.tsv", release["tables"]["sites.tsv"]), 84)
    passed = {s for s, x in d3.items() if x["base"]}
    need(
        passed == {s for s, x in admitted.items() if x["reason"] == "OK"}
        and len(passed) == 78
        and set(d3) - pure.keys() == OVERLAP
        and all(geo[s]["block_roles"] == "train|early_exclusion" for s in OVERLAP),
        "D3 exposure",
    )
    for s, r in pure.items():
        b = base[s]
        need(
            b["sample_role"] == "core_training"
            and b["njsc"] == r["njsc"]
            and b["years"] == "1961-2010"
            and b["arjv_mode"] == "fixed_at_base"
            and all(float(b[k + "_mult"]) == 1 for k in AXES),
            "draft nominal arm " + s,
        )
        need(
            (r["base"] == "pass") == (s in passed) and (r["base"] == "failed") == (s in d3 and s not in passed),
            "inconsistent D3 membership " + s,
        )
    return pure, old, d3, d7


def category(r, old, d7):
    s, soil = r["site"], int(r["njsc"])
    need(r["block_roles"] == r["candidate_split"] == "train", "not a pure train block")
    if s in d7:
        if s in HOLDOUT_DIAGNOSTIC:
            return "diagnostic_only"
        return "ready_strict" if d7[s]["original_pass"] == "1" else "ready_method"
    if s in LATE:
        return "late_divergence"
    if s in KNOWN:
        return "failed_pair"
    if s == COLD:
        return "freeze_pending"
    if r["static"] != "pass" or r["historical_role"] == "early_pilot_other":
        return "static_pending"
    if "1" in (r["cold_or_snow_1961"], r["cold_or_snow_1996"]):
        return "forcing_alert"
    if r["base"] == "failed":
        return "cold_start_failed"
    if r["base"] == "pass":
        need(soil == 2, "legacy texture")
        return "legacy_review"
    if r["historical_role"].endswith("_failed"):
        need(old["failure_category"] in ("leaf_floor", "warm_soil"), "unregistered C108 failure")
        return "c108_retry_pending"
    need(r["historical_role"] == "unselected_training_block" and soil in (1, 3, 4, 5, 7), "unknown role " + s)
    return "texture_pending" if soil in (1, 4) else "new_pair"


def paper(row, site):
    paper = row["paper"]
    need(
        row["site"] == site == paper["site"]
        and row["physics"] == TREE
        and row["precision"] == "float64"
        and row["backend"] == "cpu"
        and row["runtime"]["source_sha256"] == PACKAGE
        and paper["year"] == 1961
        and paper["config"] == CONFIG
        and len(paper["restart"]) == 3
        and set(paper["restart"].values()) == {"NONE"},
        "version or origin " + site,
    )
    need(len(row["years"]) == 50, "missing year")
    for i, y in enumerate(row["years"]):
        need(
            (y["year"], y["days"], y["first"], y["last"]) == (1961 + i, 365, 1 + i * 17520, (i + 1) * 17520)
            and math.isfinite(y["co2"])
            and re.fullmatch("[a-f0-9]{64}", y["forcing_sha256"]),
            "annual driver",
        )
    return dict(
        deck=paper["deck"],
        original=paper["original_sha"],
        used=paper["used_sha"],
        config=paper["config"],
        parameters=paper["parameter_readback"],
        arjv=paper["arjv"],
        initial=row["initial"],
        drivers=key(row["years"]),
    )


def nominal(link, site, pin, params):
    need(
        link["site"] == site
        and link["arm"] == "base"
        and link["inputs"] == pin
        and tuple(x.lower() for x in link["axes"]) == AXES
        and link["scales"] == [1] * 4
        and len(params) == 4
        and all(map(math.isfinite, params))
        and link["params"] == params
        and link["contract"]["physics"] == TREE
        and link["contract"]["package"] == PACKAGE,
        "nominal link " + site,
    )


def inventory(files, base):
    """Test local presence and preserve the signed manifest digest. Do not open payloads."""
    records = []
    for p, token in sorted(files.items()):
        need(
            p.suffix == ".npz"
            and p.resolve().is_relative_to(base.resolve())
            and re.fullmatch("[a-f0-9]{64}", token)
            and p.is_file(),
            "cache entry " + str(p),
        )
        size = p.stat().st_size
        need(size > 0, "empty cache")
        records.append((p.relative_to(base).as_posix(), token, size))
    return dict(files=len(records), bytes=sum(x[-1] for x in records), members=key(records))


def legacy(base, s, release):
    pilot = s in D2_PILOTS
    home = base / D2 / s if pilot else base / D3 / "sites" / s
    src = home / ("input01" if pilot else "input-01")
    accepted = home / ("accept01" if pilot else "accept-01")
    blocks = home / ("labels01" if pilot else "base-blocks") / "base"
    entry = sealed(src, release["inputs"])
    rel = sealed(accepted, release["base"])
    info = paper(entry, s)
    need(
        entry["initial_clock"] == 0
        and rel["site"] == s
        and rel["inputs"] == release["inputs"]
        and rel["runtime"] == entry["runtime"]
        and rel["physics"] == TREE
        and rel["stage"] == "accept"
        and entry["stage"] == "input",
        "old cache " + s,
    )
    arm = rel["arms"]["base"]
    nominal(arm["link"], s, rel["inputs"], info["parameters"])
    need(
        arm["fields"] == 54
        and len(arm["blocks"]) == len(entry["blocks"]) == 10
        and max(map(int, rel["indexes"])) == 2000
        and str(release["fit_last"]) in rel["indexes"],
        "legacy schema",
    )
    files = {src / "initial.npz": entry["initial"]}
    previous = rel["inputs"]
    for end in range(1965, 2011, 5):
        k = str(end)
        path = blocks / k
        token = arm["blocks"][k]
        stamp = sealed(path, token)
        h = stamp["header"]
        b = entry["blocks"][k]
        need(
            h["link"] == arm["link"]
            and h["previous"] == previous
            and (h["first"], h["last"]) == (b["first"], b["last"]) == (end - 4, end)
            and h["before"] == (end - 1965) * 17520
            and h["after"] == stamp["checks"]["last_clock"] == (end - 1960) * 17520,
            f"legacy chain {s} {end}",
        )
        for kind in ("raw", "half"):
            files[src / f"{kind}-{k}.npz"] = b[kind]
        files[path / "labels.npz"] = stamp["labels"]
        files[path / "end.npz"] = stamp["state"]
        if end == 1965:
            files[path / "day1.npz"] = stamp["day1"]
        previous = token
    return info, dict(
        provider=D2 if pilot else D3,
        version=rel["git"],
        reader="legacy_54",
        stage=accepted.name,
        code=arm["link"]["code"],
        reader_last=2000,
        inputs=release["inputs"],
        seal=release["base"],
        **inventory(files, base),
    )


def current(base, site, item):
    home = item["provider"]
    need(home in SOURCES and item["fit_allowed"] == "1" and item["method_pass"] == "1", "D7 cache authorization")
    use = sealed(base / "joint_ac0e292d" / "use" / (site + "-01"), item["pin"])
    need(
        use["provider"] == home
        and use["train"]
        and use["supervision"]
        and use["site"] == site
        and int(use["strict"]) == int(item["original_pass"])
        and use["pins"]["cache"] == item["cache"]
        and use["batch"] == item["batch"],
        "use mismatch",
    )
    stage = use["stages"]["cache"]
    need(re.fullmatch("cache-0[1-9]", stage), "unrecognized cache stage")
    path = base / home / "sites" / site / stage
    row = sealed(path, item["cache"])
    info = paper(row, site)
    arm = row["arms"]["base"]
    nominal(arm["link"], site, row["inputs"], info["parameters"])
    need(
        row["inputs"] == use["pins"]["input"]
        and row["labels"] == use["pins"]["labels"]
        and row["control"] == use["pins"]["control"]
        and use["params"] == info["parameters"]
        and row["njsc"] == int(item["usda"])
        and arm["link"]["arjv"] == "fixed_at_base",
        "cache dependency",
    )
    files = {path / "initial.npz": row["initial"]}
    for end in ("1995", "2010"):
        need(arm["checks"][end]["days"] == (int(end) - 1960) * 365, "window")
        files[path / f"base-{end}.npz"] = arm["files"][end]
        files[path / f"forcing-{end}.npz"] = row["drivers"][end]
    return info, dict(
        provider=home,
        version=row["git"],
        reader=row["format"],
        stage=stage,
        code=arm["link"]["code"],
        reader_last=2010,
        inputs=row["inputs"],
        seal=item["cache"],
        **inventory(files, base),
    )


def inspect(root):
    # This retrospective eligibility list is only for the 50-year spatial design.
    pure, old, d3, d7 = static(root)
    stations, caches = [], []
    for s, r in sorted(pure.items()):
        group = category(r, old[s], d7)
        info, sources = {}, []
        if r["base"] == "pass":
            info, ref = legacy(root / BASE, s, d3[s])
            sources.append(ref)
        if group.startswith("ready_"):
            checked_info, ref = current(root / BASE, s, d7[s])
            need(not info or info == checked_info, "conflicting old and D7 metadata " + s)
            info = checked_info
            sources.append(ref)
        for i, source in enumerate(sources):
            caches.append(
                dict(
                    site=s,
                    role=group,
                    primary=int(i + 1 == len(sources)),
                    **source,
                    identity=key(info),
                    deck=info["deck"],
                    drivers=info["drivers"],
                    arjv=info["arjv"],
                    **dict(zip(AXES, info["parameters"], strict=True)),
                )
            )
        stations.append(
            dict(
                site=s,
                usda=int(r["njsc"]),
                default=int(r["default_soil"]),
                lon=int(r["longitude"]),
                lat=int(r["latitude"]),
                block=r["block_lon_index"] + "/" + r["block_lat_index"],
                air_C=float(r["tmean_C_1961"]),
                rain_mm=float(r["rain_mm_yr_1961"]),
                tmin_K=float(r["tmin_K_1961"]),
                alert35=int(r["cold_or_snow_1961"]),
                alert15=int(r["cold_or_snow_1996"]),
                history=r["historical_role"],
                old_last=d3[s]["fit_last"] if r["base"] == "pass" else "",
                prior=r["base"],
                strict=d7.get(s, {}).get("original_pass", ""),
                method=d7.get(s, {}).get("method_pass", ""),
                role=group,
                note=LATE.get(s)
                or KNOWN.get(s)
                or ("main_319" if s == "319.0-073.0" else "")
                or r["reason"]
                or old[s]["failure_category"],
                years_ready=50 if group.startswith("ready_") else 0,
                years_review=50 if group == "legacy_review" else 0,
                years_new=50 if group == "new_pair" else 0,
            )
        )
    need(
        Counter(x["site"] for x in caches if not x["primary"])
        == Counter(("021.0-111.0", "101.0-117.0", "319.0-073.0")),
        "unexpected duplication",
    )
    need(len({r["site"] for r in caches if r["primary"]}) == 86, "nominal station count")
    return stations, caches
