"""Replay the D7 nominal-use budget without changing any original pair decision."""

import csv
import re

import numpy as np

from . import expand_ledger
from . import joint_common as jc
from . import joint_plan as plan
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_net as net
from . import multisoil_pairs as pairs
from . import teacher50_store as store
from .delivery_capture import sha, verify

TABLES = {
    jc.D5: ("MULTISOIL_RUNS.tsv", "fabde2111d969cfd1f1a0a6d314abe8878bcdd2db5d2b914e6e7362eb59f6026"),
    jc.D6: ("EXPAND_RUNS.tsv", "d8d74e2cbd31597ad056122f37fb86625b9c2478cd2076da3cb52faf2ace8253"),
}
STAGES = ("input", "physical", "labels", "control", "native", "pairs", "cache")
SOURCES = tuple(dict.fromkeys((*jc.SOURCES, *pairs.SOURCES, *expand_ledger.SOURCES, "joint_use")))
BOUNDARY = {
    "temperature": ("column.fast.thermal.ptn", 1e-3),
    "moisture": ("column.fast.soil.soil.mc", 1e-5),
    "roots": ("column.fast.soil.soil.roots", 1e-5),
    "us": ("column.fast.soil.soil.us", 1e-5),
    "next_humrel": ("column.fast.humrel", 1e-5),
    "next_qsurf": ("column.fast.qsurf", 1e-7),
}


def published(site):
    """Original stage names and immutable pins from the two released run tables."""
    home = jc.provider(site)
    verify(home == common.OUT.name, "wrong provider process")
    common.scope(site)
    if home == jc.D7:
        return {s: (s + "-01", None, None) for s in STAGES}
    file, token = TABLES[home]
    data = (plan.HERE / file).read_bytes()
    verify(sha(data) == token, "historical study manifest")
    result = {}
    for row in csv.DictReader(data.decode("utf-8").splitlines(), delimiter="\t"):
        key = row["stage"].split("-")[0]
        if row["site"] != site or key not in STAGES or not re.fullmatch(key + r"-0[1-9]", row["stage"]):
            continue
        verify(key not in result, "ambiguous historical pin")
        result[key] = row["stage"], row.get("receipt", row.get("sha256")), row.get("head_at_start", row.get("git"))
    verify(set(result) == set(STAGES) and all(pin and head for _, pin, head in result.values()), "missing release")
    return result


def records(root, site, report):
    entries = published(site)
    home = common.station(root, site)
    meta, folders, pins = {}, {}, {}
    for k, (stage, pin, head) in entries.items():
        path = folders[k] = home / stage
        r, pins[k] = common.verified(path, site, k, pin)
        verify((not head or r["git"] == head) and r["runtime"] == report["runtime"], "runtime or revision " + k)
        meta[k] = r
    w, p, t, c, n, pair, shard = (meta[k] for k in STAGES)
    verify(
        n["last_clock"] == p["audit"]["last_clock"] == 876000
        and w["paper"] == p["paper"] == t["paper"] == n["paper"] == shard["paper"] == common.paper(root, site)[0]
        and w["materials"] == p["materials"] == t["materials"] == shard["materials"]
        and w["seed_gC"] == p["audit"]["amount"]
        and w["years"] == shard["years"]
        and t["source"] == shard["label_sources"]
        and all(x["inputs"] == pins["input"] for x in (p, t, c, pair, shard))
        and c["labels"] == shard["labels"] == pins["labels"]
        and c["physical"] == pins["physical"]
        and pins["control"] == shard["control"]
        and all(pair[k] == pins[k] for k in ("native", "control", "labels", "physical"))
        and c["passed"]
        and c["trace"]["passed"]
        and c["trace"]["bits_different"] == 0
        and pair["trace_and_regression"]
        and pair["through"] == 2010
        and pair["full"]
        and set(n["years"]) == set(pair["annual"]) == set(map(str, store.YEARS))
        and not any(pair["origin"][k]["beyond"] for k in ("step1", "day1")),
        "incomplete or mismatched cold comparison",
    )
    # The provider-specific wrappers changed. The native equations and worker did not.
    expected = common.scripts(pairs.native.SOURCES)
    verify(
        n["source"].keys() == expected.keys()
        and all(v == expected[k] for k, v in n["source"].items() if k != "multisoil_common"),
        "native numerical source",
    )
    if common.OUT.name == jc.D7:
        verify(n["source"] == expected and pairs.check_sources(w, p, t, c) == pair["compact_version"], "D7 source")
    report.update(
        site=site,
        group=jc.group(site),
        provider=jc.provider(site),
        njsc=common.scope(site),
        params=w["paper"]["parameter_readback"],
        arjv=w["paper"]["arjv"],
        stages={k: path.name for k, path in folders.items()},
        pins=pins,
        revisions={k: r["git"] for k, r in meta.items()},
        strict=pair["passed"],
        strict_bad_years=pair["invalid_years"],
        instrument_differences=c["trace"]["bits_different"],
        material=shard["properties"],
        deck=w["paper"]["deck"],
        clock=n["last_clock"],
    )
    return meta, folders


def budget(reference, candidate, pair):
    verify(reference.shape == candidate.shape == (jc.DAYS, 10), "required full daily series")
    check = pairs.check.ten(reference, candidate)
    verify(check == pair["daily"], "pair daily replay")
    delta = candidate - reference
    stocks = np.vstack((np.zeros((1, 2)), delta[364::365, 2:4]))
    changes = dict(
        daily=abs(delta[:, 2:4]).max(axis=0).tolist(),
        annual=abs(stocks).max(axis=0).tolist(),
        net1=abs(np.diff(stocks, axis=0)).max(axis=0).tolist(),
        net5=abs(stocks[5:] - stocks[:-5]).max(axis=0).tolist(),
        net15=abs(stocks[-1] - stocks[35]).tolist(),
    )
    signs = int(np.sum(np.sign(reference[:, 0]) != np.sign(candidate[:, 0])))
    flux = abs(delta[:, [0, 1, 4, 5]]).reshape(50, 365, 4).sum(axis=1).max(axis=0)
    jan, dec = pair["january"], pair["december"]
    boundary = {k: max(jan["max_abs"][k], dec["max_abs"][v[0]]) for k, v in BOUNDARY.items()}
    scaled = max(jan["peak_scaled"], dec["peak_scaled"])
    verify(np.isfinite([*boundary.values(), scaled, *flux]).all(), "nonfinite process comparison")
    biomass = not signs and max(map(max, changes.values())) <= 0.001
    processes = (
        check["max_abs"] <= 0.001
        and float(max(flux)) <= 0.05
        and scaled <= 1e4
        and all(value <= BOUNDARY[key][1] for key, value in boundary.items())
    )
    return dict(
        biomass=bool(biomass),
        processes=bool(processes),
        signs=signs,
        changes=changes,
        max_daily=check["max_abs"],
        by_field=check["by_field"],
        over_days=check["over_days"],
        annual_abs_flux=flux.tolist(),
        boundary=boundary,
        scaled=scaled,
    )


def replay(folders, meta, daily, snapshots):
    """Use the original packet reader, including dated forcings, hashes and annual state projections."""
    w, p, n = meta["input"], meta["pairs"], meta["native"]
    first = pairs.first_days(folders["labels"], meta["labels"], w["paper"]["parameter_readback"], 2010)
    stock, prior, chunks = 0.0, "-", []
    for year in store.YEARS:
        k = str(year)
        data = p["annual"][k]
        path = folders["native"] / k
        token = n["years"][k]
        row, values, dawn, end = pairs.native_year(path, year, w, token, prior, stock)
        if year == 1961:
            verify(pairs.origin(path, row, w, snapshots, dawn) == p["origin"], "cold replay")
        jan = pairs.january(dawn)
        j = pairs.state_score(jan, {name: first[year][name] for name in jan})
        cropped = pairs.check.carried(snapshots[k])
        dec, area = pairs.projection(end, cropped, meta["control"]["area"][k])
        verify(
            data["pin"] == token
            and data["january"] == j
            and data["ae"] == area
            and data["state"] == pairs.state_score(end, dec),
            "boundary replay " + k,
        )
        prior, stock = token, values[-1, 6]
        chunks.append(values)
    series = np.concatenate(chunks)
    compact = pairs.cold.ledger(daily, w["seed_gC"])
    for name, values in (("native", series), ("compact", compact)):
        verify(pairs.ledger.audit(values, 0.0) == p[name + "_carbon"], "nominal budget")
        np.testing.assert_array_equal(values[364::365, 2:4], [p["annual"][str(y)][name] for y in store.YEARS])
    return series, compact


def run(args, report):
    site = args.site
    meta, paths = records(args.root, site, report)
    pins = report["pins"]
    _, _, daily, snapshots = pairs.physical.load(paths["physical"], site, pins["input"], pin=pins["physical"])
    native, compact = replay(paths, meta, daily, snapshots)
    report["budget"] = budget(native, compact, meta["pairs"])
    report["reference"] = store.saved(args.output / "reference.npz", dict(native=native))
    start, days, _, _ = inputs.load(paths["input"], site, digest=pins["input"])
    audit = expand_ledger.check_arm(paths["labels"], meta["labels"], start, days, "base")
    verify(audit["signed"]["days"] == jc.DAYS, "signed nominal budget")
    report["signed"], report["closure"] = audit["signed"], audit["closure"]
    del start, days, snapshots
    # Re-read both halves, compare all training arrays to the original labels and forcings.
    check = cache.verify_prefix(
        paths["cache"], paths["input"], paths["labels"], meta["cache"], meta["labels"], site, "base", 2010
    )
    verify(check["joint"] == meta["cache"]["arms"]["base"]["checks"]["2010"]["joint"], "batch size")
    report["verified"] = check
    ex, _ = cache.load(paths["cache"], site, "base", last=2010, pin=pins["cache"])
    np.testing.assert_array_equal(ex.obs, compact[:, :6])
    np.testing.assert_array_equal(ex.case.days.end_clock, daily["clock"])
    report["batch"] = jc.fingerprint(net.item(ex, "joint"))
    del ex
    jc.example(args.root, site, report)
    b = report["budget"]
    report["supervision"] = b["biomass"] and b["processes"] and report["signed"]["passed"]
    report["train"] = report["supervision"] and report["group"] != "unseen"
    print(site, report["strict"], b, "usable", report["supervision"], "fit", report["train"], flush=True)


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--site", choices=jc.SITES, required=True)
    args = parser.parse_args()
    verify(jc.provider(args.site) == common.OUT.name, "select matching provider")
    folder = args.root / jc.OUT / "use" / f"{args.site}-{args.attempt:02}"
    jc.job(args, "nominal", folder, SOURCES, run)
