"""Only the 14 approved original D7 training caches. No new teacher, fitting or perturbation."""

import csv
import hashlib

import jax
import numpy as np

from research.monthly_coarse_graining import expand_ledger, expand_signed, multisoil_net
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import experiment, phase_reader, unified

D7 = "a57d8bd60cfe58de9bbf12ae61cec483d5275987"
PINS = experiment.HERE / "D7_FORWARD.tsv"


def roster():
    raw = PINS.read_bytes().replace(b"\r\n", b"\n")
    verify(sha(raw) == "bd97bc132c81c426f0461ef556fc9fcf438dc96c32d3c02505615fcd75bdffa8", "pinned D7 subset")
    return list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))


def fingerprint(example):
    """Match D7 joint_common.fingerprint on the actual, fully assembled joint arguments."""
    leaves, tree = jax.tree.flatten(multisoil_net.item(example, "joint"))
    h = hashlib.sha256(str(tree).encode())
    count = 0
    for x in leaves:
        a = np.asarray(x)
        verify(a.dtype.kind in "biuf" and np.isfinite(a).all(), "invalid batch")
        count += a.size
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(np.ascontiguousarray(a).view("u1"))
    return dict(sha=h.hexdigest(), fields=len(leaves), values=count)


def historical(root, row, record):
    site = row["site"]
    home = root / "outputs/research/monthly_coarse_graining"
    use, _ = store.sealed(home / "joint_ac0e292d/use" / (site + "-01"), row["use_sha"])
    verify(
        use["site"] == site
        and use["stage"] == "nominal"
        and use["train"]
        and use["supervision"]
        and use["provider"] == row["provider"]
        and use["signed"]["passed"]
        and use["physics"] == record["physics"]
        and use["runtime"] == record["runtime"]
        and use["batch"] == row["batch_sha"]
        and use["njsc"] == int(row["usda"])
        and use["strict"] == bool(int(row["old_strict"]))
        and use["instrument_differences"] == 0,
        "nominal supervision",
    )
    base = home / row["provider"] / "sites" / site
    for key in ("input", "labels", "cache", "native", "control", "physical", "pairs"):
        if key + "_sha" in row:
            verify(row[key + "_sha"] == use["pins"][key], "pin " + key)
        source, _ = store.sealed(base / use["stages"][key], use["pins"][key])
        verify(source["site"] == site and source["git"] == use["revisions"][key], "stage " + key)
    folder = base / row["cache_dir"]
    r, _ = store.sealed(folder, row["cache_sha"])
    verify(
        r["stage"] == "cache"
        and r["git"] == row["cache_git"]
        and r["njsc"] == use["njsc"]
        and r["runtime"] == use["runtime"]
        and r["inputs"] == use["pins"]["input"]
        and r["labels"] == use["pins"]["labels"]
        and r["control"] == use["pins"]["control"]
        and r["arms"]["base"]["link"]["params"] == r["paper"]["parameter_readback"] == use["params"]
        and r["paper"]["arjv"] == use["arjv"],
        "provider mismatch",
    )
    start = cache.pkg.rebuild(cache.pkg.read_npz(folder / "initial.npz", r["initial"]))
    drivers, targets = [], []
    for end in ("1995", "2010"):
        data = cache.read_fields(folder / f"forcing-{end}.npz", r["drivers"][end], r["format"])
        drivers.append(cache.split(data, "half"))
        targets.append(cache.read_fields(folder / f"base-{end}.npz", r["arms"]["base"]["files"][end], r["format"]))
    days = cache.source.check_weather(cache.source.join(drivers), r["years"], start)
    verify(len(days.end_clock) == 18250 and int(start["column"].clock) == 0, "clock")
    return start, days, cache.join(targets), use


LIMITS = {
    "temperature": ("column.fast.thermal.ptn", 1e-3),
    "moisture": ("column.fast.soil.soil.mc", 1e-5),
    "roots": ("column.fast.soil.soil.roots", 1e-5),
    "us": ("column.fast.soil.soil.us", 1e-5),
    "next_humrel": ("column.fast.humrel", 1e-5),
    "next_qsurf": ("column.fast.qsurf", 1e-7),
}


def budget(reference, selected, pair):
    """D7 joint_use.budget applied to unified daily and sealed year-boundary differences."""
    verify(reference.shape == selected.shape == (18250, 10), "full period")
    verify(pairs.check.ten(reference, selected) == pair["daily"], "daily replay")
    delta = selected - reference
    annual = np.vstack((np.zeros((1, 2)), delta[364::365, 2:4]))
    changes = [
        abs(delta[:, 2:4]).max(0),
        abs(annual).max(0),
        abs(np.diff(annual, axis=0)).max(0),
        abs(annual[5:] - annual[:-5]).max(0),
        abs(annual[-1] - annual[35]),
    ]
    signs = int(np.sum(np.sign(reference[:, 0]) != np.sign(selected[:, 0])))
    flux = abs(delta[:, [0, 1, 4, 5]]).reshape(50, 365, 4).sum(1).max(0)
    checks = pair["annual"].values()
    boundary = {
        k: max(max(r["january"]["absolute"][k], r["state"]["absolute"][name]) for r in checks)
        for k, (name, _) in LIMITS.items()
    }
    scaled = max(r[part]["max_scaled"] for r in checks for part in ("january", "state"))
    return dict(
        biomass=bool(not signs and np.max(changes) <= 0.001),
        processes=bool(
            abs(delta).max() <= 0.001
            and max(flux) <= 0.05
            and scaled <= 1e4
            and all(v <= LIMITS[k][1] for k, v in boundary.items())
        ),
        signs=signs,
        changes=np.stack(changes).tolist(),
        annual_abs_flux=flux.tolist(),
        max_daily=float(abs(delta).max()),
        boundary=boundary,
        scaled=scaled,
    )


def supplement(root, folder, r, physical, start, days, use, selected):
    pair, _ = store.sealed(folder / "pair", r["pair"][1])
    provider = root / "outputs/research/monthly_coarse_graining" / use["provider"] / "sites" / use["site"]
    native, _ = store.sealed(provider / use["stages"]["native"], r["reference"])
    weather, _ = store.sealed(provider / use["stages"]["input"], r["inputs"])
    previous, stock, parts = "-", 0.0, []
    for year in store.YEARS:
        key = str(year)
        token = native["years"][key]
        verify(pair["annual"][key]["pin"] == token, "annual pin")
        _, values, _, _ = pairs.native_year(
            provider / use["stages"]["native"] / key, year, weather, token, previous, stock
        )
        previous, stock = token, values[-1, 6]
        parts.append(values)
    score = budget(np.concatenate(parts), selected, pair)
    entry = start["seed"]
    checks = {}
    for year in store.ENDS:
        key = "labels-" + str(year)
        data = cache.pkg.read_npz(folder / "physical/labels" / (key + ".npz"), physical["runs"]["labels"]["files"][key])
        sl = slice((year - 1965) * 365, (year - 1960) * 365)
        np.testing.assert_array_equal(days.end_clock[sl], data["clock"])
        checks[str(year)] = expand_signed.audit(
            data,
            entry,
            start["params"][3],
            air=np.asarray(days.air.temp_air[sl]),
            slope=start["params"][1],
            weights=start["site"].geometry.root_weights,
        )
        entry = data["carbon"][-1]
    return dict(budget=score, signed=expand_ledger.merge(checks))


def check(root, row, record):
    start, days, targets, use = historical(root, row, record)
    params = np.asarray(use["params"])
    np.testing.assert_array_equal(start["params"], params)
    batch = fingerprint(cache.example(start, days, targets, params))
    verify(batch == dict(sha=row["batch_sha"], **use["verified"]["joint"]), "D7 batch")
    result = dict(site=row["site"], original=batch, unified=row["unified"], strict=use["strict"], use=row["use_sha"])
    if row["unified_sha"] == "NA":
        verify(row["unified"] == "not_registered", "unknown routing")
        return result
    pin = row["unified_sha"]
    with (experiment.HERE / "UNIFIED_STATIONS.tsv").open(encoding="utf8") as f:
        (source,) = (r for r in csv.DictReader(f, delimiter="\t") if r["site"] == row["site"])
    verify(source["report_sha256"] == pin and source["engine"] == row["unified"], "route pin")
    folder = root / "outputs/research/compact-physics/20261226-unified" / source["station_report"]
    selected = unified.selected(folder, pin)
    r, _ = store.sealed(folder, pin)
    verify(
        r["inputs"] == row["input_sha"]
        and r["reference"] == row["native_sha"]
        and selected.engine == row["unified"]
        and r["site"] == row["site"]
        and r["identity"] == source["identity"],
        "unified pair",
    )
    if selected.engine == "compact":
        # Matched D7 drivers and initialization held fixed here to isolate the label substitution.
        base = folder / "physical"
        physical, _ = store.sealed(base, r["physical"][1])
        alt, fields = phase_reader._read_targets(base, physical, start, days, params, 2010)
        np.testing.assert_array_equal(fields["obs"], selected.days[:, :6])
        result.update(supplement(root, folder, r, physical, start, days, use, selected.days))
        result.update(with_unified_targets=fingerprint(alt), target_delta=control.delta(targets, fields))
    return result


def run(args, record):
    """Read the two historical nominal shards. Never open a new arm or a non-fit site."""
    record.update(d7=D7, training_ready=False, registered=False, sites=[])
    for row in roster():
        site = check(args.root, row, record)
        record["sites"].append(site)
        print(row["site"], site["original"]["sha"][:12], site.get("target_delta", {}).get("max_abs"), flush=True)


if __name__ == "__main__":
    experiment.execute(run)
