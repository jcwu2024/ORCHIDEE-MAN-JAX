"""Read existing physical packets, check every array, compact them for independent evaluation.

No re-integration and no network targets. Separate role archives. Raw first
exits stay in the station packet and are also captured in the compact index.
"""

import io
import json
import os
import platform
import re
import sys
import time
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory
from ..renewal import events, evidence, judge, records
from ..source_water import contract, ledger
from ..supply import quota
from ..winter import paired
from . import inputs, panel, station, water

GROUPS = ("train", "dev", "test")
DETAIL = {
    "181.0-097.0",
    "185.0-097.0",
    "231.0-115.0",
    "221.0-107.0",
    "329.0-053.0",
    "319.0-057.0",
    "249.0-113.0",
    "141.0-075.0",
}


def bind(m, plan):
    """Bind the numerical cold packet, original effective parameter readback and all weather hashes."""
    k = m["key"]
    r = plan["sites"][k]
    d = m["input"]
    p = r["paper"]
    verify(
        d["plan"] == inventory.PLAN
        and d["columns"] == inputs.COLUMNS
        and d["key"] == d["site"] == k
        and d["role"] == m["role"] == r["isolation"]
        and d["deck"] == p["deck"]
        and d["date0"] == 715765.0
        and d["njsc"] == r["njsc"]
        and d["flags"]["OK_EXPLICITSNOW"],
        "unmatched binding",
    )
    verify(
        d["parameters"] == p["parameter_readback"] and d["arjv"] == p["arjv"] and d["executed"] == d["effective"],
        "parameter drift",
    )
    verify(len(d["weather"]) == m["requested_years"] and m["requested_years"] in (2, 50), "year count")
    for y, row in enumerate(d["weather"], 1961):
        verify(
            row["year"] == y
            and row["original_sha"] == plan["files"][f"data/forcing/cruncep_twodeg_{y}.nc"]["sha256"]
            and len(row["first_forcing"]) == 14
            and len(row["raw"]) == len(row["half"]) == 64,
            "weather history",
        )
    verify(len(d["days_digest"]) == len(m["initial"]) == 64, "days and origin")
    return bool(m["role"] != "test" and (r["reference"] or k in DETAIL))


def profile(h, dec, m):
    """Direct daily means and endpoint stocks. Never infer actual ice or a snow layer from weather."""
    days = h["days"]
    n = len(days) // 365
    check = paired.stocks(h["carbon"][:, :12], days)
    means = np.stack([block[:, [2, 3, 0, 1]].mean(0) for block in np.split(days, n)])
    ends = days[364::365, 2:4]
    bits = h["bits"]
    counts = {k: int(np.count_nonzero(events.flag(bits, k))) for k in events.BITS}
    verify(
        not any(counts[k] for k in ("bad_state", "bad_canopy", "bad_evap", "bad_energy")),
        "unaccepted physical evidence",
    )
    leaf = h["carbon"][:, 0]
    joint = events.flag(bits, "actual_ice") & events.flag(bits, "hydro_fraction")
    outlet = events.flag(bits, "supply_out")
    np.testing.assert_array_equal(outlet.ravel()[:-1], events.flag(bits, "supply_in").ravel()[1:])
    np.testing.assert_array_equal(events.flag(bits, "layer").ravel()[:-1], events.flag(bits, "in_snow").ravel()[1:])
    # No "strict" episode verdict on a source-water trajectory. The raw
    # residuals and flags, including every exception, are checked separately.
    links = evidence.december(h, dec, m)
    pools = evidence.pool_log(h)
    ice = [v["year"] for v in links if v["actual"]]
    snow = [v["year"] for v in links if v["swe_mm"] > 0]

    def after(y):
        return links[y - 1961]

    np.testing.assert_array_equal([v["year"] for v in links], np.arange(1961, 1960 + n))
    jointly_blocked = joint & ~outlet & events.flag(bits, "no_ice_supply")
    item = dict(
        means=means.tolist(),
        ends=ends.tolist(),
        biomass_check=check,
        flags=counts,
        ice=ice,
        snow=snow,
        negative=int((days[:, 0] < 0).sum()),
        joint_steps=int(joint.sum()),
        blocked_steps=int(jointly_blocked.sum()),
        both_cut_steps=int(np.count_nonzero(joint & events.flag(bits, "no_ice_new_layer"))),
        pools=pools,
        minimum_soil=h["heat_min"].min(),
        minimum_air=h["air_min"].min(),
        phase_years=[v for v in links if v["gap"] or v["aux"] or v["swe_mm"] > 0 or v["depth_limits"]],
        handoff=after(1995) if n >= 36 else None,
        links=len(links),
        peak_energy=h["energy"].max(),
        integral_mm={k: h[k].sum() for k in ("melt", "sub", "refreeze")},
        zeros=int((days[:, 0] == 0).sum()),
        min_leaf=leaf.min(),
        tiny=int(((leaf > 0) & (leaf < 1e-8)).sum()),
        leaf_zero=int((leaf == 0).sum()),
        uptake_error=h["uptake_error"].max(),
        root_water=h["uptake"].sum(),
        max_swe=h["swe_peak"].max(),
        min_surface=h["surface_min"].min(),
        max_hydro=h["ice_peak"].max(),
        negative_min=days[:, 0].min(),
        alt_min=h["altmax"].min(),
    )
    return item


def verify_events(m, read):
    """Recompute the physical eligibility from each step's evidence, without a site lookup."""
    ev = read("events")
    table = read("tables")
    years = (ev["clock"] - 1) // 17520 + 1961
    rows = []
    for y in np.unique(years):
        ii = np.flatnonzero(years == y)
        tap = {}
        if (abs(ev["snow_balance"][ii]) >= contract.LIMIT).any():
            tap = read("gone-" + str(y))
            verify(m["snow_proof"][str(y)]["control"]["bits_different"] == 0, "snow observer changed result")
            verify(all(len(v) == len(ii) for v in tap.values()), "incomplete snow observation")
        for local, i in enumerate(ii):
            x = {name: v[i] for name, v in ev.items()}
            x.update({name: v[local] for name, v in tap.items()})
            e = m["water_events"][i]
            verify(e["k"] == x["clock"] and e["reason"] == water.explain(x, table), "water explanation")
            rows.append(dict(e, **{k: float(x[k]) for k in contract.CHANNELS}))
    return rows


def summarize(location, receipt, code, plan, pilot):
    """Independent second process. Verify every pin before using derived statistics."""
    site = receipt["key"]
    role = plan["sites"][site]["isolation"]
    home = location / role / site
    verify(
        home.resolve(strict=True) == home and (home / "seal.json").read_bytes() == records.encode(receipt),
        "changed site receipt",
    )
    with station.bundle(home / "column.zip", code, site, role, expected=receipt["archive"]) as (m, load, _):
        verify(
            m["label"] == location.name
            and m["rank"] == receipt["rank"]
            and m["status"] == receipt["status"]
            and m["code"] == receipt["code"] == code
            and sha(records.encode(m)) == receipt["receipt"],
            "packet identity",
        )
        read = lru_cache(None)(load)
        station.inspect(m, read, pilot=pilot)
        for name in m["files"]:
            read(name)
        payload = {}
        out = dict(seal=receipt, job=m["job"], label=m["label"], status=m["status"], through=m.get("through", 1960))
        if m["status"] in ("error", "short"):
            out.update(error=m.get("error", m.get("halt", "not finished")))
            return out, {}, m
        detailed = bind(m, plan)
        if "exit" in m:
            out["exit"] = m["exit"]
        out.update(cost=judge.cost(m), bound=sha(records.encode(m["input"])))
        if out["through"] >= 1961:
            history, first, jan, dec = (read(k) for k in ("history", "first", "jan", "dec"))
            points = profile(history, dec, m)
            out.update(anchors=judge.checkpoint_audit(m, jan, dec, first, read), series=points)
            verify(all(str(k) in m["restarts"] for k in points["snow"] + points["ice"]), "missing covered restart")
            verify(
                set(m.get("water_restarts", {})) == set(m["restarts"])
                and not any(r["bits_different"] for r in m.get("water_restarts", {}).values()),
                "raw water replay",
            )
            vote = ledger.describe_all(read("water"), history["bits"])
            # The full raw arrays have already passed their byte signatures.
            # Reductions over concatenated arrays may be different in NumPy
            # builds. Preserve both sums. Decisions never depend on these sums.
            out["sum_diffs"] = compare_water(m["audit"], vote)
            if vote["warnings"]:
                out["warnings"] = verify_events(m, read)
            if detailed and m["status"] in ("complete", "probe"):
                for phase, source in (("first", first), ("jan", jan), ("dec", dec)):
                    payload.update({phase + "." + k: v for k, v in source.items()})
                payload.update(
                    days=history["days"],
                    uncut=history["uncut"],
                    carbon_first=history["carbon"][:730],
                    leaf=history["carbon"][:, 0],
                    vegetation=history["vegetation"],
                )
                if site in DETAIL:
                    payload.update(
                        {
                            k: history[k][:730]
                            for k in (
                                "clock",
                                "bits",
                                "supply_end",
                                "supply_first",
                                "growth_water",
                                "swe_end",
                                "ice_end",
                                "uptake",
                            )
                        }
                    )
                out["detail"] = records.tree_signature(payload)
        return out, payload, m


def rank_reads(source, base, plan):
    """Distinguish a rank readback from the independent re-read below. Recovered data need both provenance and identity."""
    parent = base / source["label"]
    verify(parent.resolve(strict=True) == parent and parent.is_dir(), "batch path")
    seen = set()
    groups = {}
    pilot = source["pilot"]
    for rank in range(source["ranks"]):
        directory = parent / ("rank-" + str(rank))
        ticket = parent / f"read-{rank}.json"
        if not ticket.is_file():
            continue
        raw = ticket.read_bytes()
        read = json.loads(raw)
        code = source["code"]
        verify(
            read["label"] == parent.name
            and read["code"] == code
            and read["rank"] == rank
            and read["ranks"] == source["ranks"]
            and read["plan"] == inventory.PLAN
            and read["pilot"] == pilot
            and not read["release"]
            and read["job"] == source["job"],
            "readback identity",
        )
        report = records.data(directory / "report.json", read["report"])
        verify((directory / "report.sha").read_text().strip() == read["report"], "changed rank receipt")
        verify(
            report["rank"] == rank
            and report["code"] == code
            and report["job"] == source["job"]
            and report["label"] == parent.name
            and not report["release"],
            "report identity",
        )
        items = {r["key"]: r for r in report["results"]}
        verify(
            len(items) == len(report["results"])
            and set(items) <= plan["sites"].keys()
            and set(read["keys"]) <= items.keys()
            and not seen.intersection(items),
            "duplicate or stray key",
        )
        seen.update(items)
        if read["ok"]:
            verify(set(items) == set(read["keys"]) and not report["faults"], "incomplete rank")
        groups[rank] = dict(
            file=sha(raw),
            report=read["report"],
            ok=read["ok"],
            keys=read["keys"],
            rss_kib=report["rss_kib"],
            wall=report["elapsed"],
            items=items,
        )
    return groups


def pick(home, keys, batches, plan, *, incomplete=False):
    """Keep any prior interruption in the audit trail. Never replace a sealed physical rejection."""
    trace = {k: [] for k in keys}
    ranks = {}
    for s in batches:
        label = s["label"]
        verify(
            re.fullmatch("(pilot|panel)-[0-9]{2}", label)
            and label not in ranks
            and s["pilot"] == label.startswith("pilot-")
            and s["code"] == batches[0]["code"],
            "distinct same-code batches",
        )
        ranks[label] = rank_reads(s, home, plan)
        for k in keys:
            r = plan["sites"][k]["isolation"]
            path = home / label / r / k
            if not path.exists():
                continue
            verify(path.resolve(strict=True) == path and path.is_dir(), "bad site path")
            if not (path / "seal.json").is_file():
                trace[k].append(dict(label=label, job=s["job"], status="unsealed"))
                continue
            info = json.loads((path / "seal.json").read_bytes())
            verify(
                info["key"] == k and info["role"] == r and info["code"] == s["code"] and 0 <= info["rank"] < s["ranks"],
                "wrong site or rank",
            )
            reader = ranks[label].get(info["rank"])
            exit_read = False
            if reader:
                verify(reader["items"][k] == info, "rank and station receipts differ")
                exit_read = k in reader["keys"]
            trace[k].append(dict(label=label, job=s["job"], status=info["status"], seal=info, exit_read=exit_read))
    for k, attempts in trace.items():
        verify(all(a["status"] in ("short", "unsealed", "error") for a in attempts[:-1]), "unjustified retry " + k)
        if not incomplete:
            verify(attempts and attempts[-1]["status"] in ("physical_exit", "complete", "probe"), "incomplete " + k)
    return trace, ranks


def audit(folder, run):
    for role, meta in run["groups"].items():
        raw = (folder / (role + ".zip")).read_bytes()
        verify(sha(raw) == meta["sha"], "role digest")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            rows = json.loads(z.read("index.json"))
            verify(len(rows) == meta["sites"] and len(rows) == len(set(rows)), "role count")
            names = {"index.json"}
            for k, v in rows.items():
                if v["status"] in ("unsealed", "not_started"):
                    verify(run["incomplete"] and not v["exit_read"] and "seal" not in v, "unreported absence")
                    continue
                names.add(k + ".json")
                m = json.loads(z.read(k + ".json"))
                verify(
                    m["role"] == role
                    and m["key"] == k
                    and m["code"] == run["producer"]
                    and sha(records.encode(m)) == v["seal"]["receipt"]
                    and not m["release"],
                    "site readback",
                )
                if "detail" in v:
                    verify(role != "test", "protected physical role only")
                    names.add(k + ".npz")
                    with np.load(io.BytesIO(z.read(k + ".npz")), allow_pickle=False) as data:
                        verify(records.tree_signature(dict(data)) == v["detail"], "numeric readback")
            verify(len(z.namelist()) == len(names) and set(z.namelist()) == names, "file inventory")


def build(folder, base, plan, manifest, code, *, incomplete=False):
    t = time.monotonic()
    pilot = manifest[0]["pilot"]
    keys = list(panel.SAMPLE) if pilot else list(plan["sites"])
    verify(not pilot or (len(manifest) == 1 and not incomplete), "one pilot")
    trace, ranks = pick(base, keys, manifest, plan, incomplete=incomplete)
    run = dict(
        code=code,
        producer=manifest[0]["code"],
        sources=manifest,
        plan=inventory.PLAN,
        pilot=pilot,
        groups={},
        ranks=ranks,
        job=os.getenv("SLURM_JOB_ID"),
        release=False,
        incomplete=incomplete,
    )
    for role in GROUPS:
        group = [k for k in keys if plan["sites"][k]["isolation"] == role]
        if not group:
            continue
        selected = {}
        dest = folder / (role + ".zip")
        with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as f:
            for i, k in enumerate(group):
                if not trace[k] or trace[k][-1]["status"] == "unsealed":
                    selected[k] = dict(
                        status="unsealed" if trace[k] else "not_started", attempts=trace[k], exit_read=False
                    )
                    continue
                last = trace[k][-1]
                value, arrays, m = summarize(base / last["label"], last["seal"], run["producer"], plan, pilot)
                verify(value["job"] == last["job"] and (m["status"] == "probe") == pilot, "job or run type")
                selected[k] = dict(value, attempts=trace[k], exit_read=last["exit_read"])
                f.writestr(k + ".json", records.encode(m))
                if arrays:
                    buf = io.BytesIO()
                    np.savez(buf, **arrays)
                    f.writestr(k + ".npz", buf.getvalue())
                if i % 40 == 0:
                    print("processed", role, i + 1, int(time.monotonic() - t), flush=True)
            f.writestr("index.json", records.encode(selected))
        run["groups"][role] = dict(
            sha=sha(dest.read_bytes()),
            sites=len(group),
            bytes=dest.stat().st_size,
            status=dict(Counter(v["status"] for v in selected.values())),
        )
    verify(sum(v["sites"] for v in run["groups"].values()) == len(keys), "missing outputs")
    audit(folder, run)
    run.update(elapsed=time.monotonic() - t, process_cpu=time.process_time())
    token = records.write(folder / "run.json", records.encode(run))
    records.write(folder / "receipt", (token + "\n").encode())
    print("sealed", token, run["groups"], flush=True)
    return token


def compare_water(original, again):
    sums = {"absolute", "signed", "warning_signed", "warning_absolute"}
    verify(original.keys() == again.keys() and set(contract.CHANNELS) <= again.keys(), "water fields")
    diffs = {}
    for k, a in original.items():
        b = again[k]
        if k not in contract.CHANNELS:
            verify(a == b, "water disposition")
        else:
            verify(set(a) == set(b) and sums <= a.keys(), "water summary")
            for j in a:
                if j in sums:
                    if b[j] != a[j]:
                        # Conservative forward bound for two reductions of
                        # identical binary64 inputs, even if both are serial.
                        prefix = "warning_" if j.startswith("warning_") else ""
                        n = int(a["count" if prefix else "steps"])
                        scale = max(a[prefix + "absolute"], b[prefix + "absolute"])
                        u = np.finfo(np.float64).eps / 2
                        verify(
                            1 < n <= 876000
                            and np.isfinite(scale)
                            and scale >= 0
                            and abs(b[j] - a[j]) <= 2 * (n - 1) * u * scale / (1 - 2 * (n - 1) * u),
                            "inconsistent signed water summary",
                        )
                        diffs[k + "." + j] = b[j] - a[j]
                else:
                    verify(a[j] == b[j], "water count, clock or peak")
    return diffs


def permit(manifest, code, sample):
    verify(
        manifest["reader"] == code
        and manifest["plan"] == inventory.PLAN
        and re.fullmatch("[a-f0-9]{40}", manifest["producer"])
        and type(manifest["incomplete"]) is bool
        and manifest["sources"],
        "manifest identity",
    )
    seen = set()
    for source in manifest["sources"]:
        name = source["label"]
        verify(
            name not in seen
            and re.fullmatch("(pilot|panel)-[0-9]{2}", name)
            and name.startswith("pilot-") == sample
            and source["pilot"] is sample
            and source["code"] == manifest["producer"]
            and type(source["ranks"]) is int,
            "different model or batch",
        )
        if sample:
            verify(
                len(manifest["sources"]) == 1
                and source["job"] is None
                and source["ranks"] == 1
                and not manifest["incomplete"],
                "pilot source",
            )
        else:
            verify(re.fullmatch("[0-9]+", source["job"]) and 1 <= source["ranks"] <= 24, "job identity")
        seen.add(name)
    if not sample:
        ticket = manifest["preflight"]
        verify(
            re.fullmatch("roll-sample-[0-9]{2}", ticket["label"]) and re.fullmatch("[0-9a-f]{64}", ticket["sha"]),
            "unverified pilot path",
        )
        verify(type(manifest["used"]) is int and 0 < manifest["used"] <= panel.BUDGET - 2400, "allocation")


def main(mode, code, label, pin):
    verify(
        re.fullmatch("[0-9a-f]{40}", code)
        and Path.cwd() == inputs.WORK.with_name(inputs.TAG + "-" + code[:12])
        and re.fullmatch("roll-(sample|all)-[0-9]{2}", label)
        and re.fullmatch("[0-9a-f]{64}", pin)
        and len(os.sched_getaffinity(0)) == 1,
        "readout identity",
    )
    manifest = records.data(inputs.TRANSFER / (label + ".json"), pin)
    sample = label.startswith("roll-sample-")
    permit(manifest, code, sample)
    if sample:
        verify(
            not os.getenv("SLURM_JOB_ID") and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0]), "free test"
        )
    else:
        ticket = manifest["preflight"]
        old = records.data(inputs.OUTPUT / ticket["label"] / "verified.json", ticket["sha"])
        verify(
            old["code"] == code
            and old["pilot"]
            and old["producer"] == manifest["producer"]
            and not old["release"]
            and os.getenv("SLURM_JOB_PARTITION") == "cnall"
            and os.getenv("SLURM_NTASKS") == "1",
            "no pilot or wrong allocation",
        )
    root = inputs.OUTPUT / label
    if mode == "run":
        root.mkdir()
        quota.capture(root, 2700, paired=True)
        build(root, inputs.OUTPUT, inputs.population(), manifest["sources"], code, incomplete=manifest["incomplete"])
    else:
        verify(mode == "read", "reader mode")
        receipt = (root / "receipt").read_text().strip()
        doc = records.data(root / "run.json", receipt)
        verify(
            doc["code"] == code
            and doc["producer"] == manifest["producer"]
            and doc["sources"] == manifest["sources"]
            and doc["plan"] == inventory.PLAN
            and doc["pilot"] == sample
            and doc["job"] == os.getenv("SLURM_JOB_ID")
            and not doc["release"]
            and doc["incomplete"] == manifest["incomplete"],
            "changed receipt",
        )
        audit(root, doc)
        stamp = dict(
            code=code,
            producer=doc["producer"],
            job=doc["job"],
            pilot=sample,
            manifest=pin,
            receipt=receipt,
            release=False,
        )
        print("verified", records.write(root / "verified.json", records.encode(stamp)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
