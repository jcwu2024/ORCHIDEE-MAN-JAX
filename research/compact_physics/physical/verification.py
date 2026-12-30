"""Read signed physical results, separate each split and compute evidence without simulation."""

import argparse
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import baseline, inventory, oracle
from ..renewal import records
from ..source_water.contract import CHANNELS
from . import harvest, pairs, score
from .route_audit import write_table

PRODUCER = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"
READER = "eae1395c2443b256613d574d0cbea10eb392a094"
SAMPLE = "bf1232824be9db7f4aa700919d38346fb23dd7375791fed96c078cb82e2f89f4"


def checked(home, pin):
    stamp = records.data(home / "verified.json", pin)
    receipt = stamp["receipt"]
    run = records.data(home / "run.json", receipt)
    proof = records.data(home.parent / "deploy" / (home.name + ".json"), stamp["manifest"])
    harvest.permit(proof, READER, run["pilot"])
    verify(
        (home / "receipt").read_text().strip() == receipt
        and stamp["code"] == run["code"] == READER
        and stamp["job"] == run["job"]
        and run["producer"] == stamp["producer"] == proof["producer"] == PRODUCER
        and run["plan"] == inventory.PLAN
        and not run["release"]
        and not stamp["release"]
        and run["pilot"] == stamp["pilot"]
        and proof["sources"] == run["sources"]
        and proof["incomplete"] == run["incomplete"],
        "batch pins",
    )
    if run["pilot"]:
        verify(pin == SAMPLE and run["job"] is None, "unknown pilot")
    else:
        verify(
            proof["preflight"]["sha"] == SAMPLE and run["job"] and set(run["groups"]) == set(harvest.GROUPS),
            "real campaign",
        )
    harvest.audit(home, run)
    return run


def archives(home, run, role):
    verify(role in run["groups"], "missing group")
    with zipfile.ZipFile(home / (role + ".zip")) as zip:
        idx = json.loads(zip.read("index.json"))
        for key, v in idx.items():
            if "seal" not in v:
                yield key, v, {}, {}
                continue
            m = json.loads(zip.read(key + ".json"))
            fields = {}
            if "detail" in v:
                verify(role in ("train", "dev"), "no state projections for protected cohort")
                with np.load(io.BytesIO(zip.read(key + ".npz")), allow_pickle=False) as f:
                    fields = dict(f)
                verify(records.tree_signature(fields) == v["detail"], "projection")
            yield key, v, m, fields


def duration(item, doc):
    cost = item["cost"]
    total = cost["total"]
    times = item.get("anchors", {}).get("times", {})
    out = dict(
        site=doc["key"],
        role=doc["role"],
        host=doc["host"],
        rank=doc["rank"],
        job=doc["job"],
        builds=cost["events"]["builds"],
        lower=cost["events"]["lower_s"],
        compile=cost["events"]["compile_s"],
        prepared=total["prepared"],
        elapsed=total["wall_s"],
        cpu=total["cpu_s"],
        sealed=item["seal"]["sealed_s"],
        seal_cpu=item["seal"]["cpu_sealed_s"],
        process_peak_kib=total["rss_kib"],
        bytes=item["seal"]["bytes"],
    )
    for label, values in times.items():
        out.update({label + "_" + k: v for k, v in values.items()})
    return out


def evaluate_group(home, run, role, archive, book, history, extras, boundary, warnings):
    tables = defaultdict(list)
    pair_log = {}
    for key, v, doc, payload in archives(home, run, role):
        entries(key, v, doc, payload, archive, book, history, extras, boundary, warnings, tables, pair_log, role)
    return dict(tables), pair_log


def entries(key, v, m, payload, refs, book, history, extras, first, prior, tables, details, role):
    nominal = refs.plan["sites"][key]
    split, paper, official, c108 = book[key]
    verify(role == split == nominal["isolation"], "role mismatch")
    completed = v["status"] == "complete"
    record = dict(
        site=key,
        role=role,
        usda=nominal["njsc"],
        latitude=nominal["latitude"],
        longitude=nominal["longitude"],
        prior=first[key]["reason"] if key in first else "ran_587ed91e",
        C108=c108,
        status=v["status"],
        complete=completed,
        through=v.get("through"),
        read=v["exit_read"],
        strict_water=None,
        paper=None,
        annual=None,
        series=None,
        reference_available=key in refs.keys,
        pair=None,
        teacher=False,
        gradient=False,
        assimilation=False,
        release=False,
        attempts=len(v["attempts"]),
        seal=v.get("seal", {}).get("archive"),
    )
    tables["sites"].append(record)
    if v["status"] in ("unsealed", "not_started", "short", "error"):
        record.update(reason=str(v.get("error", v["status"])))
        return
    verify(
        m["code"] == PRODUCER
        and not any(m[n] for n in ("teacher", "gradient", "assimilation", "release"))
        and m["key"] == key
        and m["role"] == role
        and m["mode"] == "source"
        and m["status"] == v["status"],
        "producer",
    )
    need = harvest.bind(m, refs.plan)
    verify(sha(records.encode(m["input"])) == v["bound"], "site forcing")
    tables["costs"].append(duration(v, m))
    record.update(bound=v["bound"], origin=m["initial"], days_digest=m["input"]["days_digest"])
    if "exit" in v:
        record.update({"exit_" + k: val for k, val in v["exit"].items()})
    if not completed:
        verify(v["status"] == "physical_exit", "unidentified result")
        return
    verify(
        v["through"] == 2010
        and m["validated_days"] == 18250
        and m["closure"]["last_clock"] == 876000
        and ("detail" in v) == need
        and bool(payload) == need
        and v["anchors"]["cuts"] >= 4
        and "1995" in m["restarts"],
        "50-year evidence",
    )
    p = v["series"]
    verify(p["links"] == 49 and p["handoff"]["year"] == 1995 and p["handoff"]["restarted"], "1995/96")
    means = np.array(p["means"])
    ends = np.array(p["ends"])
    verify(np.isfinite(ends).all() and p["zeros"] == m["closure"]["gpp_zeros"], "finite stock and GPP")
    if payload:
        np.testing.assert_array_equal(ends, payload["days"][364::365, 2:4])
        np.testing.assert_array_equal(means, oracle.year_means(payload["days"]))
    s, old = score.totals(key, role, means, ends, paper, official, history.get(key))
    record.update(s)
    tables["history"].extend(old)
    record.update(
        cuts=v["anchors"]["cuts"],
        handoffs=p["links"],
        ice_transfers=len(p["ice"]),
        snow_transfers=len(p["snow"]),
        limited_transfers=sum(q["depth_limits"] for q in p["phase_years"]),
        strict_water=m["strict_water"],
        warnings=m["audit"]["warnings"],
        first_warning=m["audit"]["first"],
        **p["flags"],
    )
    for lbl in (
        "negative",
        "joint_steps",
        "blocked_steps",
        "both_cut_steps",
        "minimum_soil",
        "minimum_air",
        "peak_energy",
        "zeros",
        "min_leaf",
        "tiny",
        "leaf_zero",
        "uptake_error",
        "root_water",
        "max_swe",
        "min_surface",
        "max_hydro",
        "negative_min",
        "alt_min",
    ):
        record[lbl] = p[lbl]
    record.update({"total_" + k: v for k, v in p["integral_mm"].items()})
    record.update({"closure_" + k: v for k, v in m["closure"]["closure"].items()})
    for k in ("tiny_to_green", "no_fractions_positive", "inactive_gpp_nonzero", "deactivated"):
        record[k] = p["pools"][k]
    for q in p["phase_years"]:
        tables["boundaries"].append(dict(site=key, role=role, **q))
    w = m["audit"]
    verify(
        m["strict_water"] == w["strict"] == (not w["warnings"]) and w["warnings"] == len(v.get("warnings", [])),
        "water votes",
    )
    for field in CHANNELS:
        tables["water"].append(dict(site=key, role=role, field=field, **w[field]))
    tables["alerts"].extend(score.water(key, role, v.get("warnings", []), prior.get(key, {})))
    pair = None
    if key in refs.keys:
        pair = refs.pairing(m, payload, paper)
        details[key] = pair
        tables["pairs"].append(score.condensed(key, role, pair, ends, s))
        record.update(
            pair=pair["matched"], reference_columns=pair["columns"], reference_paper=pair["full_paper"]["passed"]
        )
    if key in pairs.PROBES or key in pairs.READS:
        ctrl = pairs.control(refs.home, m, payload)
        tables["transfer"].append(
            dict(
                site=key,
                role=role,
                old=ctrl["old"],
                pin=ctrl["pin"],
                exact=ctrl["exact"],
                input_changes=",".join(ctrl["input_changes"]),
                **ctrl["equal"],
            )
        )
    tables["annual"].extend(score.yearly(key, role, means, ends, paper, official, pair))
    if key in extras:
        tables["auxiliary"].extend(score.auxiliary(ends, history[key], extras[key], pair))


def save(folder, tables, details):
    folder.mkdir()
    out = {}
    for name, rows in tables.items():
        if rows:
            out[name] = dict(rows=len(rows), sha=write_table(folder / (name + ".tsv"), rows))
    if details:
        dest = folder / "pairs.zip"
        with zipfile.ZipFile(dest, "x") as f:
            for k, item in details.items():
                f.writestr(zipfile.ZipInfo(k + ".json"), records.encode(item), compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(dest) as f:
            verify(
                len(f.namelist()) == len(details)
                and all(f.read(k + ".json") == records.encode(m) for k, m in details.items()),
                "pair readback",
            )
        out["pair_details"] = sha(dest.read_bytes())
    return out


def audit(home, pin, out):
    if out.exists():
        raise FileExistsError(out)
    source = checked(home, pin)
    verify(not source["pilot"], "a pilot is never a full panel")
    campaign = home.parent
    archive = pairs.Archive(campaign)
    roster = baseline.oracles(archive.old)
    history, extra = score.histories(archive.old, roster)
    first, warnings = score.previous(campaign, roster)
    out.mkdir()
    index = {}
    sites = []
    for role in harvest.GROUPS:
        tables, details = evaluate_group(home, source, role, archive, roster, history, extra, first, warnings)
        verify({r["site"] for r in tables["sites"]} == {k for k, v in roster.items() if v[0] == role}, "role coverage")
        index[role] = save(out / role, tables, details)
        sites.extend(tables["sites"])
        print(role, len(tables["sites"]), sum(r["complete"] for r in tables["sites"]), len(details), flush=True)
    verify(len(sites) == 669 and len({x["site"] for x in sites}) == 669, "coverage")
    result = dict(
        folder=home.name,
        source=pin,
        reader=READER,
        producer=PRODUCER,
        plan=inventory.PLAN,
        groups=index,
        total=len(sites),
        counts=dict(Counter(v["status"] for v in sites)),
        release=False,
        historical=score.HISTORY,
        annual=baseline.references.ORACLES,
        packet_cache=pairs.CACHE,
    )
    token = records.write(out / "index.json", records.encode(result))
    print("checked", result["counts"], token)
    return token


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("pin")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.home.resolve(), args.pin, args.out.resolve())
