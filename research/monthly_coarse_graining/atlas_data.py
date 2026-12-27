"""Independent D9 nominal indices. Always read a complete 1961–2010 trajectory."""

import json
import shutil
import traceback
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import atlas_plan as plan
from . import compact_package as pkg
from . import expand_ledger, expand_reuse, expand_signed
from . import joint_common as jc
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_net as net
from . import net5_inventory as meta
from . import teacher50_run as blocks
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write

OUT = meta.BASE / plan.NAME
SOURCES = tuple(dict.fromkeys((*expand_ledger.SOURCES, "joint_common", "atlas_plan", "net5_inventory", "atlas_data")))
ALTERED = {"compact_prepare", "compact_model", "compact_water", "bridge_cold_column"}
OVERLAP = {
    "101.0-117.0": "0de5ac0375560ba440e35a4b6b9beac8bdc70aeef57c624d648401c4aa9b03f6",
    "319.0-073.0": "0a0b96b597c2ce34b319cd783ccc3bad5a09851eb330f96dbf108a7e260c3b3f",
}


def active(root):
    plan.registered()
    verify(
        common.PLAN == plan.PROTOCOL and common.CAMPAIGN == plan.NAME and common.OUT == OUT, "explicit atlas campaign"
    )
    verify(shutil.disk_usage(root).free > 88 * 2**30, "disk headroom")


@lru_cache(maxsize=2)
def old_catalog(root):
    _, _, legacy, joint = meta.static(root)
    return legacy, joint


@lru_cache(maxsize=2)
def continuity(root):
    # A D2 and two D3 stations generated on both sides of the four-file change.
    same = {}
    for s, pin in OVERLAP.items():
        data, _ = store.sealed(root / meta.BASE / jc.D6 / "sites" / s / "ledger-01", pin)
        proof = data["legacy"]
        verify(
            data["site"] == s
            and "base" in proof["bitwise_equal"]
            and proof["inputs"]["bits_different"] == proof["matches"]["base"]["bits_different"] == 0,
            "D6 overlap",
        )
        same[s] = pin
    old = old_catalog(root)[1]["021.0-111.0"]
    use, _ = jc.use(root, old["site"], pin=old["pin"])
    folder = root / meta.BASE / jc.D5 / "sites" / old["site"] / use["stages"]["control"]
    row, pin = store.sealed(folder, use["pins"]["control"])
    verify(row["passed"] and row["legacy"]["bits_different"] == row["trace"]["bits_different"] == 0, "D2 overlap")
    same[old["site"]] = pin
    return same


@lru_cache(maxsize=12)
def changes(encoded):
    diff = expand_reuse.source_changes(json.loads(encoded))
    verify(set(diff) == ALTERED, "unreviewed legacy numerical source")
    return diff


def original(root, s, weather, ident, records):
    info = meta.paper(weather, s)
    paper, deck = common.paper(root, s)
    from .multisoil_physics import audit_deck

    audit_deck(deck)
    for k, v in paper.items():
        got = weather["paper"][k]
        verify((root / got).resolve() == (root / v).resolve() if k in ("original", "used") else got == v, "paper " + k)
    verify(weather["runtime"] == ident, "platform changed")
    verify(all(y["forcing_sha256"] == records[str(y["year"])]["sha256"] for y in weather["years"]), "forcing digest")
    return info


def legacy_paths(root, s):
    pilot = s in meta.D2_PILOTS
    home = root / meta.BASE / (meta.D2 if pilot else meta.D3)
    home = home / s if pilot else home / "sites" / s
    return (
        home / ("input01" if pilot else "input-01"),
        home / ("accept01" if pilot else "accept-01"),
        home / ("generate01" if pilot else "base-01"),
        home / ("labels01" if pilot else "base-blocks") / "base",
    )


def old_open(root, s, pins, *, verify_all):
    src, accept, gen, folder = legacy_paths(root, s)
    w, _ = store.sealed(src, pins["inputs"])
    initial = pkg.rebuild(pkg.read_npz(src / "initial.npz", w["initial"]))
    verify(
        set(initial) == {"column", "site", "params", "seed"} and int(initial["column"].clock) == 0, "starting column"
    )
    np.testing.assert_array_equal(initial["column"].plant.carbon, 0)
    np.testing.assert_array_equal(initial["params"], w["paper"]["parameter_readback"])
    np.testing.assert_array_equal(initial["site"].arjv, w["paper"]["arjv"])
    np.testing.assert_array_equal(initial["site"].heat.njsc, [2])
    verify(plan.SITES[s] == 2 and w["site"] == s, "legacy scope")
    halves, targets, checks, closure = [], [], {}, {}
    prior, seed = initial["column"], initial["seed"]
    params = initial["params"]
    prev = pins["inputs"]
    if verify_all:
        signed, _ = store.sealed(accept, pins["seal"])
        arm = signed["arms"]["base"]
        link = arm["link"]
        verify(
            arm["daily"] == dict(fields=33, days=18250, max_abs=0.0, zero_mismatches=0)
            and arm["first"] == dict(fields=78, max_abs=0.0),
            "uncontrolled legacy trace",
        )
        verify(arm["audit"]["last_clock"] == 876000 and signed["native_max_abs"] <= 1e-8, "legacy audit")
        evidence = signed["attempt"] if "attempt" in signed else signed["attempts"][0]
        made, _ = store.sealed(gen, evidence)
        verify(
            sha(json.dumps(made["source"], sort_keys=True).encode()) == link["code"]
            and w["runtime"] == signed["runtime"] == made["runtime"]
            and made["inputs"] == pins["inputs"],
            "source binding",
        )
        diff = changes(json.dumps(made["source"], sort_keys=True))
        verify(changes(json.dumps(w["source"], sort_keys=True)) == diff, "input source")
    for end in store.ENDS:
        k = str(end)
        half = pkg.read_npz(src / f"half-{k}.npz", w["blocks"][k]["half"])
        halves.append(half)
        p = folder / k
        if verify_all:
            raw = pkg.read_npz(src / f"raw-{k}.npz", w["blocks"][k]["raw"])
            verify(
                set(raw) == {*cache.source.RAW, "Height_Lev1", "Height_Levuv"}
                and all(v.shape == (1825, 4) and v.dtype == np.float64 and np.isfinite(v).all() for v in raw.values()),
                "raw 6h",
            )
            for dst, name in (("zlev", "Height_Lev1"), ("zlevuv", "Height_Levuv")):
                np.testing.assert_array_equal(half[dst], np.repeat(raw[name], 12, axis=1))
            h = blocks.header(link, end, prev)
            prev, f, state, one = blocks.read_block(p, h, expected=arm["blocks"][k])
            row, _ = store.sealed(p, prev)
            checks_now = blocks.check_block(f, prior, state, one, initial["seed"], h)
            verify(row["checks"] == checks_now, "changed block accounting")
            for name, val in checks_now["closure"].items():
                closure[name] = max(closure.get(name, 0.0), val)
            checks[k] = expand_signed.audit(
                f, seed, params[3], air=half["temp_air"], slope=params[1], weights=initial["site"].geometry.root_weights
            )
            prior, seed = state, state.plant.carbon
            pins["labels"][k] = row["labels"]
            targets.append({key: f[key] for key in cache.TARGETS})
        else:
            file = p / "labels.npz"
            pkg.checked(file, pins["labels"][k])
            with np.load(file, allow_pickle=False) as a:
                verify(len(a.files) == len(set(a.files)) == 54, "label schema")
                targets.append({key: a[key] for key in cache.TARGETS})
    days = cache.source.check_weather(cache.source.join(halves), w["years"], initial)
    ex = cache.example(initial, days, cache.join(targets), params)
    report = {}
    if verify_all:
        verify(int(prior.clock) == 876000, "end clock")
        report.update(
            signed=expand_ledger.merge(checks),
            closure=closure,
            source_delta=diff,
            control=arm["daily"],
            generation=evidence,
        )
    return ex, report


def data(root, row):
    s = row["site"]
    verify(s in plan.SITES and row["role"] == plan.ROWS[s]["role"], "station role")
    if row["provider"] in (meta.D2, meta.D3):
        return old_open(root, s, row["pins"], verify_all=False)[0]
    path = root / meta.BASE / row["provider"] / "sites" / s / row["cache_dir"]
    r, _ = store.sealed(path, row["pins"]["cache"])
    verify(
        r["site"] == s
        and r["njsc"] == plan.SITES[s]
        and r["inputs"] == row["pins"]["inputs"]
        and r["physics"] == meta.TREE
        and r["paper"]["deck"] == row["origin"]["deck"],
        "cache pin",
    )
    initial = pkg.rebuild(pkg.read_npz(path / "initial.npz", r["initial"]))
    parts, targets = [], []
    for end in ("1995", "2010"):
        fields = cache.read_fields(path / f"forcing-{end}.npz", r["drivers"][end], r["format"])
        parts.append(cache.split(fields, "half"))
        targets.append(cache.read_fields(path / f"base-{end}.npz", r["arms"]["base"]["files"][end], r["format"]))
    days = cache.source.check_weather(cache.source.join(parts), r["years"], initial)
    return cache.example(initial, days, cache.join(targets), np.asarray(row["origin"]["parameters"]))


def batch(ex):
    verify(len(ex.obs) == 18250 and tuple(ex.obs.shape) == (18250, 6), "daily supervision")
    np.testing.assert_array_equal(ex.case.days.end_clock, 48 * np.arange(1, 18251))
    item = net.item(ex, "joint")
    import jax

    verify(len(jax.tree.leaves(item)) == 158, "D7 batch schema")
    return jc.fingerprint(item)


def reusable(root, s, row, records, ident):
    legacy, joint = old_catalog(root)
    if s in joint:
        r, pin = jc.use(root, s, pin=joint[s]["pin"])
        verify(r["supervision"] and r["instrument_differences"] == 0 and r["signed"]["passed"], "D7 supervision")
        folder = root / meta.BASE / r["provider"] / "sites" / s
        w, _ = store.sealed(folder / r["stages"]["input"], r["pins"]["input"])
        origin = original(root, s, w, ident, records)
        ex = jc.example(root, s, r)
        row.update(
            provider=r["provider"],
            origin=origin,
            cache_dir=r["stages"]["cache"],
            pins=dict(use=pin, inputs=r["pins"]["input"], cache=r["pins"]["cache"]),
            batch=r["batch"],
            strict=r["strict"],
            category="strict" if r["strict"] else "method",
            signed=r["signed"],
            closure=r["closure"],
            old_fit=r["train"],
        )
    else:
        release = legacy[s]
        _, old = meta.legacy(root / meta.BASE, s, release)
        pins = dict(inputs=old["inputs"], seal=old["seal"], labels={})
        src = legacy_paths(root, s)[0]
        w, _ = store.sealed(src, pins["inputs"])
        origin = original(root, s, w, ident, records)
        ex, audit = old_open(root, s, pins, verify_all=True)
        row.update(
            provider=old["provider"],
            origin=origin,
            pins=pins,
            batch=batch(ex),
            members=old["members"],
            bytes=old["bytes"],
            files=old["files"],
            strict=None,
            category="legacy_exploratory",
            overlaps=continuity(root),
            **audit,
        )
    verify(batch(ex) == row["batch"], "source tensor")
    return ex


def finalize(root, row, ex):
    verify(row["signed"]["passed"] and row["signed"]["days"] == 18250, "signed ledger")
    verify(batch(data(root, row)) == row["batch"], "training tensor readback")
    row["end_clock"] = 876000
    row["annual"] = ex.obs[364::365, 2:4].tolist()
    row["columns"] = list(cache.TARGETS)
    row["eligible"] = row["role"] == "train" and row["site"] not in {*meta.LATE, *meta.KNOWN, meta.COLD}


def index(root, s, revision="index-01", pin=None):
    verify(s in plan.SITES and revision in ("index-01", "index-02", "index-03", "index-04"), "index request")
    row, actual = store.sealed(root / OUT / "sites" / s / revision, pin)
    verify(
        row["site"] == s
        and row["stage"] == "index"
        and row["protocol"] == plan.PROTOCOL
        and row["physics"] == meta.TREE
        and row["role"] == plan.ROWS[s]["role"]
        and row["signed"]["passed"]
        and row["end_clock"] == 876000
        and row["columns"] == list(cache.TARGETS),
        "index identity",
    )
    return row, actual


def read(root, s, revision, pin, *, training):
    row, _ = index(root, s, revision, pin)
    if training:
        plan.fit_only([s])
        verify(row["eligible"], "ineligible")
    ex = data(root, row)
    verify(batch(ex) == row["batch"], "training arguments changed")
    return ex


def candidates(root):
    old, current = old_catalog(root)
    todo = [x["site"] for x in plan.published("NET5_QUEUE") if x["task"] == "legacy_review"]
    for s in list(current) + sorted(old):
        if s not in todo and (s in current or old[s]["base"]):
            todo.append(s)
    plan.fit_only(todo)
    verify(len(todo) == 94, "78 + 19 - 3")
    return todo


def run(args):
    active(args.root)
    proc, ident = common.runtime(args)
    base = common.identity(args)
    code = common.scripts(SOURCES)
    verify(
        base["physics"] == meta.TREE
        and ident["source_sha256"] == meta.PACKAGE
        and Path(base["module"]).resolve().parents[1] == plan.HERE.parents[1],
        "study checkout",
    )
    records, _ = inputs.checked_files(args.root)
    todo = candidates(args.root)
    requested = args.site or todo
    plan.fit_only(requested)
    verify(set(requested) <= set(todo), "no unregistered sources")
    bad = []
    for s in requested:
        dest = args.root / OUT / "sites" / s / args.revision
        if (dest / "complete.json").exists():
            index(args.root, s, args.revision)
            continue
        start = perf_counter(), process_time()
        active(args.root)
        dest.mkdir(parents=True, exist_ok=False)
        row = dict(
            site=s,
            stage="index",
            protocol=plan.PROTOCOL,
            split=plan.SPLIT_SHA,
            njsc=plan.SITES[s],
            role=plan.ROWS[s]["role"],
            started=jc.now(),
            runtime=ident,
            source=code,
            **base,
        )
        try:
            ex = reusable(args.root, s, row, records, ident)
            finalize(args.root, row, ex)
            del ex
            verify(common.scripts(SOURCES) == code, "source change")
            row.update(**store.elapsed(start), peak_mib=proc.memory_info().peak_wset / 2**20, finished=jc.now())
            token = store.seal(dest, row)
            print(s, token, row["category"], row["eligible"], row["wall_s"], flush=True)
        except Exception as error:
            row.update(**store.elapsed(start), reason=str(error), error=traceback.format_exc())
            write(dest / "failure.json", row)
            print("rejected", s, str(error)[:200], flush=True)
            bad.append(s)
            if len(bad) >= 3 and len(bad) == requested.index(s) + 1:
                break
    print("rejected", bad, flush=True)
    return int(bool(bad))


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--site", nargs="+", choices=plan.TRAIN)
    parser.add_argument("--revision", choices=("index-01", "index-02", "index-03"), default="index-01")
    raise SystemExit(run(parser.parse_args()))
