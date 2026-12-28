"""No model calls. Read the fixed eight-site kit and a Slurm evidence tar without extracting it."""

import hashlib
import io
import json
import re
from pathlib import PurePosixPath

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import phase_long
from . import feedback_report, observe, paired, paired_validation, portable

JOB = "17765277"
RECOVERY = "17766096"
INTERRUPTED = "329.0-085.0"
START = "a4a71e45b58d8a92f4796ff33b3b6687ea60d69b46b4aa52ea0b3657e2e5a867"
LAUNCHER = "301d64bfff53087d48b857882ab2f2e7cc1e54aa650b41a02668d07193667333"
YEARS = tuple(map(str, range(1961, 2011)))
STUDY = feedback_report.STUDY


def members(archive):
    """Accept ordinary unique POSIX members only. Never follow archive links or use extractall."""
    files = {}
    for item in archive:
        name = item.name
        p = PurePosixPath(name)
        verify(
            not p.is_absolute()
            and ".." not in p.parts
            and str(p) == name
            and "\\" not in name
            and (item.isfile() or item.isdir())
            and name not in files,
            "unsafe or duplicate member",
        )
        files[name] = item
    return {k: v for k, v in files.items() if v.isfile()}


def read(archive, name, pin):
    item = archive.getmember(name)
    verify(item.isfile(), "non-file member")
    with archive.extractfile(item) as h:
        buf = h.read()
    verify(len(buf) == item.size and sha(buf) == pin, "archive digest: " + name)
    return buf


def arrays(buf, keys=None):
    with np.load(io.BytesIO(buf), allow_pickle=False) as f:
        verify(len(f.files) == len(set(f.files)), "duplicate array")
        return {k: f[k] for k in (f.files if keys is None else keys)}


def source(inputs, out):
    study = json.loads(read(out, "study.json", STUDY))
    plan = json.loads(read(inputs, "payload/plan.json", study["plan"]))
    verify(
        plan["protocol"] == portable.identity("paired")
        and plan["code"] == study["code"]
        and list(paired.SITES) == study["sites"]
        and not any(study[k] for k in ("production", "training_ready", "release", "original_ready")),
        "scope",
    )
    return study, plan


def reference(inputs, plan, site):
    """Use the exact full JAX series for both comparisons. No unpickling or live worktree."""
    verify(site in paired.SITES, "site")
    row = plan["sites"][site]

    def load(key, pin=None):
        name = site + "/" + key
        size, digest = plan["files"][name]
        verify(pin is None or digest == pin, "unrelated " + name)
        data = read(inputs, "payload/data/" + name, digest)
        verify(len(data) == size, "length")
        return data

    records = {k: json.loads(load(k + "/run.json", pin)) for k, pin in row["pins"].items()}
    old = records["pairs"]
    native = records["native"]
    raw = records["physical"]
    for k, w in records.items():
        verify(
            w["site"] == site
            and w["stage"] == k
            and w["njsc"] == row["usda"]
            and w["physics"] == plan["protocol"]["physics"]
            and w["precision"] == "float64",
            "reference identity",
        )
    verify(
        old["full"]
        and old["through"] == 2010
        and old["inputs"] == row["pins"]["input"]
        and old["native"] == row["pins"]["native"]
        and old["physical"] == row["pins"]["physical"]
        and native["paper"] == records["input"]["paper"]
        and native["paper"]["parameter_readback"] == row["params"],
        "parent",
    )
    series = []
    prior = "-"
    for i, year in enumerate(YEARS):
        root = "native/" + year + "/"
        pin = native["years"][year]
        link = json.loads(load(root + "link.json"))
        meta = json.loads(load(root + "year.json", pin))
        verify(
            link["previous"] == prior
            and link["annual"] == old["annual"][year]["pin"] == pin
            and meta["year"] == int(year)
            and meta["site"] == site
            and meta["parameters"] == row["params"]
            and meta["arjv"] == row["arjv"]
            and meta["initial_clock"] == i * 17520
            and meta["last_clock"] == (i + 1) * 17520,
            "year chain",
        )
        values = np.load(io.BytesIO(load(root + "days.npy", meta["daily"])), allow_pickle=False)
        verify(values.shape == (365, 10) and values.dtype == np.float64, "year shape")
        np.testing.assert_array_equal(values[-1, 2:4], old["annual"][year]["native"])
        series.append(values)
        prior = pin
    full = np.concatenate(series)
    historical = ledger(load("physical/daily.npz", raw["files"]["daily"]), records["input"]["seed_gC"])
    verify(audit.ten(full, historical) == old["daily"], "old daily reproduction")
    return full, historical, old, {k: w["git"] for k, w in records.items()}


def ledger(blob, amount):
    data = arrays(blob, ("clock", "obs", "carbon.live_carbon", "carbon.death", "carbon.turnover"))
    np.testing.assert_array_equal(data["clock"], 48 * np.arange(1, 18251))
    return cold.ledger(data, amount)


def sealed_log(out, job, *, reused=False):
    """Bind every transaction to the worker's published hash, not just a downloaded marker."""
    submit = "submit-02.txt" if job == RECOVERY else "submit-01.txt"
    with out.extractfile(submit) as h:
        verify(h.read().decode().strip() == "Submitted batch job " + job, "different submission")
    with out.extractfile(f"paired-{job}.out") as h:
        body = h.read().decode()
    marker = "reused" if reused else "sealed"
    matches = re.findall("^" + marker + r" (\S+) ([0-9a-f]{64}) (\w+) release=False$", body, re.MULTILINE)
    pins = {s: (p, outcome) for s, p, outcome in matches}
    verify(len(matches) == len(pins) and set(pins) <= set(paired.SITES), "duplicate or foreign completion")
    return pins


def check_manifest(out, files, prefix, manifest):
    subset = {k[len(prefix) :]: v for k, v in files.items() if k.startswith(prefix)}
    verify(manifest and set(subset) == set(manifest), "missing or extra result")
    for name, member in subset.items():
        with out.extractfile(member) as h:
            verify([member.size, hashlib.file_digest(h, "sha256").hexdigest()] == manifest[name], "damaged " + name)


def receipt(out, files, plan, study, site, sealed, *, job=JOB):
    verify(site in paired.SITES and site in sealed, "unsealed site")
    pin, outcome = sealed[site]
    root = "sites/" + site + "/"
    (marker,) = [k for k in files if k.startswith(root) and k.endswith("/complete.json")]
    folder = marker.removesuffix("complete.json")
    verify(
        re.fullmatch(re.escape(root) + r"attempt-[a-f0-9]{32}/", folder) and folder + "failure.json" not in files,
        "attempt",
    )
    with out.extractfile(marker) as h:
        verify(json.load(h) == dict(report=pin), "changed receipt")
    with out.extractfile(folder + "start.json") as h:
        start = json.load(h)
    r = json.loads(read(out, folder + "run.json", pin))
    expected = {k: study[k] for k in study if k not in ("inspection", "sites", "first", "last", "minimum_mib")}
    row = plan["sites"][site]
    verify(
        r["identity"] == start == dict(**expected, site=site, input=row, study=STUDY)
        and r["job"] == job
        and r["site"] == site
        and r["phase"] == "checked"
        and r["source"] == row["identity"]
        and r["pins"] == row["pins"]
        and r["params"] == row["params"]
        and r["arjv"] == row["arjv"]
        and not r["release"]
        and paired_validation.strict(r) == r["outcome"] == outcome,
        "station scope or outcome",
    )
    args = r["command"]
    verify(
        args[1] == "worker" and len(args[2:]) == 14 and all(key.startswith("--") for key in args[2::2]),
        "worker command",
    )
    flags = dict(zip(args[2::2], args[3::2], strict=True))
    slot, rank = divmod(paired.SITES.index(site), 4)
    verify(
        flags
        == {
            "--cpu": str(r["affinity"][0]),
            "--code": study["code"],
            "--pin": study["plan"],
            "--script": study["script"],
            "--quota": study["quota"],
            "--slot": str(slot),
            "--evidence": STUDY,
        }
        and len(r["affinity"]) == 1
        and paired.select(str(rank), str(slot)) == site,
        "worker binding",
    )
    return folder + "result/", r


class Prefix(io.BytesIO):
    """A numeric D10 cache for the unchanged compact_package.read_npz reader."""

    name = "prefix.npz"

    def read_bytes(self):
        return self.getvalue()


def restore_boundary(load, cross, states):
    """Check the handoff in a fresh read of both five-year blocks and the independent annual flux files."""
    before = states[1994]
    result = {}
    for year, block, offset in ((1995, 1995, 1460), (1996, 2000, 0)):
        keys = (
            "clock",
            "roots",
            "us",
            "moisture",
            "humrel",
            "qsurf",
            "next_humrel",
            "next_qsurf",
            "carbon",
            "transpir",
        )
        full = arrays(load(f"labels/labels-{block}.npz"), keys)
        window = {k: v[offset : offset + 365] for k, v in full.items()}
        end = states[year]
        np.testing.assert_array_equal(window["clock"], int(before.clock) + np.arange(1, 366) * 48)
        for key in ("humrel", "qsurf"):
            np.testing.assert_array_equal(window[key][0, 0], getattr(before.column.fast, key))
            np.testing.assert_array_equal(window["next_" + key][-1], getattr(end.column.fast, key))
        soil = end.column.fast.soil.soil
        for key, value in (
            ("roots", soil.roots),
            ("moisture", soil.mc),
            ("us", soil.us),
            ("carbon", end.column.plant.carbon),
        ):
            np.testing.assert_array_equal(window[key][-1], value)
        if year == 1996:
            np.testing.assert_array_equal(cross["december"], before.column.fast.soil.soil.roots)
            np.testing.assert_array_equal(cross["previous_us"], before.column.fast.soil.soil.us)
            np.testing.assert_array_equal(cross["january"], window["roots"][0])
        flux = arrays(load(f"supply/flux-{year}.npz"))
        verify(set(flux) == set(observe.SIDE), "unexpected side fields")
        record = observe.side(flux, window)
        residual = flux["rootsink"].sum(axis=-1) * flux["area"] - window["transpir"]
        result[str(year)] = dict(first=record["first"], last=record["last"], max_grid=float(abs(residual).max()))
        before = end
    return result


def readback(out, files, root, r, code):
    """Check all bytes, then open the daily ledger, selected restarts and the actual frozen D10 reader."""
    manifest = r["manifest"]
    check_manifest(out, files, root, manifest)
    expected = {f"{mode}/{name}.npz": pin for mode, run in r["runs"].items() for name, pin in run["files"].items()}
    pre = r["reader"]["prefix"]
    expected["prefix.npz"] = pre["pin"]
    verify(expected == {k: v[1] for k, v in manifest.items()}, "report file map")

    def load(k):
        return read(out, root + k, expected[k])

    values = ledger(load("plain/daily.npz"), r["runs"]["plain"]["amount"])
    states = {}
    for year in (1994, 1995, 1996, 2010):
        clock = (year - 1960) * 17520
        plain = arrays(load(f"plain/{year}.npz"))
        states[year] = phase_long.restore(plain, clock)
        np.testing.assert_allclose(audit.stocks(plain), values[clock // 48 - 1, 2:4], atol=1e-8, rtol=0.0)
        for mode in ("labels", "supply"):
            state = arrays(load(f"{mode}/{year}.npz"))
            verify(
                set(state) == set(plain)
                and all(
                    (v.dtype, v.shape, v.tobytes()) == (state[k].dtype, state[k].shape, state[k].tobytes())
                    for k, v in plain.items()
                ),
                "restart changed",
            )
    with Prefix(load("prefix.npz")) as f:
        example = code["unpack"](f, pre["pin"])
    np.testing.assert_array_equal(example.obs, values[:730, :6])
    for kind in ("joint", "conditional"):
        verify(code["fingerprint"](net.item(example, kind)) == pre["fingerprints"][kind], "prefix readback")
    return values, restore_boundary(load, r["cross"], states)


def prefix_delta(old, new, name):
    """The same leading 730 days occupy either a standalone file or part of a larger block."""
    if name.endswith(("daily.npz", "labels-1962.npz")):
        verify(all(len(v) == 730 for v in old.values()), "two-year prefix length")
        new = {k: v[:730] for k, v in new.items()}
    return control.delta(old, new)


def prior_prefix(trio, current, pin, row):
    """Exclude the unpaired third site. Compare prior Linux data directly, including the 54 fields and side fluxes."""
    site = row["site"]

    def report(archive, digest):
        (name,) = [k for k in archive.getnames() if k.startswith(f"sites/{site}/") and k.endswith("/run.json")]
        return name.removesuffix("run.json") + "result/", json.loads(read(archive, name, digest))

    root, old = report(trio, pin)
    here, new = report(current, row["pin"])
    verify(
        old["job"] == "17763127"
        and old["result"] == "prefix_passed"
        and new["job"] == JOB
        and all(old[k] == new[k] for k in ("site", "source", "params", "arjv", "first_clock"))
        and old["last_clock"] == 35040
        and all(old["pins"][k] == new["pins"][k] for k in ("input", "native")),
        "unrelated prefix",
    )
    details = {}
    for name, (_, digest) in old["manifest"].items():
        path = "labels/labels-1965.npz" if name == "labels/labels-1962.npz" else name
        before = read(trio, root + name, digest)
        after = read(current, here + path, new["manifest"][path][1])
        if name != "prefix.npz":
            details[name] = prefix_delta(arrays(before), arrays(after), name)
    verify(len(details) == 24 and details["labels/labels-1962.npz"]["fields"] == 54, "incomplete prefix")
    return dict(
        files=details,
        comparison=control.summary(details),
        same_packed_bytes=old["manifest"]["prefix.npz"] == new["manifest"]["prefix.npz"],
    )


def recovery_records(out, files, follow, second):
    """Accept only the first seven seals plus one separate 329 transaction. No merge of station histories."""
    sealed = sealed_log(out, JOB)
    reused = sealed_log(follow, RECOVERY, reused=True)
    new = sealed_log(follow, RECOVERY)
    verify(
        set(sealed) == set(paired.SITES) - {INTERRUPTED}
        and reused == sealed
        and set(new) == {INTERRUPTED}
        and {k.split("/")[1] for k in files if k.startswith("sites/")} == set(paired.SITES)
        and {k.split("/")[1] for k in second if k.startswith("sites/")} == {INTERRUPTED},
        "unexpected reuse or missing station",
    )
    read(follow, "recover_329.sh", LAUNCHER)
    read(follow, "study.json", STUDY)
    err = read(out, f"paired-{JOB}.err", "eacaeefa217f3be6baa3ca1393a976836443d34ab89459934f15299b22d0cbb3")
    verify(b"First task exited 50s ago" in err and b"task 3: Killed" in err, "missing interruption")
    return sealed | new


def reattempt(out, files, follow, second, row):
    """A byte comparison of two independent trees is evidence, never a substitute for a missing seal."""
    station = f"sites/{INTERRUPTED}/"
    (original,) = [k for k in files if k.startswith(station) and k.endswith("/start.json")]
    prefix = original.removesuffix("start.json")
    fresh = row["attempt"] + "/"
    verify(
        prefix != fresh
        and row["job"] == RECOVERY
        and not any(k.startswith(station) and k.endswith(("/run.json", "/complete.json")) for k in files)
        and read(out, original, START) == read(follow, fresh + "start.json", START),
        "inconsistent interrupted attempt",
    )

    def hashes(tar, members, base):
        result = {}
        for k, item in members.items():
            if k.startswith(base):
                with tar.extractfile(item) as h:
                    result[k.removeprefix(base)] = hashlib.file_digest(h, "sha256").hexdigest()
        return result

    first = hashes(out, files, prefix + "result/")
    final = hashes(follow, second, fresh + "result/")
    verify(len(final) == row["timing"]["files"] == 370, "incomplete recovery")
    changed = sorted(k for k in (first.keys() | final.keys()) if first.get(k) != final.get(k))
    return dict(
        first_job=JOB,
        recovered_job=RECOVERY,
        site=INTERRUPTED,
        first_attempt=prefix.rstrip("/"),
        new_attempt=fresh.rstrip("/"),
        initial_sealed=False,
        first_files=len(first),
        final_files=len(final),
        equal_files=sum(first.get(k) == v for k, v in final.items()),
        different=changed,
    )
