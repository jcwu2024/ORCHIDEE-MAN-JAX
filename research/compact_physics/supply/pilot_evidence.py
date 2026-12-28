"""Re-read the sealed 141 Linux sample and both original Windows references. No integration or release."""

import argparse
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import match, observe, quota, remote
from . import portable as port

READBACK = "bc626a859b93f0627665be9c9e37fbeaadc0c29927b291d3c6834d5cce4a10f0"
REPORT = "0a50145c895e6209c2d6c6d2c2f8ad32eec94a45bdc4a080267d754026c2544c"
NATIVE = "2b0ac9fd731d5f5be423a1c3d2f2392bbbdfe1b639926e38c42ac5e700b57e69"
HOME = Path("outputs/research/compact-physics")


def account(buf, files):
    """Check original Linux stdout on either OS without rewriting POSIX paths as Windows paths."""
    record = json.loads(buf)
    raw = files("quota-" + record["raw_sha256"] + ".txt")
    path = quota.RT.as_posix()
    lines = raw.decode("ascii").strip().splitlines()
    row = " ".join(lines[2:]).split()
    verify(
        record["command"] == ["/usr/bin/lfs", "quota", "-u", "liwei", path]
        and sha(raw) == record["raw_sha256"]
        and lines[0].startswith("Disk quotas for usr liwei ")
        and " ".join(lines[1].split()) == quota.HEADER
        and len(row) == 9
        and row[0] == path
        and record["observed_utc"] == quota.utc(record["observed_epoch"])
        and record["default_grace_s"] == quota.allowance(record["default_grace_raw"].encode())
        and record["project_budget"] == (quota.DEPLOY if record["prepare"] else quota.RUN),
        "quota receipt",
    )
    for dim, fields in (("kib", row[1:5]), ("entries", row[5:])):
        verify(record[dim] == quota.dimension(fields, record["observed_epoch"]), "quota dimension")
    return record["observed_utc"], sha(buf)


def read(archive):
    """Only the two annual sides, mother, metadata and logs were brought back. No extraction."""
    with tarfile.open(fileobj=io.BytesIO(port.decode(archive, READBACK))) as tar:
        records = {p.name: tar.extractfile(p).read() for p in tar}

    def files(suffix):
        (buf,) = [v for k, v in records.items() if k.endswith("/" + suffix)]
        return buf

    def sealed(part):
        (name,) = [
            k.removesuffix("complete.json") for k in records if "/" + part + "/" in k and k.endswith("/complete.json")
        ]
        report = records[name + "run.json"]
        verify(sha(report) == json.loads(records[name + "complete.json"])["report"], "broken report")
        row = json.loads(report)
        verify(row["identity"] == json.loads(records[name + "start.json"]), "changed identity")
        return sha(report), row

    proof, inspection = sealed("checks")
    pin, r = sealed("sites/" + port.CONTROL)
    verify(
        pin == REPORT
        and r["identity"]["inspection"] == proof
        and r["identity"]["env"] == inspection["identity"]["env"],
        "changed sample",
    )
    verify(json.loads(files("deployment.json"))["observed"] == r["identity"]["code"], "execution revision")
    for stage, rc in (("check", 0), ("sample", 1), ("restart", 1)):
        verify(int(files(stage + ".rc")) == rc, "original exit code")
        if rc:
            verify(b"ValueError: failed pilot" in files(stage + ".err"), "unrelated failure")
    for stage, action in (("sample", "sealed"), ("restart", "reused")):
        verify(f"{action} {port.CONTROL} {REPORT}".encode() in files(stage + ".log"), "unexpected replay")
    verify(
        not any(k.endswith("/restart.json") for k in records)
        and files("sample.files") == files("restart.files")
        and len(files("sample.files").splitlines()) == len(r["manifest"]) + 3 == 28,
        "changed replay inventory",
    )
    snapshots = {}
    for name, buf in records.items():
        if "/capacity-" in name:
            when, pin = account(buf, files)
            verify(name.endswith(pin + ".json"), "capacity pin")
            snapshots[when] = pin
    verify(len(snapshots) == 6, "quota inventory")

    def unpack(key):
        buf = files("result/" + key + ".npz")
        verify(r["manifest"][key + ".npz"] == [len(buf), sha(buf)], "changed observation")
        with np.load(io.BytesIO(buf), allow_pickle=False) as z:
            return dict(z)

    return r, snapshots, unpack("labels/labels-1962"), [unpack(f"supply/flux-{y}") for y in (1961, 1962)]


def references(base, folder, r):
    plan = json.loads(port.decode(folder / "plan.json", r["identity"]["plan"]))
    data = folder / "data"
    site = port.CONTROL
    verify(
        plan["protocol"] == port.identity("pilot")
        and port.manifest(data) == plan["files"]
        and r["identity"]["input"] == plan["sites"][site]
        and r["identity"]["code"] == plan["code"],
        "pilot binding",
    )
    w = store.sealed(base / "20261227-atlas-recovery" / f"station-{site}-01/physical", port.WINDOWS)[0]
    nf = base / "20261226-unified" / f"annual-{site}-01"
    ref = store.sealed(nf, NATIVE)[0]
    verify(
        all(w[k] == ref[k] for k in ("identity", "inputs", "reference", "arm", "runtime", "physics", "site"))
        and ref["identity"] == r["source"]
        and ref["arm"] == r["arm"] == "base"
        and ref["physics"] == plan["protocol"]["physics"]
        and ref["inputs"] == r["pins"]["input"]
        and ref["reference"] == r["pins"]["native"]
        and ref["reader_passed"]
        and ref["days"] == 730
        and ref["clock"] == [1, 35040]
        and w["control"]["bits_different"] == 0
        and w["flags"] == r["flags"]
        and w["controls"] == r["controls"],
        "mismatched station or clock",
    )
    for trial in (w, r):
        for row in trial["runs"].values():
            verify(
                [(c["kernel"], c["clock"]) for c in row["calls"][:3]]
                == [("first", 48), ("364", 17520), ("365", 35040)],
                "chunking",
            )
    native = cache.read_fields(nf / "targets.npz", ref["targets"], ref["format"])
    with np.load(io.BytesIO(port.decode(nf / "journal.npz", ref["journal"])), allow_pickle=False) as j:
        np.testing.assert_array_equal(j["clock"], np.arange(1, 35041))
        np.testing.assert_array_equal(j["stempdiag"], native["stempdiag"].reshape(-1, 11))
        extra = {k: j[s].reshape(730, 48) for k, s in (("temp_sol", "surface"), ("gpp", "gpp"))}
    index = json.loads((data / "windows/index.json").read_bytes())
    verify(index["source"] == port.WINDOWS and index["identity"] == r["source"], "wrong control")
    with np.load(data / "windows/labels/labels-1962.npz", allow_pickle=False) as z:
        windows = dict(z)
    return windows, native, extra


def differences(windows, linux, reference):
    """Locate original mixed-gate exceptions, preserving the sign and the native comparator."""
    rows = []
    for k, v in windows.items():
        if v.dtype.kind != "f":
            np.testing.assert_array_equal(v, linux[k])
            continue
        limit = 1.0e-8 + 1.0e-10 * abs(v)
        for idx in np.argwhere(abs(linux[k] - v) > limit):
            verify(v.shape[:2] == (730, 48), "unexpected non-half-hour exception")
            loc = tuple(idx)
            day, hh = map(int, idx[:2])
            rows.append(
                dict(
                    clock=day * 48 + hh + 1,
                    year=1961 + day // 365,
                    doy=day % 365 + 1,
                    step=hh + 1,
                    field=k,
                    layer=int(idx[2]) + 1 if len(idx) == 3 else None,
                    linux=float(linux[k][loc]),
                    windows=float(v[loc]),
                    full=float(reference[k][loc]) if k in reference else None,
                    difference=float(linux[k][loc] - v[loc]),
                    limit=float(limit[loc]),
                )
            )
    return sorted(rows, key=lambda x: x["clock"])


def paired(ref, trial):
    a = {k: trial[k] for k in ref}
    result = audit.fields_match(ref, a)
    result["zero_changes"] = sum(int(np.count_nonzero((ref[k] == 0) != (a[k] == 0))) for k in a)
    result["sign_changes"] = sum(int(np.count_nonzero(np.sign(ref[k]) != np.sign(a[k]))) for k in a)
    return result


def review(root):
    base = root / HOME
    home = base / "20261228-compact-grace/rebind-01"
    r, snapshots, linux, flux = read(home / "readback.tar")
    windows, native, extra = references(base, home / "payload", r)
    verify(len(linux) == len(windows) == 54 and set(native) == set(cache.TARGETS) and len(native) == 15, "wrong fields")
    np.testing.assert_array_equal(linux["clock"], 48 * np.arange(1, 731))
    full = audit.fields_match(windows, linux)
    selected = audit.fields_match(*({k: z[k] for k in native} for z in (windows, linux)))
    verify(full == r["windows"]["all_labels"] and selected == r["windows"]["targets"], "original metric drift")
    events = differences(windows, linux, {**native, **extra})
    verify(
        len(events) == full["beyond"] and sum(v["field"] in native for v in events) == selected["beyond"], "event count"
    )
    probe = match.probe_delta(home / "payload/data", linux, flux[1])
    verify(probe == r["reader"]["probe"], "29 day comparison drift")
    sums = {}
    for i, side in enumerate(flux):
        year = str(1961 + i)
        known = r["runs"]["supply"]["observed"][year]["readback"]
        reread = observe.side(side, {k: linux[k][i * 365 : (i + 1) * 365] for k in ("transpir", "clock")})
        # Expose non-identical summation on a different NumPy build. Neither result replaces the sealed value.
        sums[year] = dict(linux=known, local=reread, identical=known == reread, fsum=math.fsum(side["transpot"].flat))
    verify(
        r["site"] == port.CONTROL
        and r["job"] is None
        and r["pair"]["prefix_passed"]
        and r["windows"]["daily"]["passed"]
        and not any(v["beyond"] for v in r["windows"]["states"].values())
        and not r["windows"]["passed"]
        and selected["beyond"] == 2
        and probe["passed"]
        and r["reader"]["values"] == 901550
        and not r["control"]["bits_different"]
        and not r["runs"]["supply"]["unchanged"]["bits_different"]
        and r["last_clock"] == 35040
        and not r["training_ready"],
        "unexpected pilot outcome",
    )
    try:
        remote.ready(r)
    except ValueError as e:
        verify(str(e) == "failed pilot", "unexpected gate")
    else:
        raise ValueError("original rejection not reproduced")
    return dict(
        archive=READBACK,
        sample=REPORT,
        native=NATIVE,
        windows=port.WINDOWS,
        quotas=snapshots,
        events=events,
        potential=sums,
        original_ready=False,
        release=False,
        direct_linux=paired(native, linux),
        direct_windows=paired(native, windows),
        extras_linux=paired(extra, linux),
        extras_windows=paired(extra, windows),
        cross_platform=paired({k: windows[k] for k in native}, linux),
        main_29=probe,
        zero_with_potential_29=int(np.sum((linux["transpir"][365:394] == 0) & (flux[1]["transpot"][:29] != 0))),
        negative_clocks_29=(np.flatnonzero(flux[1]["transpot"][:29] < 0) + 17521).tolist(),
        daily_full=r["pair"]["daily"],
        daily_windows=r["windows"]["daily"],
        observation_control={
            k: {f: x[f] for f in ("values", "bits_different")}
            for k, x in (("plain_labels", r["control"]), ("labels_supply", r["runs"]["supply"]["unchanged"]))
        },
        supply=r["runs"]["supply"]["observed"],
        prefix=r["reader"]["prefix"],
        closure=r["runs"]["labels"]["blocks"]["1962"]["closure"],
        time={name: row["runtime"] for name, row in r["runs"].items()},
        elapsed={key: r[key] for key in ("load", "physical", "readback", "pair_time", "total", "peak_mib")},
        platform_all=full,
        active_changes=int(np.sum(linux["active"] != windows["active"])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    print(json.dumps(review(parser.parse_args().root), sort_keys=True, indent=2, allow_nan=False))
