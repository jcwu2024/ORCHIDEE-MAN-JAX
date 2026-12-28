"""Authenticate the independent physical transactions directly from single-role transport tar files."""

import io
import json
import re
import zipfile
from contextlib import contextmanager

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import resume
from . import baseline, dispatch, drivers
from . import inventory as inv
from .recovery import ORIGINAL, PRIOR

META = re.compile(r"(\d+)-(train|dev|test)-(\d+)\.tar")
REQUIRED = {"evidence.zip", "start.json", "terminal.json", "events.log"}


def transported(batch, path):
    verify(path == path.resolve() and path.parent == batch / "seals", "transport directory")
    record = json.loads((batch / "site" / ("get-" + path.stem + ".log")).read_bytes())
    verify(
        record["File"] == path.name and path.stat().st_size == record["Bytes"] and META.fullmatch(path.name), "manifest"
    )
    import hashlib

    with path.open("rb") as f:
        verify(hashlib.file_digest(f, "sha256").hexdigest() == record["SHA256"], "transport pin")
    return record


def fixed(batch, job, gate):
    prior = job == ORIGINAL
    path = batch / "review" / ("gate-01.json" if prior else "gate-02.json")
    proof = json.loads(inv.pinned(path, PRIOR if prior else gate))
    b = proof["binding"]
    verify(
        b["candidate"] == inv.RC
        and b["plan"] == inv.PLAN
        and b["screen"] == inv.SCREEN
        and b["physics"] == "6219279e75803ed1d36847771e56e18689a55001"
        and not (b["training"] or b["release"] or proof["teacher"])
        and b["runtime"]["runtime"]["x64"]
        and b["runtime"]["runtime"]["backend"] == "cpu",
        "execution identity",
    )
    return proof


def contents(t, role):
    parts = {}
    for k in t:
        x = k.name.split("/")
        verify(
            k.isfile()
            and len(x) == 3
            and x[0] == role
            and re.fullmatch(r"\d{3}\.0-\d{3}\.0", x[1])
            and x[2] in REQUIRED
            and k.size <= 64000000,
            "unexpected member",
        )
        members = parts.setdefault(x[1], {})
        verify(x[2] not in members, "duplicate archive entry")
        members[x[2]] = k
    verify(
        parts and all(REQUIRED - {"terminal.json"} <= v.keys() for v in parts.values()), "empty or incomplete archive"
    )
    return parts


def check_archive(z, rec, row):
    r = json.loads(z.read("run.json"))
    pin = r["retained"]
    verify(
        len(z.namelist()) == len(pin) + 1 and set(z.namelist()) == {"run.json", *pin} and r["n"] == 50,
        "evidence inventory",
    )
    for key, value in pin.items():
        verify(sha(z.read(key)) == value, "member digest " + key)
    for k in ("identity", "site", "n", "launch", "stage", "status", "stop", "error"):
        verify(rec.get(k) == r.get(k), "terminal " + k)
    verify(
        not r["release"]
        and not r["training"]
        and not r["assimilation"]
        and r["candidate"] == inv.RC
        and r["isolation"] == row["isolation"]
        and r["paper"] == row["paper"]
        and r["arm"] == "base",
        "research scope",
    )
    if r["status"] == "completed":
        files = r["runs"]["plain"]["files"]
        verify(
            len(files) == 103
            and pin == {**{"plain/" + k + ".npz": v for k, v in files.items()}, **r["extra"]}
            and len(pin) == 105
            and r["last_clock"] == 876000
            and r["first_clock"] == 1
            and r["date0"] == 715765
            and len(r["years"]) == 50
            and not r["forcing_events"]
            and r["signed"]["passed"],
            "physical inventory",
        )
        initial = baseline.array(z.read("initial.npz"))
        verify(
            drivers.arrays_sha(initial) == r["initial"] and len(initial) == 136 and int(initial["column.clock"]) == 0,
            "cold",
        )
        np.testing.assert_array_equal(initial["params"], row["paper"]["parameter_readback"])
        np.testing.assert_array_equal(initial["column.plant.carbon"], 0.0)
    return r


@contextmanager
def read(t, parts, job, proof, row):
    binding = proof["binding"]
    s = row["site"]
    verify(not row["reuse"] and (job == ORIGINAL or s in proof["queue"]), "duplicate old transaction")
    expected = dispatch.identity(binding, row, 50)
    start = json.loads(t.extractfile(parts["start.json"]).read())
    verify(
        start["identity"] == expected
        and start["launch"]["job"] == job
        and binding["code"] in start["launch"]["command"]
        and binding["script"] in start["launch"]["command"],
        "start",
    )
    raw = t.extractfile(parts["evidence.zip"]).read()
    if set(parts) == REQUIRED:
        rec = json.loads(t.extractfile(parts["terminal.json"]).read())
        verify(
            rec["identity"] == expected
            and rec["launch"] == start["launch"]
            and rec["site"] == s
            and rec["pin"] == sha(raw)
            and rec["size"] == len(raw),
            "station marker",
        )
    else:
        verify(set(parts) == REQUIRED - {"terminal.json"} and job == ORIGINAL, "missing terminal")
        with zipfile.ZipFile(io.BytesIO(raw)) as f:
            loose = json.loads(f.read("run.json"))
        verify(loose["identity"] == expected and loose["launch"] == start["launch"], "detached origin")
        rec = dict(
            **{k: loose.get(k) for k in ("identity", "site", "n", "launch", "stage", "status", "stop", "error")},
            pin=sha(raw),
            size=len(raw),
            elapsed=loose["compute"],
            peak_mib=loose["peak_mib"],
            detached=True,
        )
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        r = check_archive(z, rec, row)
        yield rec, r, z


def timing(r, rec):
    runs = r.get("runs", {})
    return dict(
        launch=r["launch"]["host"],
        rank=r["launch"]["rank"],
        peak=rec["peak_mib"],
        time=rec["elapsed"],
        prepare=r.get("preparation"),
        detached=rec.get("detached", False),
        calls={k: len(v["calls"]) for k, v in runs.items()},
        execute={k: {name: sum(c[name] for c in v["calls"]) for name in ("cpu_s", "wall_s")} for k, v in runs.items()},
        compile={
            k: {
                name: sum(d[step][name] for d in v["builds"].values() for step in ("compile", "lower"))
                for name in ("cpu_s", "wall_s")
            }
            for k, v in runs.items()
        },
    )


def validate_case(plan, r):
    verify(
        r["template_index"] == drivers.TEMPLATES
        and r["njsc"] == plan["sites"][r["site"]]["njsc"]
        and len(r["years"]) == 50
        and r["date0"] == 715765
        and len(r["templates"]) == 3,
        "binding",
    )
    for i, y in enumerate(r["years"]):
        name = f"data/forcing/cruncep_twodeg_{i + 1961}.nc"
        verify(
            (y["year"], y["first"], y["last"], y["days"]) == (i + 1961, 1 + 17520 * i, 17520 * (i + 1), 365)
            and len(y["raw_hash"]) == len(y["half_hash"]) == 64
            and y["forcing_sha256"] == plan["files"][name]["sha256"],
            "forcing coverage",
        )
    return sha(resume.dump(r["years"]))
