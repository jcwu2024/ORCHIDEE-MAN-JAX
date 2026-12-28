"""A physical census transaction. No model predictions, targets or reference states enter the solver."""

import contextlib
import json
import os
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..supply import resume, stream
from . import drivers, scan
from . import inventory as inv

SAMPLE = "103.0-095.0"


def memory():
    if sys.platform.startswith("linux"):
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return None


def prior_control(rt, home, r, row):
    """Read the earlier 103 Linux result only after the new 730-day solve and audit."""
    path = rt / "outputs/research/compact-paired-78ae28bb1d49/sites" / SAMPLE
    folder = path / "attempt-c620cc9c21bb4c8d81da85202e8e6b87"
    verify(r["site"] == row["site"] == SAMPLE and r["n"] == 2, "pilot control only")
    old = inv.checked(folder, row["reuse"]["pin"])
    verify(
        old["site"] == SAMPLE
        and old["params"] == row["paper"]["parameter_readback"]
        and old["arjv"] == row["paper"]["arjv"],
        "different parameters",
    )
    checks = {}
    for name, pin in r["runs"]["plain"]["files"].items():
        ref = pkg.read_npz(folder / "result/plain" / (name + ".npz"), old["runs"]["plain"]["files"][name])
        if name == "daily":
            ref = {k: v[:730] for k, v in ref.items()}
        now = pkg.read_npz(home / "plain" / (name + ".npz"), pin)
        checks[name] = control.delta(ref, now)
    return dict(detail=checks, **control.summary(checks))


def inspect(archive, identity):
    """Fully verify a sealed archive before skipping. No extraction to an executable tree."""
    verify(archive.is_file() and not archive.is_symlink(), "absent result")
    with zipfile.ZipFile(archive) as z:
        r = json.loads(z.read("run.json"))
        pins = r["retained"]
        verify(set(z.namelist()) == {"run.json", *pins} and len(pins) + 1 == len(z.namelist()), "object list")
        verify(r["identity"] == identity and not r["release"] and not r["training"], "unknown identity")
        for name, pin in pins.items():
            verify(sha(z.read(name)) == pin, "bad archived file " + name)
        if r["status"] == "completed":
            n = r["n"]
            files = r["runs"]["plain"]["files"]
            verify(
                set(pins) == {"initial.npz", "derived.npz", *(f"plain/{k}.npz" for k in files)}
                and len(files) == 2 * n + 3
                and r["control"]["bits_different"] == 0
                and r["last_clock"] == 17520 * n,
                "missing physics",
            )
            verify(all(pins[f"plain/{k}.npz"] == v for k, v in files.items()), "wrong checkpoint")
    return r


def seal(folder, home, r):
    files = {}
    for stem, pin in r.get("runs", {}).get("plain", {}).get("files", {}).items():
        files["plain/" + stem + ".npz"] = pin
    files.update(r["extra"])
    r["retained"] = files
    path = home / "evidence.zip"
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as z:
        for name, pin in files.items():
            z.writestr(name, inv.pinned(home / name, pin))
        z.writestr("run.json", resume.dump(r))
    read = inspect(path, r["identity"])
    verify(read["status"] == r["status"], "receipt outcome")
    os.link(path, folder / "evidence.zip")
    return sha(path.read_bytes()), path.stat().st_size


def check(folder, identity):
    marker = folder / "terminal.json"
    verify(marker.resolve() == marker and marker.is_file(), "open transaction")
    rec = json.loads(marker.read_bytes())
    p = folder / "evidence.zip"
    verify(
        rec["identity"] == identity and p.stat().st_size == rec["size"] and sha(p.read_bytes()) == rec["pin"],
        "bad receipt",
    )
    r = inspect(p, identity)
    verify(r["status"] == rec["status"] and r["site"] == rec["site"], "changed outcome")
    return rec


def run(rt, tr, folder, identity, launch, row, records, weather, cache):
    """Only a digest-protected terminal receipt can be reused. All incomplete attempts stay isolated."""
    verify(folder.resolve() == folder and not (folder / "terminal.json").exists(), "existing attempt")
    begin = stream.timer()
    n = identity["n"]
    s = row["site"]
    resume.write(folder / "start.json", dict(identity=identity, launch=launch))
    r = dict(
        site=s,
        n=n,
        isolation=row["isolation"],
        identity=identity,
        launch=launch,
        stage="initialize",
        status="running",
        extra={},
        release=False,
        training=False,
        assimilation=False,
        arm="base",
        candidate=inv.RC,
        paper=row["paper"],
    )
    with tempfile.TemporaryDirectory(dir=folder, prefix="transaction-") as t:
        home = Path(t)
        with (folder / "events.log").open("x", buffering=1) as log, contextlib.redirect_stdout(log):
            try:
                with drivers.raw_reader(tr, cache, row, records):
                    start, days = drivers.prepare(rt, tr, row, home, r, records, weather)
                r["preparation"] = store.elapsed(begin)
                r["extra"]["initial.npz"] = store.saved(home / "initial.npz", pkg.flatten(start))
                if days is None:
                    r.update(status="forcing_excluded", stop=r["forcing_events"][0])
                else:
                    r["stage"] = "integration"
                    daily = scan.run(home, r, start, days, n)
                    r["extra"]["derived.npz"] = store.saved(home / "derived.npz", daily)
                    if n == 2:
                        r["stage"] = "pilot_control"
                        r["prior"] = prior_control(rt, home, r, row)
                    r.update(status="completed", stage="audited")
            except Exception as exc:
                traceback.print_exc(file=log)
                stop = r.get("stop") or scan.cause(r)
                status = "physical_exit" if stop else "audit_failed" if r["stage"] == "audit" else "task_error"
                r.update(status=status, stop=stop, error=dict(kind=type(exc).__name__, message=str(exc)[:1500]))
            r.update(compute=store.elapsed(begin), peak_mib=memory())
        pin, size = seal(folder, home, r)
    stop = r.get("stop")
    rec = dict(
        identity=identity,
        site=s,
        status=r["status"],
        stage=r["stage"],
        stop=stop,
        launch=launch,
        n=n,
        years={m: len(row["years"]) for m, row in r.get("runs", {}).items() if "years" in row},
        size=size,
        pin=pin,
        peak_mib=memory(),
        elapsed=store.elapsed(begin),
        error=r.get("error"),
    )
    if n == 2 and "prior" in r:
        rec["prior"] = {k: v for k, v in r["prior"].items() if k != "detail"}
    resume.write(folder / "terminal.json", rec)
    verify(check(folder, identity) == rec, "outcome recheck")
    return rec
