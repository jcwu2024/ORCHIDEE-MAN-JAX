"""Content-addressed per-site archives with complete failure and restart records."""

import io
import json
import tempfile
import time
import traceback
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..renewal import campaign, judge, records
from ..source_water import ledger
from . import core, windows
from .inputs import TR


@contextmanager
def bundle(path, code, key, role, *, expected=None):
    """Validate from a single zip. No pickle, filesystem extraction or executable member."""
    verify(path.resolve(strict=True) == path and path.name == "column.zip", "unexpected site path")
    raw = path.read_bytes()
    digest = sha(raw)
    if expected is not None:
        verify(digest == expected, "archive digest")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        token = archive.read("receipt").decode("ascii").strip()
        body = archive.read("run.json")
        verify(sha(body) == token, "site pin")
        log = json.loads(body)
        verify(
            log["key"] == key
            and log["code"] == code
            and log["role"] == role
            and log["mode"] == "source"
            and not log["release"]
            and not log["teacher"]
            and not log["gradient"]
            and not log["assimilation"],
            "physical site identity",
        )
        names = {"run.json", "receipt"} | {k + ".npz" for k in log["files"]}
        verify(len(names) == len(archive.namelist()) and names == set(archive.namelist()), "site contents")

        def read(name):
            pin = log["files"][name]
            payload = archive.read(name + ".npz")
            verify(len(payload) == pin["bytes"] and sha(payload) == pin["sha"], "inner file " + name)
            with np.load(io.BytesIO(payload), allow_pickle=False) as z:
                fields = dict(z)
            verify(
                records.tree_signature(fields) == pin["arrays"] and len(fields) == pin["fields"],
                "changed values " + name,
            )
            return fields

        yield log, read, digest


def inspect(log, read, *, pilot=False):
    years = log.get("through", 1960) - 1960
    n = 365 * years
    done = log["status"] in ("complete", "probe")
    if done:
        verify(
            n == (730 if pilot else 18250)
            and "exit" not in log
            and log["validated_days"] == n
            and log["closure"]["last_clock"] == n * 48,
            "duration",
        )
    if not years or log["status"] == "error":
        for k in log["files"]:
            read(k)
        verify(not done, "missing trajectory")
        return
    history = read("history")
    dec, jan = read("dec"), read("jan")
    verify(
        history["days"].shape == (n, 10) and history["bits"].shape == (n, 48) and len(dec) == len(jan) == 70,
        "full numeric trajectory",
    )
    np.testing.assert_array_equal(history["clock"], 48 * np.arange(1, n + 1))
    np.testing.assert_array_equal(dec["column.clock"], np.arange(1, years + 1) * 17520)
    np.testing.assert_array_equal(jan["column.clock"], np.arange(years) * 17520 + 48)
    np.testing.assert_array_equal(dec["column.plant.carbon"], history["carbon"][364::365])
    np.testing.assert_array_equal(jan["column.plant.carbon"], history["carbon"][::365])
    audit = hybrid_run.audit(history["days"], 0.0)
    verify(
        audit["endpoint"] == log["closure"]["endpoint"] and history["uptake_error"].max() < 1e-12,
        "daily carbon or uptake",
    )
    water = read("water")
    vote = ledger.describe_all(water, history["bits"])
    verify(
        vote["warnings"] == log["audit"]["warnings"] == len(log["water_events"])
        and vote["first"] == log["audit"]["first"]
        and vote["strict"] == log["audit"]["strict"],
        "strict votes",
    )
    if done:
        verify(log["strict_water"] == vote["strict"] and "1961" in log["restarts"], "strict report")
        if not pilot:
            verify({"1990", "1995", "2009"} <= log["restarts"].keys(), "missing original year controls")
    if vote["warnings"]:
        ev = read("events")
        np.testing.assert_array_equal(ev["clock"], [x["k"] for x in log["water_events"]])
        np.testing.assert_array_equal(ev["clock"], 1 + np.flatnonzero(ledger.warnings(water, history["bits"])))
    judge.checkpoint_audit(log, jan, dec, read("first"), read)
    for k in log["files"]:
        if k not in {"history", "dec", "jan", "first", "water", "events"} and not k.startswith("cut-"):
            read(k)
    if pilot:
        windows.validate(log, read)


def pack(src, home, log):
    token = records.seal(src, log)
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w", compression=zipfile.ZIP_STORED) as f:
        for name in ["receipt", "run.json"] + [k + ".npz" for k in sorted(log["files"])]:
            path = src / name
            verify(path.resolve(strict=True) == path, "aliased archive input")
            f.write(
                path, arcname=name, compress_type=zipfile.ZIP_DEFLATED if name == "run.json" else zipfile.ZIP_STORED
            )
    digest = records.write(home / "column.zip", body.getvalue())
    return dict(
        key=log["key"],
        code=log["code"],
        role=log["role"],
        rank=log["rank"],
        status=log["status"],
        through=log.get("through"),
        receipt=token,
        archive=digest,
        bytes=body.tell(),
        wall_s=log["wall_s"],
        cpu_s=log["cpu_s"],
        rss=log["rss_kib"],
        strict=log.get("strict_water"),
        warnings=log.get("audit", {}).get("warnings"),
        observation=log.get("window_error") is None,
    )


def attempt(home, key, role, context, assets, years, deadline, *, observe=False):
    """A station failure stays local. Nothing from an earlier arm enters this cold state."""
    start = time.monotonic()
    cpu = time.process_time()
    log = dict(
        context,
        key=key,
        role=role,
        status="error",
        teacher=False,
        gradient=False,
        assimilation=False,
        mode="source",
        release=False,
        input={},
        requested_years=years,
    )
    pilot = years == 2
    verify(not observe or (pilot and role == "train" and key in windows.CUTS), "window domain")
    print("begin", key, int(time.time()), campaign.room(), flush=True)
    with tempfile.TemporaryDirectory(dir=home, prefix="run-") as tmp:
        src = Path(tmp)
        try:
            with tempfile.TemporaryDirectory(dir=src) as scratch:
                model, days = assets.bind(key, Path(scratch), log["input"], years)
            with zipfile.ZipFile(TR / "decks.zip") as z:
                deck = z.read(key + ".def")
            verify(log["input"]["role"] == role and log["input"]["site"] == key, "isolation")
            log["prepared_s"] = time.monotonic() - start
            print("bound", key, log["prepared_s"], flush=True)
            core.simulate(src, model, days, deck, log["input"], mode="source", label=key, deadline=deadline, report=log)
            log.update(forward_s=time.monotonic() - start, cpu_forward_s=time.process_time() - cpu)
            if observe and log["status"] == "probe":
                try:
                    for clock in windows.CUTS[key]:
                        windows.cut_control(src, log, model, days, clock, deck)
                    windows.validate(log, lambda k: records.load(src, log, k))
                except Exception:
                    log["window_error"] = traceback.format_exc()
                    print("window_error", key, log["window_error"], flush=True)
        except Exception:
            log.update(error=traceback.format_exc(), status="error")
            print("isolated", key, log["error"], flush=True)
        log.setdefault("files", {})
        log.update(wall_s=time.monotonic() - start, cpu_s=time.process_time() - cpu, rss_kib=campaign.usage())
        row = pack(src, home, log)
        with bundle(home / "column.zip", log["code"], key, role, expected=row["archive"]) as (restored, read, _):
            verify(records.encode(restored) == records.encode(log), "archive metadata")
            for k in restored["files"]:
                read(k)
        row.update(sealed_s=time.monotonic() - start, cpu_sealed_s=time.process_time() - cpu)
        records.write(home / "seal.json", records.encode(row))
    print("seal", key, log["status"], log.get("through"), int(row["sealed_s"]), row["archive"], flush=True)
    return row
