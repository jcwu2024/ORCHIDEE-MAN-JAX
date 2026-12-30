"""One diagnostic year, never a replacement year in an autonomous result."""

import io
import json
import os
import platform
import re
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

from jax_orchidee.driver import orchestration as driver
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining.delivery_capture import digest_state, sha, verify

from ..renewal import records
from ..supply import quota, remote
from ..winter import chain
from . import differential, inlets
from .inputs import OUTPUT, TAG, TRANSFER, WORK, PaperAssets

CONTROL = "231.0-115.0"
PACKAGE = "f7456ed04f11a3621529525c5169bafec0ca35a120b7872276a7addcbd4557d6"
COMPACT = "1bcbeb491fac5dcd8387f7afe03610e8d8b361dca1fa38aef8464e1aae9f52bb"
PREV = "6941f1dacbb8577b91aa8f5558861196d293fc228b47457ecd6783b7a06bfefb"
WANTED = (
    2,
    24,
    289,
    290,
    291,
    292,
    293,
    294,
    295,
    296,
    297,
    298,
    299,
    300,
    301,
    306,
    312,
    325,
    326,
    331,
    332,
    337,
    344,
    352,
)
OLD = OUTPUT.parent / "compact-renew-7ad17f81" / "panel-01/train" / CONTROL


def validate_weather(before, after, actual):
    verify(
        actual["site"] == CONTROL
        and actual["role"] == "train"
        and actual["njsc"] == 1
        and actual["effective"] == actual["executed"]
        and actual["date0"] == 715765,
        "configuration",
    )
    for i, h in enumerate((before, after)):
        w = actual["weather"][i]
        verify(
            h["site"] == CONTROL
            and h["year"] == w["year"] == 1961 + i
            and h["before"] == h["after"] == actual["effective"]
            and h["njsc"] == actual["njsc"]
            and h["parameters"] == actual["parameters"]
            and h["arjv"] == actual["arjv"]
            and h["deck_sha256"] == actual["deck"]
            and h["forcing_sha256"] == w["original_sha"]
            and h["co2"] == w["co2"]
            and h["first_forcing"] == w["first_forcing"]
            and h["initial_clock"] == 17520 * i
            and h["last_clock"] == 17520 * (i + 1),
            "different native configuration or clock",
        )
    verify(after["initial"] == before["endpoint"]["biomass"], "previous live")


def native_previous(src, work):
    file = TRANSFER / "native231.zip"
    verify(file.resolve(strict=True) == file and file.stat().st_size < 2**20, "native archive")
    raw = file.read_bytes()
    verify(sha(raw) == PACKAGE, "unrecognized source")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        a, b = (json.loads(z.read(f"{y}/year.json")) for y in (1961, 1962))
        validate_weather(a, b, src)
        buf = z.read("1962/days.npy")
        verify(sha(buf) == b["daily"], "native table")
        days = np.load(io.BytesIO(buf), allow_pickle=False)
        verify(days.shape == (365, 10) and np.isfinite(days).all(), "native rows")
        # This is a trusted object from a fixed Linux run, never a user-supplied checkpoint.
        verify(
            a["final"] == "ebaa465a463c34e7c2f2aac70f3875dfeab14747386e7d3fd0579357055eb488"
            and records.write(work / "final.pkl", z.read("1961/final.pkl")) == a["final"],
            "native predecessor",
        )
    prior = pairs.checkpoint(work, "final", a["final"], 17520, 17519, 1)
    verify(
        digest_state(prior) == a["final_state"] == chain.packet_key(prior, 1961, 365)
        and not driver.driver_year_handoff_state_gaps(prior),
        "December restart",
    )
    return prior, days, b["final_state"]


def prior_compact(src):
    doc = records.data(OLD / "run.json", COMPACT)
    previous = doc["input"]
    verify(
        doc["status"] == "complete"
        and doc["through"] == 2010
        and doc["key"] == CONTROL
        and doc["files"]["cut-1961"]["sha"] == PREV,
        "compact December",
    )
    for name, value in src.items():
        want = previous[name]
        if name == "weather":
            want = want[:2]
        verify(value == want, "unmatched compact " + name)
    prior = records.load(OLD, doc, "cut-1961")
    table = records.load(OLD, doc, "history")["days"][365:730]
    dec = records.load(OLD, doc, "dec")
    for k, v in prior.items():
        np.testing.assert_array_equal(v, dec[k][0])
    return prior, table, {k: v[1] for k, v in dec.items()}


def compare(home, start, days, ctx, m, work, year, wanted, native, cpt):
    selection = inlets.picked(wanted, (year - 1961) * 17520)
    m["days"] = wanted.tolist()
    m["year"] = year
    m["count"] = len(selection)
    m["sources"] = dict(
        native_end=native[2],
        native_table=sha(native[1].tobytes()),
        compact_start=records.tree_signature(cpt[0]),
        compact_end=records.tree_signature(cpt[2]),
        compact_table=sha(cpt[1].tobytes()),
    )
    print("anchors", m["key"], len(selection), m["sources"], flush=True)
    x = inlets.full(ctx, days, m, work, year, native[0], selection, wanted, native[1], native[2])
    # Save real inlets before a possible failure of the other arm or a replay.
    # Neither call depends on any of the other arm's values.
    differential.observation(home, m, year, selection, wanted, "native", x)
    y = inlets.compact(start, days, m, year, cpt[0], selection, wanted, cpt[1], cpt[2])
    differential.observation(home, m, year, selection, wanted, "compact", y)
    # Keep the directly observed values even if a local exchange or control fails.
    differential.compare(home, start, days, m, year, selection, wanted, x, y)
    m["matched"] = m["observed_compact"]["identical"] and m["observed_native"]["identical"]


def run_231(home, m):
    assets = PaperAssets()
    m.update(archive=PACKAGE, compact=COMPACT)
    with tempfile.TemporaryDirectory(dir=home) as loc:
        work = Path(loc)
        with assets.open(CONTROL, work, m["input"], 2) as (start, days, ctx):
            m["input"] = json.loads(records.encode(m["input"]))
            own = prior_compact(m["input"])
            full = native_previous(m["input"], work)
            compare(home, start, days, ctx, m, work, 1962, np.array(WANTED), full, own)


def read(home, rev, key):
    m, token = records.read(home, rev, key, "one-year-comparison")
    year = m["year"]
    verify(m["status"] == "probe" and not m["release"] and not m["teacher"], "experiment failed")
    days = np.asarray(m["days"])
    select = inlets.picked(days, (year - 1961) * 17520)
    for name in ("supply", "native", "compact", "paired-" + str(year)):
        rows = records.load(home, m, name)
        np.testing.assert_array_equal(rows["clock"], select)
        if name in ("native", "compact"):
            np.testing.assert_array_equal(rows["day"], days)
            np.testing.assert_array_equal(
                rows["forcing.gpp"],
                rows["actual.gpp"][
                    np.searchsorted(select, (days[:, None] - 1) * 48 + (year - 1961) * 17520 + np.arange(1, 49))
                ],
            )
    r = records.load(home, m, "continuous")
    np.testing.assert_array_equal(r["clock"], (year - 1961) * 17520 + np.arange(49, 17521))
    np.testing.assert_array_equal(records.load(home, m, "debit")["day"], days)
    info = dict(code=rev, key=key, year=year, receipt=token, matched=m["matched"], eligible=False)
    print("read", info, flush=True)
    records.write(home / "read.json", records.encode(info))
    return m


def execute(home, rev, key, run, *, horizon=3000, scope="one-year-comparison"):
    import resource

    start, cpu = time.monotonic(), time.process_time()
    home.mkdir()
    m = dict(
        key=key,
        scope=scope,
        code=rev,
        host=platform.node(),
        job=os.getenv("SLURM_JOB_ID"),
        input={},
        files={},
        status="error",
        release=False,
        teacher=False,
        matched=False,
    )
    try:
        m["capacity"] = quota.capture(home, horizon, paired=True)
        m["runtime"] = remote.environment()
        run(home, m)
        m["status"] = "probe"
    except Exception:
        m["error"] = traceback.format_exc()
        print(m["error"], flush=True)
        raise
    finally:
        m.update(
            wall=time.monotonic() - start,
            cpu=time.process_time() - cpu,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        print("sealed", records.seal(home, m), m["status"], m["wall"], m["rss_kib"], flush=True)


def main(mode, rev, label):
    verify(
        re.fullmatch("[0-9a-f]{40}", rev)
        and re.fullmatch("dry-231-[0-9]{2}", label)
        and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.getenv("SLURM_JOB_ID")
        and Path.cwd() == WORK.with_name(TAG + "-" + rev[:12])
        and len(os.sched_getaffinity(0)) == 1,
        "test node and provenance",
    )
    home = OUTPUT / label
    if mode == "read":
        return read(home, rev, CONTROL)
    verify(mode == "run", "action")
    execute(home, rev, CONTROL, run_231)


if __name__ == "__main__":
    main(*sys.argv[1:])
