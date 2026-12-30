"""Trace 181 and 185 from two independently attested December packets.

The full trajectory journal prefix is pinned separately so that later year
completions do not change any input to these isolated comparisons. Not a
continuation or scoring path. No model receives the other model's packet.
"""

import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

from jax_orchidee.driver import orchestration as driver
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..renewal import records
from ..winter import chain
from . import annual_layout, first_clock, probe, reference
from .inputs import OUTPUT, TAG, TRANSFER, WORK, PaperAssets

LAYOUT = "166bd20b4e292fa5f0b8fd1a31271ce11477d6c9d3eb8a8e8d0d51d9a524438d"

JAN = "185.0-097.0"
DRY = "181.0-097.0"
PINS = {
    DRY: "cedf9e7763c59d7c868f06fa414813fa28cced03b817a963d73f2aa2b2041158",
    JAN: "8fdf54fd644632509ecf701f5a3014b708341023ec3145358dacaf416b790632",
}
BATCH = {
    (DRY, 1983): [2, 24, *range(35, 56), *range(74, 93)],
    (DRY, 1984): [2, 24, *range(40, 68)],
    (JAN, 1969): [2, 20, *range(30, 51)],
}
PILOT = (JAN, 1968)
SCOPE = "january-comparison"


def journal(path, site):
    verify(path.resolve(strict=True) == path, "native source alias")
    with path.open("rb") as f:
        prefix = b"".join(f.readline() for _ in range(24))
    verify(sha(prefix) == PINS[site], "native journal prefix")
    rows = [json.loads(x) for x in prefix.splitlines()]
    verify([x["year"] for x in rows] == list(range(1961, 1985)), "years")
    prior = None
    for row in rows:
        verify(
            row["prior"] == prior and len(row["digests"]) == 13 and row["final"] == row["digests"][-1], "broken journal"
        )
        prior = row["final"]
    return rows


def native_inputs(ctx, m, site, year, jan):
    base = OUTPUT / "paired-01" / site
    i = year - 1961
    rows = journal(base / "years.jsonl", site)
    a, b = rows[i - 1 : i + 1]

    def read(row):
        path = base / f"y-{row['year']}.npz"
        verify(path.resolve(strict=True) == path, "packet path")
        return pkg.read_npz(path, row["file"])

    left, right = read(a), read(b)
    verify(int(left["last.column.clock"]) == i * 17520 and int(right["first.column.clock"]) == i * 17520 + 48, "clock")
    schema = records.data(TRANSFER / "annual-layout.json", LAYOUT)
    values = annual_layout.restore(schema, base, rows, ctx, year - 1)
    prior = driver.previous_packet_from_fast_state(jax.device_put(values))
    verify(chain.packet_key(prior, year - 1, 365) == b["prior"], "restored native inlet")
    m["native_inputs"] = dict(
        prefix=PINS[site],
        prior=a["file"],
        expected=b["file"],
        previous=b["prior"],
        first=b["first"],
        layout=LAYOUT,
        dynamic_leaves=annual_layout.LEAVES,
        cold=rows[0]["first"],
        binding=prior.source_clock_runtime.binding.run_id,
    )
    print("restored", year, b["prior"], flush=True)
    return prior, right["days"], b["first" if jan else "final"]


def compact_inputs(base, source, site, year, jan):
    meta = records.data(base / "run.json", reference.PINS[site])
    old = meta["input"]
    i = year - 1961
    verify(
        meta["key"] == site
        and meta["status"] == "complete"
        and meta["through"] == 2010
        and source["role"] == "train"
        and source["site"] == site
        and source["date0"] == 715765
        and source["effective"] == source["executed"]
        and source["njsc"] == 1
        and [w["year"] for w in source["weather"]] == list(range(1961, year + 1)),
        "compact case",
    )
    for k, v in source.items():
        verify(v == (old[k][: i + 1] if k == "weather" else old[k]), "changed " + k)
    dec = records.load(base, meta, "dec")
    target = records.load(base, meta, "jan") if jan else dec
    table = records.load(base, meta, "history")["days"][i * 365 : (i + 1) * 365]
    verify(
        int(dec["column.clock"][i - 1]) == i * 17520
        and int(target["column.clock"][i]) == i * 17520 + (48 if jan else 17520),
        "compact clock",
    )
    return {k: v[i - 1] for k, v in dec.items()}, table, {k: v[i] for k, v in target.items()}


def case(home, m, year):
    key = m["key"]
    jan = (key, year) == PILOT
    assets = PaperAssets()
    m.update(compact=reference.PINS[key], native_job="17805489")
    with tempfile.TemporaryDirectory(dir=home) as loc:
        work = Path(loc)
        with assets.open(key, work, m["input"], year - 1960) as (start, days, ctx):
            m["input"] = json.loads(records.encode(m["input"]))
            own = compact_inputs(
                OUTPUT.parent / "compact-water-a341f226/nine-01/train" / key, m["input"], key, year, jan
            )
            full = native_inputs(ctx, m, key, year, jan)
            if jan:
                first_clock.compare(home, start, days, ctx, m, work, year, full, own)
            else:
                probe.compare(home, start, days, ctx, m, work, year, np.array(BATCH[key, year]), full, own)


def check_pilot(home, rev):
    log, pin = records.read(home, rev, JAN, SCOPE)
    verify(
        log["status"] == "probe"
        and not log["teacher"]
        and log["year"] == 1968
        and log["native_inputs"]["prefix"] == PINS[JAN],
        "January receipt",
    )
    for name in ("supply", "native", "compact", "paired-1968"):
        rows = records.load(home, log, name)
        np.testing.assert_array_equal(rows["clock"], 7 * 17520 + np.arange(1, 49))
    doc = dict(code=rev, pin=pin, matched=log["matched"], eligible=False, key=JAN, year=1968)
    proof = records.write(home / "read.json", records.encode(doc))
    print("pilot read", proof, doc, flush=True)
    verify(log["matched"], "non-neutral January observer")


def main(action, rev, label, key, year):
    year = int(year)
    jan = (key, year) == PILOT
    verify(
        re.fullmatch("[0-9a-f]{40}", rev)
        and Path.cwd() == WORK.with_name(TAG + "-" + rev[:12])
        and len(os.sched_getaffinity(0)) == 1
        and action in {"run", "read"},
        "launch",
    )
    if jan:
        verify(
            re.fullmatch("january-[0-9]{2}", label)
            and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
            and not os.getenv("SLURM_JOB_ID"),
            "test pilot only",
        )
    else:
        verify(
            (key, year) in BATCH
            and label == "focus-01"
            and os.getenv("SLURM_JOB_PARTITION") == "cnall"
            and os.environ["SLURM_NTASKS"] == "2"
            and int(os.environ["SLURM_PROCID"]) == int(key == JAN),
            "focus only",
        )
    root = OUTPUT / label
    verify(root.resolve(strict=True) == root, "experiment path")
    home = root / f"{key}-{year}"
    if action == "run":
        probe.execute(
            home,
            rev,
            key,
            lambda h, m: case(h, m, year),
            horizon=2400 if jan else 5550,
            scope=SCOPE if jan else "one-year-comparison",
        )
    elif jan:
        check_pilot(home, rev)
    else:
        m = probe.read(home, rev, key)
        verify(m["year"] == year and m["native_inputs"]["prefix"] == PINS[key] and m["matched"], "non-neutral observer")


if __name__ == "__main__":
    main(*sys.argv[1:])
