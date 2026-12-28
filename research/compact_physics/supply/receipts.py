"""Inventory only. Read hashes and headers, never materialize 50-year arrays or decode restart pickles."""

import io
import json

import numpy as np

from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from ..readiness import inventory, registry
from . import portable as port
from . import protocol


def daily_header(buf):
    f = io.BytesIO(buf)
    verify(np.lib.format.read_magic(f) == (1, 0), "unexpected npy version")
    shape, order, dtype = np.lib.format.read_array_header_1_0(f)
    verify(
        shape == (365, 10) and not order and dtype == np.dtype("<f8") and f.tell() + 365 * 10 * 8 == len(buf),
        "not a complete daily ledger",
    )


def inspect(root, s, row, files):
    parent = root / row["input_source"]
    expected = protocol.PROVIDER if s in protocol.EIGHT else port.source.HOME.name
    verify(parent == root / port.source.HOME.parent / expected / "sites" / s / "input-01", "wrong source")
    paths = {}

    def check(path, pin=None):
        verify(path.is_file() and not path.is_symlink() and path not in paths, "wrong file")
        b = path.read_bytes()
        digest = sha(b)
        verify(pin is None or digest == pin, "changed " + str(path))
        paths[path] = dict(site=s, path=path.relative_to(root).as_posix(), bytes=len(b), sha256=digest)
        return b

    def receipt(k, pin):
        home = parent.parent / (k + "-01")
        verify(
            not (home / "failure.json").exists() and json.loads(check(home / "complete.json")) == dict(report=pin),
            "failed or changed receipt",
        )
        r = json.loads(check(home / "run.json", pin))
        verify(
            r["site"] == s
            and r["stage"] == k
            and r["njsc"] == int(row["usda"])
            and r["physics"] == port.source.PHYSICS,
            "wrong record",
        )
        return r

    w = receipt("input", row["input_report"])
    verify(w["initial"] == row["initial"] and w["paper"]["deck"] == row["deck"], "changed origin")
    check(parent / "initial.npz", w["initial"])
    check(parent / "used_run.def", w["paper"]["deck"])
    for end in store.ENDS:
        check(parent / f"half-{end}.npz", w["blocks"][str(end)]["half"])
    origin = sum(p["bytes"] for p in paths.values())
    years = 0
    if s in protocol.EIGHT:
        ref = receipt("native", row["full_report"])
        old = receipt("pairs", row["old_pair"])
        verify(
            old["inputs"] == row["input_report"]
            and old["native"] == row["full_report"]
            and old["full"]
            and old["through"] == 2010
            and w["paper"] == ref["paper"],
            "incorrect pair origin",
        )
        historical = receipt("physical", old["physical"])
        check(parent.parent / "physical-01/daily.npz", historical["files"]["daily"])
        prev = "-"
        for i, y in enumerate(store.YEARS):
            folder = parent.parent / "native-01" / str(y)
            link = json.loads(check(folder / "link.json"))
            pin = ref["years"][str(y)]
            verify(link["year"] == y and link["previous"] == prev and link["annual"] == pin, "broken reference chain")
            prev = pin
            yr = json.loads(check(folder / "year.json", pin))
            verify(
                yr["site"] == s
                and yr["year"] == y
                and yr["njsc"] == w["njsc"]
                and yr["initial_clock"] == i * 17520
                and yr["last_clock"] == (i + 1) * 17520
                and yr["arjv"] == w["paper"]["arjv"]
                and yr["parameters"] == w["paper"]["parameter_readback"]
                and yr["before"] == yr["after"] == w["effective"]
                and yr["deck_sha256"] == w["paper"]["deck"]
                and yr["fields"] == list(hybrid_run.FIELDS)
                and [b["days"] for b in yr["calls"]] == [28] * 13
                and all(yr[k] == w["years"][i][k] for k in ("co2", "forcing_sha256", "first_forcing")),
                "annual driver or effective parameters changed",
            )
            check(folder / "used_run.def", yr["deck_sha256"])
            daily_header(check(folder / "days.npy", yr["daily"]))
            check(folder / "day1.pkl", yr["first_sha"])
            check(folder / "final.pkl", yr["final"])
            if not i:
                check(folder / "step1.pkl", yr["cold"]["first_half_hour_sha"])
            years += 1
    files.extend(paths.values())
    return dict(
        site=s,
        advice=row["advice"],
        years=years,
        half_files=10,
        origin_bytes=origin,
        files=len(paths),
        bytes=sum(p["bytes"] for p in paths.values()),
        annual_packets=2 * years + int(years > 0),
        native=row["full_report"],
        new_pair="not_run",
        ready_for_training=0,
    )


def run(args, r):
    db, _ = protocol.prepare(args, r)
    home = args.output.parent / "sample-01"
    sample = store.sealed(home, port.SAMPLE)[0]
    table = registry.unique(registry.table((home / "fourteen.tsv").read_bytes(), port.TABLE))
    verify(set(table) == set(protocol.STATIONS) and sample["sample"]["sha"] == port.TABLE, "panel identity")
    files = []
    rows = [inspect(args.root, s, table[s], files) for s in protocol.STATIONS]
    verify(sum(x["years"] for x in rows) == 400 and len(set(x["path"] for x in files)) == len(files), "coverage")
    r.update(
        panel=port.TABLE,
        inputs=inventory.write(args.output / "assets.tsv", files),
        overview=inventory.write(args.output / "stations.tsv", rows),
        byte_count=sum(x["bytes"] for x in files),
        years=400,
        days_files=400,
        raw_arrays_loaded=0,
        restarts_decoded=0,
        simulation=False,
        paired=0,
    )
    protocol.finish(db)
    print("hashes only", r["inputs"]["count"], r["byte_count"])


if __name__ == "__main__":
    experiment.execute(run)
