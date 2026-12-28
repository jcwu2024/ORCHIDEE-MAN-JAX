"""Share only the public reader's immutable metadata for the 50 annual time axes.

The year-specific forcing, calendar origin, split, restart, daily and half-hour checks
still run at each station. Never share a point, initialized state, or forcing sample.
"""

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from jax_orchidee.driver import source_clock
from research.monthly_coarse_graining import archive_panel
from research.monthly_coarse_graining.delivery_capture import verify

from ..supply import resume
from . import inventory as inv


def pack(records, path):
    table = {}
    for y, record in sorted(records.items()):
        p = Path(record["path"])
        verify({**archive_panel.signature(p), "sha256": record["sha256"]} == record, "clock input")
        info = source_clock.read_forcing_clock_metadata(p)
        table[y] = dict(source=record["sha256"], path=str(p), clock=asdict(info))
    return resume.write(path, dict(plan=inv.PLAN, axes=table))


def clock_reader(records, path, pin):
    document = json.loads(inv.pinned(path, pin))
    rows = document["axes"]
    verify(
        document["plan"] == inv.PLAN and sorted(rows) == sorted(records) == list(map(str, range(1961, 2011))),
        "year axes",
    )
    lookup = {}
    for y, item in rows.items():
        r = records[y]
        filename = item["path"]
        verify(filename == r["path"] and r["sha256"] == item["source"] and filename not in lookup, "axis source")
        params = dict(item["clock"])
        params["origin_ymds"] = tuple(params["origin_ymds"])
        info = source_clock.ForcingClockMetadata(**params)
        verify(info.calendar == "noleap" and info.dt_force == 21600 and info.count == 1460, "forcing resolution")
        lookup[filename] = (r, info)

    def read(source):
        p = Path(source)
        record, info = lookup[str(p)]
        verify({**archive_panel.signature(p), "sha256": record["sha256"]} == record, "changed source")
        return info

    return patch.object(source_clock, "read_forcing_clock_metadata", read)
