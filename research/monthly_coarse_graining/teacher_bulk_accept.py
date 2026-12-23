"""D3. Audit a completed group and independently seal its split-specific indexes."""

import csv
import io

import numpy as np

from . import bridge_origin_labels
from . import compact_package as pkg
from . import teacher50_accept as pilot
from . import teacher50_run as kernel
from . import teacher50_source as weather
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_controls as controls
from . import teacher_bulk_design as design
from . import teacher_bulk_inputs as source
from . import teacher_bulk_run as production
from .delivery_capture import verify

SOURCES = tuple(dict.fromkeys((*production.SOURCES, *pilot.SOURCES, "teacher_bulk_accept")))
STAGES = {"base": "accept", "extra": "augment"}
GROUPS = {v: k for k, v in STAGES.items()}


def short_sites():
    text = design.checked_bytes(design.TABLE, design.TABLE_SHA256).decode("utf8")
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    chosen = tuple(row["site"] for row in rows if row["short_transfer"] == "1")
    verify(tuple(row["site"] for row in rows) == bulk.SITES and len(chosen) == 4, "short transfer flags")
    return chosen


def cutoffs(site):
    bulk.scope(site)
    return (*pilot.CUTOFFS, 1966) if site in short_sites() else pilot.CUTOFFS


def lineage(root, site, group, inputs, physical, arjv):
    run = source.successful(root, site, group)
    r, pin = bulk.receipt(run, group, site, production.SOURCES)
    verify(
        r["inputs"] == inputs
        and r["physical"] == physical
        and r["design"] == design.TABLE_SHA256
        and r["arjv"] == arjv
        and tuple(r["arms"]) == production.arms(site, group),
        "generation identity",
    )
    if group == "extra":
        verify(r["base_accept"] == production.base_proof(root, site, inputs), "changed base before extras")
    index = {}
    new = False
    for arm, blocks in r["arms"].items():
        verify(list(blocks) == list(map(str, store.ENDS)), "generation boundary")
        index[arm] = {}
        for key, v in blocks.items():
            if v["action"] == "published":
                new = True
            else:
                verify(not new and r["resumed"] and v["action"] == "verified", "invalid resumed prefix")
            index[arm][key] = v["report"]
    return index, pin


def read_arm(folder, site, group, arm, start, inputs, index, last, *, accepted_link=None):
    """Block headers bind code, inputs, arm, parameters and predecessor digest."""
    if accepted_link is None:
        link = production.binding(site, group, arm, inputs, start["params"])
    else:
        link = accepted_link
        verify(
            arm in production.arms(site, group)
            and (link["site"], link["group"], link["arm"], link["inputs"], link["contract"], link["design"])
            == (site, group, arm, inputs, bulk.contract(), design.TABLE_SHA256)
            and tuple(link["axes"]) == bulk.AXES,
            "accepted arm identity",
        )
        np.testing.assert_array_equal(link["params"], start["params"] * np.asarray(link["scales"]))
    verify(last in store.ENDS and list(index) == [str(y) for y in store.ENDS if y <= last], "index cutoff or gap")
    previous, state, day1, parts = inputs, start["column"], None, []
    control = None
    for key, expected in index.items():
        path = folder / arm / key
        meta = kernel.header(link, int(key), previous)
        previous, fields, new, one = kernel.read_block(path, meta, expected=expected)
        record, _ = store.sealed(path, expected)
        verify(kernel.check_block(fields, state, new, one, start["seed"], meta) == record["checks"], "checkpoint audit")
        if one is not None:
            day1, control = one, record["control"]
            verify(control["fields"] == 78 and control["max_abs"] <= 1e-8, "first day with and without labels")
        parts.append(fields)
        state = new
    combined = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    clock = np.arange(1, (last - 1960) * 365 + 1) * 48
    audit = bridge_origin_labels.audit(combined, clock, start["column"], day1, state, start["seed"])
    return combined, link, audit, control


def short_inputs(folder, output, digest):
    """Publish only 1966 from the second weather block for the four short sites."""
    r, _ = store.sealed(folder, digest)
    result = {}
    for key in ("half", "raw"):
        data = pkg.read_npz(folder / f"{key}-1970.npz", r["blocks"]["1970"][key])
        first = {k: v if k in weather.STATIC else v[:365] for k, v in data.items()}
        result[key] = store.saved(output / f"{key}-1966.npz", first)
    return result


def readback(args, report):
    root, site, group = args.root, args.site, GROUPS[args.stage]
    requested = production.arms(site, group)
    directory = production.archive(root, site, group)
    folder = source.inputs(root, site)
    start, days, raw, inputs = source.load(folder, site, with_raw=True)
    verify(len(days.end_clock) == 18250 and int(days.end_clock[-1]) == 876000, "50 years")
    verify(all(x.shape == (18250, 4) for x in raw.values()), "original weather")
    del days, raw
    verify(
        {p.name for p in directory.iterdir()} == set(requested)
        and all(kernel.prefix(directory / arm) == store.ENDS for arm in requested),
        "incomplete archive",
    )
    control, physical = controls.read(root, site, inputs)
    arjv = float(start["site"].arjv)
    index, attempt = lineage(root, site, group, inputs, physical, arjv)
    report.update(
        group=group,
        design=design.TABLE_SHA256,
        inputs=inputs,
        arjv=arjv,
        physical=physical,
        attempt=attempt,
        arms={},
        indexes={},
    )
    if group == "base":
        ref = pkg.read_npz(source.successful(root, site, "physical") / "daily.npz", control["files"]["daily"])
        verify(len(ref) == 33, "physical control fields")
        report.update(
            native=control["native"], native_max_abs=control["ten"]["max_abs"], native_fields=control["end"]["fields"]
        )
    else:
        report["base_accept"] = production.base_proof(root, site, inputs)
    short = 1966 in cutoffs(site)
    if short:
        output = args.output / "train-1966"
        output.mkdir()
        short_weather = short_inputs(folder, output, inputs)
    for arm in requested:
        report["active"] = dict(arm=arm)
        fields, link, checks, first = read_arm(directory, site, group, arm, start, inputs, index[arm], 2010)
        entry = report["arms"][arm] = dict(blocks=index[arm], link=link, fields=len(fields), first=first, audit=checks)
        if arm == "base":
            entry["daily"] = pilot.compare(fields, ref, 18250)
        if short:
            year = {k: v[store.DAYS : store.DAYS + 365] for k, v in fields.items()}
            entry["short"] = store.saved(output / f"{arm}-1966.npz", year)
        print(site, arm, len(fields), checks["last_clock"], checks["closure"], flush=True)
        del fields, report["active"]
    for last in cutoffs(site):
        path = args.output / f"train-{last}"
        if last != 1966:
            path.mkdir()
        blocks = {arm: {k: v for k, v in items.items() if int(k) <= last} for arm, items in index.items()}
        record = dict(
            contract=bulk.contract(),
            design=design.TABLE_SHA256,
            site=site,
            group=group,
            inputs=inputs,
            begin=1961,
            last=last,
            last_clock=(last - 1960) * 17520,
            blocks=blocks,
        )
        if last == 1966:
            record["year"] = short_weather
            for arm in requested:
                blocks[arm]["1966"] = report["arms"][arm]["short"]
        report["indexes"][str(last)] = store.seal(path, record)


if __name__ == "__main__":
    args = bulk.arguments(__doc__, list(GROUPS)).parse_args()
    production.arms(args.site, GROUPS[args.stage])
    bulk.job(args, SOURCES, readback)
