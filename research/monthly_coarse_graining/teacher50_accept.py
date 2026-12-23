"""D2. Independent post-production readback and split-specific training indexes."""

import json
from pathlib import Path

import numpy as np

from . import bridge_origin_teacher as origin
from . import compact_package as pkg
from . import teacher50_reference as reference
from . import teacher50_replay as replay
from . import teacher50_run as production
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import verify

D1 = "1966689f6d081883b878ecced01055d84564d4df7b27d4e68989af06d44d2a47"
SOURCES = tuple(dict.fromkeys((*reference.SOURCES, *replay.SOURCES, "teacher50_accept")))
CUTOFFS = (1995, 2000)


def lineage(attempts, site, inputs):
    """Pin each published block to the process that produced it."""
    expected = [(True, False), (False, True)] if site == store.SITES[0] else [(False, False)]
    verify(len(attempts) == len(expected), "generation attempt count")
    index, runs = {arm: {} for arm in store.ARMS}, []
    for folder, mode in zip(attempts, expected, strict=True):
        r, digest = store.receipt(folder, "generate", site, production.SOURCES)
        verify(r["inputs"] == inputs and (r["paused"], r["resumed"]) == mode, "production origin or resume mode")
        runs.append(digest)
        expected_arms = ("base",) if mode[0] else store.ARMS
        verify(tuple(r["arms"]) == expected_arms, "incomplete attempt")
        for arm, blocks in r["arms"].items():
            ends = store.ENDS[:2] if mode[0] else store.ENDS
            verify(list(blocks) == list(map(str, ends)), "generation boundary")
            for key, item in blocks.items():
                if key in index[arm]:
                    verify(item["action"] == "verified" and item["report"] == index[arm][key], "changed after resume")
                else:
                    verify(item["action"] == "published", "unpublished record")
                    index[arm][key] = item["report"]
    return index, runs


def read_arm(folder, site, arm, start, inputs, index, last, *, accepted_link=None):
    """Read consecutive blocks only. No trajectory outside the requested index."""
    from . import bridge_origin_labels

    store.scope(site, arm)
    if accepted_link is None:
        link = production.binding(site, arm, inputs, start["params"])
    else:
        # An externally pinned acceptance already checked generator sources.
        # A different decoder must not silently relabel archives or force new physics.
        link = accepted_link
        verify(
            (link["site"], link["arm"], link["inputs"], link["contract"]) == (site, arm, inputs, store.contract())
            and tuple(link["axes"]) == production.compact_run.PARAMS,
            "accepted arm identity",
        )
        np.testing.assert_array_equal(link["params"], start["params"] * np.asarray(link["scales"]))
    verify(last in store.ENDS and list(index) == [str(y) for y in store.ENDS if y <= last], "index cutoff or gap")
    previous, state, day1, parts = inputs, start["column"], None, []
    control = None
    for key, expected in index.items():
        path = folder / arm / key
        meta = production.header(link, int(key), previous)
        previous, fields, new, one = production.read_block(path, meta, expected=expected)
        record, _ = store.sealed(path, expected)
        verify(
            production.check_block(fields, state, new, one, start["seed"], meta) == record["checks"], "checkpoint audit"
        )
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


def d1(root, site):
    path = Path(__file__).with_name("BRIDGE_ORIGIN_MANIFEST.json")
    digest = json.loads(origin.verified(path, D1))["teachers"][site]["train"]
    folder = root / origin.OUT / site[:3] / "train01"
    record, _ = store.sealed(folder, digest)
    verify(
        record["site"] == site
        and record["kind"] == "train"
        and record["last_clock"] == origin.CUTOFF
        and record["protocol"] == origin.PROTOCOL
        and record["inputs"] == origin.locked(site)["inputs"]
        and record["physics"] == store.native.PHYSICS,
        "D1 teacher",
    )
    return folder, record, digest


def compare(labels, reference, n):
    verify(len(reference["clock"]) == n, "reference duration")
    current = {k: labels[k][:n] for k in reference}
    outcome = origin.compare(current, reference)
    if "gpp" in current:
        np.testing.assert_array_equal(current["gpp"] == 0, reference["gpp"] == 0)
    return dict(outcome, days=n, zero_mismatches=0)


def baseline(args, report, index):
    site = args.site
    if site == store.SITES[0]:
        check, report["comparison"] = store.receipt(args.comparison, "replay", site, replay.SOURCES)
        verify(
            check["inputs"] == report["inputs"]
            and check["bitwise"]
            and check["columns"] == 11
            and {k: v["report"] for k, v in check["blocks"].items()} == index["base"],
            "uninterrupted replay",
        )
        report.update(replayed_elements=check["elements"], reference=origin.locked(site)["physical50"])
        return origin.physical(args.root, site)
    check, report["comparison"] = store.receipt(args.comparison, "physical", site, reference.SOURCES)
    verify(
        check["inputs"] == report["inputs"] and check["ten"]["passed"] and check["end"]["beyond"] == 0,
        "281 reference gate",
    )
    report.update(native=check["native"], native_max_abs=check["ten"]["max_abs"], native_fields=check["end"]["fields"])
    return pkg.read_npz(args.comparison / "daily.npz", check["files"]["daily"])


def readback(args, report):
    site = args.site
    start, days, raw, inputs = source.load(args.inputs, site, with_raw=True)
    verify(len(days.end_clock) == 18250 and int(days.end_clock[-1]) == 876000, "50-year weather")
    verify(all(x.shape == (18250, 4) for x in raw.values()), "six-hour weather")
    verify(
        {f.name for f in args.archive.iterdir()} == set(store.ARMS)
        and all(production.prefix(args.archive / arm) == store.ENDS for arm in store.ARMS),
        "archive population",
    )
    del days, raw
    index, runs = lineage(args.attempts, site, inputs)
    report.update(inputs=inputs, attempts=runs, arms={}, indexes={})
    physical = baseline(args, report, index)
    verify(len(physical) == 33, "physical control fields")
    if site == store.SITES[0]:
        prior, old, report["previous"] = d1(args.root, site)
        np.testing.assert_array_equal(start["params"], old["params"])
        np.testing.assert_array_equal(start["site"].arjv, old["arjv"])
    for arm in store.ARMS:
        fields, link, checks, first = read_arm(args.archive, site, arm, start, inputs, index[arm], 2010)
        entry = report["arms"][arm] = dict(
            blocks=index[arm],
            link=link,
            parameters=link["params"],
            scales=link["scales"],
            fields=len(fields),
            first=first,
            audit=checks,
        )
        if arm == "base":
            entry["daily"] = compare(fields, physical, 18250)
        if site == store.SITES[0]:
            info = old["arms"][arm]
            verify(info["parameters"] == link["params"] and info["multipliers"] == link["scales"], "D1 arm")
            previous = pkg.read_npz(prior / f"{arm}.npz", info["sha"])
            verify(set(previous) == set(fields), "D1 labels")
            entry["prefix"] = compare(fields, previous, 9125)
            del previous
        print(site, arm, len(fields), checks["last_clock"], checks["closure"], flush=True)
        del fields
    # A training manifest contains only hashes for the declared prefix.
    for last in CUTOFFS:
        directory = args.output / f"train-{last}"
        directory.mkdir()
        blocks = {arm: {k: v for k, v in items.items() if int(k) <= last} for arm, items in index.items()}
        record = dict(
            contract=store.contract(),
            site=site,
            inputs=inputs,
            begin=1961,
            last=last,
            last_clock=(last - 1960) * 17520,
            blocks=blocks,
        )
        report["indexes"][str(last)] = store.seal(directory, record)


if __name__ == "__main__":
    parser = store.new_parser(__doc__)
    for key in ("inputs", "archive", "comparison"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--attempts", type=Path, nargs="+", required=True)
    store.job(parser.parse_args(), "accept", SOURCES, readback)
