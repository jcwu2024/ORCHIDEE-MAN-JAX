"""D3 sealed training data. No forecast-year arrays enter a training example."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import bridge_origin_data, daily_fit, daily_labels
from . import compact_package as pkg
from . import teacher50_data as pilot
from . import teacher50_source as weather
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_accept as accept
from . import teacher_bulk_design as design
from . import teacher_bulk_inputs as source
from . import teacher_bulk_run as production
from .delivery_capture import verify

SOURCES = tuple(dict.fromkeys((*accept.SOURCES, *pilot.SOURCES, "teacher_bulk_data")))
READERS = {"base": "reader", "extra": "extended"}
GROUPS = {v: k for k, v in READERS.items()}


def horizon(site):
    bulk.scope(site)
    return 1966 if site in accept.short_sites() else pilot.DEFAULT


def check_index(index, site, group, last):
    verify(type(last) is int and last in accept.cutoffs(site), "unknown training cutoff")
    keys = {"contract", "design", "site", "group", "inputs", "begin", "last", "last_clock", "blocks"}
    if last == 1966:
        keys.add("year")
    verify(set(index) == keys, "training index schema")
    verify(
        index["contract"] == bulk.contract()
        and index["design"] == design.TABLE_SHA256
        and (index["site"], index["group"], index["begin"], index["last"], index["last_clock"])
        == (site, group, 1961, last, (last - 1960) * 17520),
        "training index identity",
    )
    verify(tuple(index["blocks"]) == production.arms(site, group), "unregistered training arm")
    ends = [str(end) for end in store.ENDS if end <= last]
    digests = [index["inputs"]]
    if last == 1966:
        verify(set(index["year"]) == {"half", "raw"}, "sixth year weather")
        ends.append("1966")
        digests.extend(index["year"].values())
    for blocks in index["blocks"].values():
        verify(list(blocks) == ends, "missing or future training block")
        digests.extend(blocks.values())
    verify(
        all(isinstance(s, str) and len(s) == 64 and set(s) <= set("0123456789abcdef") for s in digests)
        and len(set(digests)) == len(digests),
        "missing, duplicate or malformed digest",
    )


def pinned_inputs(folder, window, index, with_raw):
    """Only an externally accepted weather version and its permitted years."""
    record, pin = store.sealed(folder, index["inputs"])
    required = store.contract() if index["site"] in store.SITES else bulk.contract()
    verify(
        record["contract"] == required
        and record["site"] == record["paper"]["site"] == index["site"]
        and record["stage"] == "input"
        and record["initial_clock"] == 0,
        "input identity",
    )
    start = pkg.rebuild(pkg.read_npz(folder / "initial.npz", record["initial"]))
    verify(int(start["column"].clock) == 0 and not np.any(start["column"].plant.carbon), "empty start")
    np.testing.assert_array_equal(start["params"], record["paper"]["parameter_readback"])
    np.testing.assert_array_equal(start["site"].arjv, record["paper"]["arjv"])
    parts, raw = [], []
    for key in next(iter(index["blocks"].values())):
        if key == "1966":
            base, item, n = window, index["year"], 365
        else:
            base, item, n = folder, record["blocks"][key], store.DAYS
            verify((item["first"], item["last"]) == (int(key) - 4, int(key)), "input block")
        parts.append(pkg.read_npz(base / f"half-{key}.npz", item["half"]))
        if with_raw:
            block = pkg.read_npz(base / f"raw-{key}.npz", item["raw"])
            verify(
                set(block) == {*weather.RAW, "Height_Lev1", "Height_Levuv"}
                and all(a.shape == (n, 4) and a.dtype == np.float64 and np.isfinite(a).all() for a in block.values()),
                "six-hour schema",
            )
            raw.append(block)
    days = weather.check_weather(weather.join(parts), record["years"][: index["last"] - 1960], start)
    raw = {k: np.concatenate([a[k] for a in raw]) for k in raw[0]} if raw else None
    return start, days, raw, pin


def training_site(root, site, group, digest, *, last=None, with_raw=False):
    """Use the registered horizon by default. Longer windows at transfer sites are audit-only."""
    years = horizon(site)
    verify(last is None or last == years, "unregistered training horizon")
    return open_window(root, site, group, digest, last=years, with_raw=with_raw)


def open_window(root, site, group, digest, *, last, with_raw=False):
    bulk.scope(site)
    verify(
        type(last) is int and last in accept.cutoffs(site) and isinstance(digest, str) and len(digest) == 64,
        "acceptance pin or cutoff",
    )
    if site in store.SITES and group == "base":
        verify(digest == bulk.pilot()["sites"][site]["accept"], "not the D2 release")
        folder = root / bulk.D2 / site
        return pilot.TrainingSite(
            site, folder / "input01", folder / "labels01", folder / "accept01", digest, last=last, with_raw=with_raw
        )
    return TrainingSite(root, site, group, digest, last, with_raw)


class TrainingSite:
    def __init__(self, root, site, group, digest, last, with_raw):
        arms = production.arms(site, group)
        verify(
            type(last) is int and last in accept.cutoffs(site) and isinstance(digest, str) and len(digest) == 64,
            "unsealed split",
        )
        stage = accept.STAGES[group]
        folder = source.successful(root, site, stage)
        r, _ = store.sealed(folder, digest)
        verify(
            r["stage"] == stage
            and r["site"] == site
            and r["group"] == group
            and tuple(r["arms"]) == arms
            and r["design"] == design.TABLE_SHA256
            and r["contract"] == bulk.contract()
            and r["physics"] == store.native.PHYSICS
            and r["runtime"]["source_sha256"] == store.PACKAGE
            and r["precision"] == "float64"
            and r["backend"] == "cpu",
            "release identity",
        )
        self.window = folder / f"train-{last}"
        index, self.index_digest = store.sealed(self.window, r["indexes"][str(last)])
        check_index(index, site, group, last)
        verify(index["inputs"] == r["inputs"], "accepted weather")
        for arm, blocks in index["blocks"].items():
            item = r["arms"][arm]
            for k, v in blocks.items():
                verify(v == (item["short"] if k == "1966" else item["blocks"][k]), "accepted block")
        self.key, self.group, self.last = site, group, last
        self.archive = production.archive(root, site, group)
        self.index = index
        self.links = {arm: r["arms"][arm]["link"] for arm in arms}
        self.start, self.days, self.raw, self.receipt = pinned_inputs(
            source.inputs(root, site), self.window, index, with_raw
        )
        verify(int(self.days.end_clock[-1]) == index["last_clock"], "weather cutoff")
        self.case = bridge_origin_data.Case(**self.start, days=self.days)

    def fields(self, arm):
        verify(arm in self.links, "not a training direction")
        blocks = self.index["blocks"][arm]
        full = {k: v for k, v in blocks.items() if k != "1966"}
        z, link, _, _ = accept.read_arm(
            self.archive,
            self.key,
            self.group,
            arm,
            self.start,
            self.receipt,
            full,
            1965 if self.last == 1966 else self.last,
            accepted_link=self.links[arm],
        )
        if self.last == 1966:
            extra = pkg.read_npz(self.window / f"{arm}-1966.npz", blocks["1966"])
            verify(extra.keys() == z.keys() and all(len(v) == 365 for v in extra.values()), "short transfer labels")
            z = {k: np.concatenate([v, extra[k]]) for k, v in z.items()}
            daily_labels.validate(z, self.days.end_clock, self.start["column"])
        np.testing.assert_array_equal(z["clock"], self.days.end_clock)
        return z, np.asarray(link["params"])

    def example(self, arm):
        return pilot.TrainingSite.example(self, arm)


def allowed_paths(root, site, group, last):
    """The allowlist is independent of the index under test."""
    verify(last in accept.cutoffs(site), "unexpected cutoff")
    folder = source.inputs(root, site)
    directory = production.archive(root, site, group)
    arms = production.arms(site, group)
    paths = {folder / "initial.npz"}
    for end in store.ENDS:
        if end > last:
            break
        paths.update(folder / f"{kind}-{end}.npz" for kind in ("half", "raw"))
        for arm in arms:
            block = directory / arm / str(end)
            paths.update({block / "labels.npz", block / "end.npz"})
            if end == 1965:
                paths.add(block / "day1.npz")
    if last == 1966:
        window = source.successful(root, site, accept.STAGES[group]) / "train-1966"
        paths.update(window / f"{key}-1966.npz" for key in ("half", "raw", *arms))
    return {p.resolve() for p in paths}


def check(root, site, group, last, digest):
    import jax

    allowed = allowed_paths(root, site, group, last)
    reads = Counter()
    load = np.load

    def safe(path, *args, **kw):
        key = Path(path).resolve()
        verify(key in allowed and kw.get("allow_pickle") is False, f"unexpected array access {path}")
        reads[key] += 1
        return load(path, *args, **kw)

    n = (last - 1960) * 365
    examples = []
    with patch.object(np, "load", safe):
        row = open_window(root, site, group, digest, last=last, with_raw=True)
        verify(row.raw["Tair"].shape == (n, 4), "raw data")
        np.testing.assert_array_equal(row.days.end_clock, 48 * np.arange(1, n + 1))
        for arm in production.arms(site, group):
            example = row.example(arm)
            scale = (daily_labels.ARMS if group == "base" else bulk.EXTRA)[arm]
            np.testing.assert_array_equal(example.params, row.case.params * np.asarray(scale))
            sample = example.sample
            verify(
                sample.initial.shape == (47,)
                and sample.weather.shape == (n, 48, 13)
                and sample.plant.shape == (n, 8)
                and example.obs.shape == (n, 6)
                and sample.moisture.shape == sample.roots.shape == (n, 11)
                and all(np.isfinite(x).all() for x in jax.tree.leaves(sample)),
                "training shapes or values",
            )
            s, initial, params, seed, days, target = example.item("joint")
            verify(
                s is row.case.site
                and initial is row.case.column
                and params is example.params
                and seed is row.case.seed
                and days is row.days
                and target.obs is example.obs
                and target.end is sample.target
                and target.roots is sample.roots
                and target.moisture is sample.moisture
                and example.item("conditional")[0] is sample,
                "target separation",
            )
            examples.append(example)
        actual = pkg.flatten(pilot._moments(e.sample for e in examples))
        expected = pkg.flatten(daily_fit.normalize([e.sample for e in examples]))
    verify(reads == Counter(allowed), "unexpected reads")
    verify(len(actual) == len(expected) == 6 and sum(v.size for v in actual.values()) == 50, "normalization schema")
    for k, v in expected.items():
        np.testing.assert_allclose(actual[k], v, rtol=1e-10, atol=1e-8, err_msg=k)
    return dict(
        index=row.index_digest,
        arms=len(examples),
        days=n,
        last_clock=n * 48,
        files=len(reads),
        later_arrays=0,
        norm_values=50,
        norm_max_abs=max(float(np.max(abs(expected[k] - v))) for k, v in actual.items()),
    )


def validate(args, report):
    group = GROUPS[args.stage]
    stage = accept.STAGES[group]
    r, pin = bulk.receipt(source.successful(args.root, args.site, stage), stage, args.site, accept.SOURCES)
    report.update(group=group, accept=pin, design=design.TABLE_SHA256, checks={}, fit_last=horizon(args.site))
    for last in accept.cutoffs(args.site):
        result = check(args.root, args.site, group, last, pin)
        verify(result["index"] == r["indexes"][str(last)], "reader index")
        report["checks"][str(last)] = result
        print(args.site, group, last, result, flush=True)


if __name__ == "__main__":
    args = bulk.arguments(__doc__, list(GROUPS)).parse_args()
    production.arms(args.site, GROUPS[args.stage])
    bulk.job(args, SOURCES, validate)
