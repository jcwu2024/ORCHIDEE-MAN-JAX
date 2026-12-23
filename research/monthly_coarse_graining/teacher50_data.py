"""D2 reader. Only an authenticated training index can select input and label blocks."""

from typing import NamedTuple

import numpy as np

from . import bridge_origin_data, daily_fit
from . import compact_package as pkg
from . import teacher50_accept as accept
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import verify

SOURCES = (*accept.SOURCES, "bridge_origin_data", "daily_joint", "teacher50_data")
DEFAULT = 1995


def check_index(index, site, last):
    store.scope(site)
    verify(type(last) is int and last in accept.CUTOFFS, "unknown training split")
    verify(set(index) == {"contract", "site", "inputs", "begin", "last", "last_clock", "blocks"}, "training schema")
    verify(
        index["contract"] == store.contract()
        and index["site"] == site
        and (index["begin"], index["last"], index["last_clock"]) == (1961, last, 17520 * (last - 1960)),
        "training identity or time window",
    )
    verify(tuple(index["blocks"]) == store.ARMS, "training arm set")
    ends = [str(end) for end in store.ENDS if end <= last]
    digests = [index["inputs"]]
    for blocks in index["blocks"].values():
        verify(list(blocks) == ends, "training block gap or future block")
        digests.extend(blocks.values())
    verify(
        all(isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s) for s in digests)
        and len(set(digests)) == len(digests),
        "invalid training digests",
    )


class Example(NamedTuple):
    case: bridge_origin_data.Case
    params: np.ndarray
    sample: daily_fit.Sample
    obs: np.ndarray

    def item(self, kind):
        """The joint inputs are separate from the supervised targets."""
        return bridge_origin_data.item(*self, kind)


def pinned_inputs(folder, site, digest, last, with_raw):
    """Read the data version attested at acceptance, independent of live network source."""
    store.scope(site)
    verify(last in accept.CUTOFFS, "training cutoff")
    record, actual = store.sealed(folder, digest)
    verify(
        record["site"] == record["paper"]["site"] == site
        and record["stage"] == "input"
        and record["contract"] == store.contract()
        and record["initial_clock"] == 0,
        "accepted input identity",
    )
    start = pkg.rebuild(pkg.read_npz(folder / "initial.npz", record["initial"]))
    verify(int(start["column"].clock) == 0 and not np.any(start["column"].plant.carbon), "empty origin")
    np.testing.assert_array_equal(start["params"], record["paper"]["parameter_readback"])
    np.testing.assert_array_equal(start["site"].arjv, record["paper"]["arjv"])
    parts, raw = [], []
    for end in store.ENDS[: store.ENDS.index(last) + 1]:
        item = record["blocks"][str(end)]
        verify((item["first"], item["last"]) == (end - 4, end), "input block")
        parts.append(pkg.read_npz(folder / f"half-{end}.npz", item["half"]))
        if with_raw:
            block = pkg.read_npz(folder / f"raw-{end}.npz", item["raw"])
            verify(
                set(block) == {*source.RAW, "Height_Lev1", "Height_Levuv"}
                and all(
                    v.shape == (store.DAYS, 4) and v.dtype == np.float64 and np.isfinite(v).all()
                    for v in block.values()
                ),
                "raw shape or values",
            )
            raw.append(block)
    days = source.check_weather(source.join(parts), record["years"][: last - 1960], start)
    original = {k: np.concatenate([p[k] for p in raw]) for k in raw[0]} if raw else None
    return start, days, original, actual


class TrainingSite:
    """One site in memory, one arm at a time. No held-out data arrays are required."""

    def __init__(self, site, inputs, archive, acceptance, digest, *, last=DEFAULT, with_raw=False):
        store.scope(site)
        verify(
            type(last) is int and last in accept.CUTOFFS and isinstance(digest, str) and len(digest) == 64,
            "missing training pin or split",
        )
        # An index can exist before the final source check succeeds. Require
        # the separate, externally pinned completion of the whole acceptance.
        release, _ = store.sealed(acceptance, digest)
        verify(
            release["stage"] == "accept"
            and release["site"] == site
            and release["contract"] == store.contract()
            and release["physics"] == store.native.PHYSICS
            and release["runtime"]["source_sha256"] == store.PACKAGE
            and release["precision"] == "float64"
            and release["backend"] == "cpu",
            "unrecognized release",
        )
        index, self.index_digest = store.sealed(acceptance / f"train-{last}", release["indexes"][str(last)])
        check_index(index, site, last)
        verify(index["inputs"] == release["inputs"], "unmatched accepted inputs")
        for arm, blocks in index["blocks"].items():
            accepted = release["arms"][arm]["blocks"]
            verify(all(accepted[k] == v for k, v in blocks.items()), "unmatched accepted block")
        self.key, self.last, self.archive = site, last, archive
        self.index = index
        self.links = {arm: release["arms"][arm]["link"] for arm in store.ARMS}
        self.start, self.days, self.raw, self.receipt = pinned_inputs(inputs, site, index["inputs"], last, with_raw)
        verify(int(self.days.end_clock[-1]) == index["last_clock"], "weather cutoff")
        self.case = bridge_origin_data.Case(**self.start, days=self.days)

    def fields(self, arm):
        """Raw process targets for alternate decoders and process supervision."""
        verify(arm in store.ARMS, "untrained parameter direction")
        z, link, _, _ = accept.read_arm(
            self.archive,
            self.key,
            arm,
            self.start,
            self.receipt,
            self.index["blocks"][arm],
            self.last,
            accepted_link=self.links[arm],
        )
        np.testing.assert_array_equal(z["clock"], self.days.end_clock)
        return z, np.asarray(link["params"])

    def example(self, arm):
        values, params = self.fields(arm)
        sample = daily_fit.sample(self.case.site, self.case.column, self.days, values)
        return Example(self.case, params, sample, values["obs"])


def merge(left, right):
    """Parallel variance identity. Eliminate one sample at a time."""
    if left is None:
        return right
    n, mu, m2 = left
    k, mean, moment = right
    delta = mean - mu
    return n + k, mu + delta * (k / (n + k)), m2 + moment + delta**2 * (n * k / (n + k))


def normalize(examples, *, last=DEFAULT):
    """Only homogeneous training windows may contribute to normalization."""
    verify(type(last) is int and last in accept.CUTOFFS, "normalization cutoff")
    n = (last - 1960) * 365

    def samples():
        for row in examples:
            np.testing.assert_array_equal(row.case.days.end_clock, 48 * np.arange(1, n + 1))
            verify(
                row.sample.weather.shape == (n, 48, 13)
                and row.sample.qair.shape == (n, 48)
                and row.sample.target.qsurf.shape == (n, 48)
                and row.sample.target.stempdiag.shape == (n, 48, 11),
                "normalization sample interval",
            )
            yield row.sample

    return _moments(samples())


def _moments(samples):
    """Same three statistics and floors as daily_fit.normalize without stacking sites."""
    from .daily_boundary import Norm, Scale

    stats = [None] * 3
    for sample in samples:
        parts = (sample.weather, sample.target.qsurf - sample.qair, sample.target.stempdiag)
        for j, part in enumerate(parts):
            x = np.asarray(part)
            verify(
                x.dtype == np.float64 and x.shape[0] > 0 and x.shape[1] == 48 and np.isfinite(x).all(),
                "normalization sample",
            )
            n = x.shape[0] * 48
            stats[j] = merge(stats[j], (n, x.mean(axis=(0, 1)), x.var(axis=(0, 1)) * n))
    verify(all(s is not None for s in stats), "empty training data")
    floors = (np.r_[1.0, 10.0, 0.0001, 0.1, 0.1, 1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 20.0], 0.001, 1.0)
    return Norm(
        *(Scale(mu, np.maximum(floor, np.sqrt(m2 / n))) for (n, mu, m2), floor in zip(stats, floors, strict=True))
    )
