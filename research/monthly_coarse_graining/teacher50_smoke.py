"""D2 training-reader check with a hard allowlist on all NumPy archive opens.

This program does not instantiate a model or call an optimizer. Its comparison
of two normalization algorithms is diagnostic. No statistics are installed.
"""

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import compact_package as pkg
from . import daily_fit, daily_labels
from . import teacher50_accept as accept
from . import teacher50_data as data
from . import teacher50_store as store
from .delivery_capture import verify

SOURCES = (*data.SOURCES, "teacher50_smoke")


def paths(inputs, archive, last):
    verify(last in accept.CUTOFFS, "cutoff")
    allowed = {inputs / "initial.npz"}
    for end in store.ENDS:
        if end > last:
            break
        allowed.update(inputs / f"{kind}-{end}.npz" for kind in ("raw", "half"))
        for arm in store.ARMS:
            folder = archive / arm / str(end)
            allowed.update({folder / "labels.npz", folder / "end.npz"})
            if end == 1965:
                allowed.add(folder / "day1.npz")
    return {p.resolve() for p in allowed}


def check(args, last, digest):
    import jax

    allowed = paths(args.inputs, args.archive, last)
    reads = Counter()
    load = np.load

    def safe(path, *a, **kw):
        key = Path(path).resolve()
        verify(key in allowed and kw.get("allow_pickle") is False, f"unexpected training access {path}")
        reads[key] += 1
        return load(path, *a, **kw)

    examples = []
    n = (last - 1960) * 365
    with patch.object(np, "load", safe):
        row = data.TrainingSite(args.site, args.inputs, args.archive, args.accept, digest, last=last, with_raw=True)
        verify(row.raw["Tair"].shape == (n, 4) and len(row.days.end_clock) == n, "input shape")
        np.testing.assert_array_equal(row.days.end_clock, np.arange(1, n + 1) * 48)
        for arm in store.ARMS:
            example = row.example(arm)
            sample = example.sample
            verify(
                sample.initial.shape == (47,)
                and sample.weather.shape == (n, 48, 13)
                and sample.plant.shape == (n, 8)
                and example.obs.shape == (n, 6)
                and sample.moisture.shape == sample.roots.shape == (n, 11),
                "case shapes",
            )
            np.testing.assert_array_equal(example.params, row.case.params * np.asarray(daily_labels.ARMS[arm]))
            verify(all(np.isfinite(a).all() for a in jax.tree.leaves(sample)), "finite training data")
            verify(example.item("conditional")[0] is sample, "conditional sample")
            site, initial, params, seed, days, targets = example.item("joint")
            verify(
                site is row.case.site
                and initial is row.case.column
                and params is example.params
                and seed is row.case.seed
                and days is row.days
                and targets.obs is example.obs
                and targets.end is sample.target
                and targets.roots is sample.roots
                and targets.moisture is sample.moisture,
                "joint training target separation",
            )
            examples.append(example)
        actual = pkg.flatten(data.normalize(iter(examples), last=last))
        expected = pkg.flatten(daily_fit.normalize([e.sample for e in examples]))
    verify(reads == Counter(allowed), "missing or repeated training reads")
    verify(len(actual) == len(expected) == 6 and sum(v.size for v in actual.values()) == 50, "normalization schema")
    for key, x in expected.items():
        np.testing.assert_allclose(actual[key], x, rtol=1e-10, atol=1e-8, err_msg=key)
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
    record, report["accept"] = store.receipt(args.accept, "accept", args.site, accept.SOURCES)
    report["checks"] = {}
    for last in accept.CUTOFFS:
        result = check(args, last, report["accept"])
        verify(result["index"] == record["indexes"][str(last)], "reader index")
        report["checks"][str(last)] = result
        print(args.site, last, result, flush=True)


if __name__ == "__main__":
    parser = store.new_parser(__doc__)
    for key in ("inputs", "archive", "accept"):
        parser.add_argument("--" + key, type=Path, required=True)
    store.job(parser.parse_args(), "reader", SOURCES, validate)
