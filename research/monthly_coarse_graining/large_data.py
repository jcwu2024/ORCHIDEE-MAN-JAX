"""Stream one authenticated D3 example, with station-balanced normalization."""

import io
from time import perf_counter, process_time

import numpy as np

from . import compact_package as pkg
from . import daily_fit
from . import teacher50_data as pilot
from . import teacher50_run as kernel
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_data as data
from . import teacher_bulk_design as design
from . import teacher_bulk_report as report
from .delivery_capture import verify

# Every array consumed by daily_fit.sample / bridge_origin_data.item, plus the source clock.
FIELDS = (
    "clock",
    "obs",
    "humrel",
    "next_humrel",
    "qsurf",
    "next_qsurf",
    "growth",
    "stempdiag",
    "shumdiag",
    "lai",
    "veget",
    "vcmax",
    "temp_growth",
    "inundation",
    "moisture",
    "roots",
)
FLOORS = (np.r_[1.0, 10.0, 0.0001, 0.1, 0.1, 1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 20.0], 0.001, 1.0)
SOURCES = tuple(dict.fromkeys((*report.SOURCES, "large_data")))


def accepted(rows):
    """Filter only the frozen training list. Preserve any loss of the optional group."""
    result = {}
    seen = set()
    for entry in rows:
        site = entry["site"]
        bulk.scope(site)
        verify(site not in seen and entry["fit_last"] == data.horizon(site), "duplicate site or wrong cutoff")
        seen.add(site)
        if not entry["base"]:
            verify(not entry["extra"] and entry["failure"], "unexplained missing base")
            continue
        groups = {"base": entry["base"]}
        if entry["extra"]:
            verify(site in design.selected_sites() and not entry["failure"], "unregistered extra")
            groups["extra"] = entry["extra"]
        elif site in design.selected_sites():
            verify(entry["failure"] and entry["failure"]["stage"] == "extra", "unexplained missing extra")
        for p in (entry["inputs"], *groups.values()):
            verify(isinstance(p, str) and len(p) == 64 and set(p) <= set("0123456789abcdef"), "invalid release pin")
        result[site] = dict(groups=groups, inputs=entry["inputs"], last=entry["fit_last"])
    verify(result, "empty training roster")
    return result


def group_of(arm):
    verify(arm in bulk.BASE or arm in bulk.EXTRA, "sealed direction")
    return "base" if arm in bulk.BASE else "extra"


def arms(spec):
    return (*bulk.BASE, *(bulk.EXTRA if "extra" in spec["groups"] else ()))


def subset(folder, digest, n):
    """Authenticate the complete file, decompress just the arrays used in a training update."""
    raw = store.origin.verified(folder, digest)
    with np.load(io.BytesIO(raw), allow_pickle=False) as bundle:
        verify(len(set(bundle.files)) == len(bundle.files) == 54 and set(FIELDS) <= set(bundle.files), "label schema")
        result = {k: bundle[k] for k in FIELDS}
    verify(
        all(x.shape[0] == n and x.dtype.kind in "biuf" and np.isfinite(x).all() for x in result.values()),
        "nonfinite, shortened or shifted training input",
    )
    return result


def example(window, arm):
    """Match the full checked reader exactly. The preparation pass verifies every accepted sample."""
    verify(arm in window.index["blocks"] and window.last == data.horizon(window.key), "undeclared example")
    previous = window.receipt
    parts = []
    for key, pin in window.index["blocks"][arm].items():
        if key == "1966":
            verify(window.last == 1966 and len(parts) == 1, "unexpected sixth year")
            part = subset(window.window / f"{arm}-1966.npz", pin, 365)
        else:
            directory = window.archive / arm / key
            meta, previous_pin = store.sealed(directory, pin)
            verify(meta["header"] == kernel.header(window.links[arm], int(key), previous), "trajectory link")
            part = subset(directory / "labels.npz", meta["labels"], store.DAYS)
            previous = previous_pin
        parts.append(part)
    z = {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
    del parts
    np.testing.assert_array_equal(z["clock"], window.days.end_clock)
    for k in ("humrel", "qsurf"):
        np.testing.assert_array_equal(z[k][1:, 0], z["next_" + k][:-1])
        np.testing.assert_array_equal(z[k][0, 0], getattr(window.case.column.fast, k))
    sample = daily_fit.sample(window.case.site, window.case.column, window.days, z)
    params = np.asarray(window.links[arm]["params"])
    np.testing.assert_array_equal(params, window.start["params"] * np.asarray(window.links[arm]["scales"]))
    return pilot.Example(window.case, params, sample, z["obs"])


def compare(full, streamed):
    """Compare the actual training arrays, before any optimizer update."""
    import jax

    verify(full.case is streamed.case, "changed weather or initialization")
    reference, layout = jax.tree.flatten(full[1:])
    actual, kind = jax.tree.flatten(streamed[1:])
    verify(layout == kind, "changed example structure")
    for a, b in zip(reference, actual, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
    return sum(a.size for a in actual)


def moments(sample, weight):
    verify(np.isfinite(weight) and weight > 0, "normalization weight")
    parts = (sample.weather, sample.target.qsurf - sample.qair, sample.target.stempdiag)
    stats = []
    for v, shape in zip(parts, [(13,), (), (11,)], strict=True):
        x = np.asarray(v)
        verify(
            x.shape[0] > 0 and x.shape[1:] == (48, *shape) and x.dtype == np.float64 and np.isfinite(x).all(),
            "normalizer input",
        )
        stats.append((weight, x.mean(axis=(0, 1)), weight * x.var(axis=(0, 1))))
    return stats


def merge(left, right):
    if left is None:
        return right
    return [pilot.merge(a, b) for a, b in zip(left, right, strict=True)]


def normalizer(stats):
    from .daily_boundary import Norm, Scale

    verify(stats is not None and len(stats) == 3, "incomplete channel statistics")
    return Norm(
        *(Scale(mean, np.maximum(floor, np.sqrt(m2 / n))) for (n, mean, m2), floor in zip(stats, FLOORS, strict=True))
    )


def encode(norm):
    return {k: v.tolist() for k, v in pkg.flatten(norm).items()}


def restore(values):
    from .daily_boundary import Norm, Scale

    scales = []
    for k, shape in zip(Norm._fields, [(13,), (), (11,)], strict=True):
        mu, sigma = [np.asarray(values[k + "." + x], np.float64) for x in Scale._fields]
        verify(
            mu.shape == sigma.shape == shape
            and np.isfinite(mu).all()
            and np.isfinite(sigma).all()
            and (sigma > 0).all(),
            "normalization value",
        )
        scales.append(Scale(mu, sigma))
    norm = Norm(*scales)
    verify(values == encode(norm), "unexpected normalization channels")
    return norm


class Dataset:
    def __init__(self, root, cohort, digest):
        self.root, self.cohort, self.digest = root, cohort, digest
        self.roster = accepted(report.read(root, cohort, digest)["sites"])
        self.sites = tuple(self.roster)

    def window(self, site, group):
        verify(site in self.roster, "site not admitted")
        spec = self.roster[site]
        verify(group in spec["groups"], "group not admitted")
        result = data.training_site(self.root, site, group, spec["groups"][group])
        verify(result.receipt == spec["inputs"] and result.last == spec["last"], "changed inputs")
        return result

    def sample(self, site, arm):
        return example(self.window(site, group_of(arm)), arm)

    def prepare(self):
        """Weight each site equally, then each arm at that site, then all available timesteps."""
        stats = None
        proof = {}
        total, years = 0, 0
        for site, spec in self.roster.items():
            t = perf_counter(), process_time()
            n = 0
            evidence = {}
            for group in spec["groups"]:
                window = self.window(site, group)
                evidence[group] = window.index_digest
                for arm in window.index["blocks"]:
                    full = window.example(arm)
                    current = example(window, arm)
                    n += compare(full, current)
                    del full
                    verify(len(current.obs) == 365 * (spec["last"] - 1960), "window length")
                    stats = merge(stats, moments(current.sample, 1.0 / len(arms(spec))))
                    total += 1
                    years += spec["last"] - 1960
                    del current
                del window
            proof[site] = dict(indexes=evidence, values=n, **store.elapsed(t))
            print(site, spec["last"], len(arms(spec)), n, round(proof[site]["wall_s"], 3), flush=True)
        verify(all(abs(n - len(self.roster)) < 1e-9 for n, _, _ in stats), "station weights")
        verify(total == sum(len(arms(s)) for s in self.roster.values()), "training coverage")
        norm = normalizer(stats)
        return dict(
            cohort=self.cohort,
            release=self.digest,
            norm=encode(norm),
            examples=total,
            years=years,
            values=sum(a["values"] for a in proof.values()),
            sites=proof,
        )
