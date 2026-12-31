"""D17 training-target moments and loss denominators. No validation or test data, no JAX."""

import io
import json
import os
from time import perf_counter

import numpy as np

from . import plan, route, speed
from .split import require, sha

# One row per variable of objective.daily/member. Keep this order for both A and B.
ITEMS = (
    ("moisture", "m3/m3", "day*11", 0.05),
    ("temperature", "K", "day*32", 3.0),
    ("roots", "1", "day*11", 0.10),
    ("us", "1", "day*11", 0.10),
    ("store", "mm", "day", 0.10),
    ("swe", "mm", "day", 1.0),
    ("supply", "1", "half-hour", 0.2),
    ("qsurf", "kg/kg", "half-hour", 0.002),
    ("wetness", "1", "half-hour*11", 0.2),
    ("soil_k", "K", "half-hour*11", 3.0),
    ("surface_k", "K", "half-hour", 3.0),
    ("growth", "1", "half-hour", 0.2),
    ("wet", "mm/step", "half-hour", 0.025),
    ("bare", "mm/step", "half-hour", 0.06),
    ("transpir", "mm/step", "half-hour", 0.06),
    ("runoff", "mm/d", "day", 3.0),
    ("drainage", "mm/d", "day", 3.0),
    ("gpp", "gC/m2/d", "day", 2.0),
    ("npp", "gC/m2/d", "day", 1.0),
    ("resp_maint", "gC/m2/d", "day", 1.0),
    ("resp_growth", "gC/m2/d", "day", 0.5),
    ("AGB", "Mg DM/ha", "year", 15.0),
    ("BGB", "Mg DM/ha", "year", 7.5),
    ("dAGB", "Mg DM/ha/y", "year", 3.0),
    ("dBGB", "Mg DM/ha/y", "year", 1.5),
)
FIXED = np.array([v[3] for v in ITEMS])
SLICES = ((0, 6), (6, 17), (17, 21), (21, 23), (23, 25))
NAMES = ("water_heat_state", "exchange", "carbon_flux", "year_end", "annual_change")
PERCENT = (1, 5, 25, 50, 75, 95, 99)
SAMPLE = 128
SEED = 2026123107
TOL_RATIO = 0.01
SIGNATURE = sha(route.encode((ITEMS, SLICES, PERCENT, SAMPLE, SEED, TOL_RATIO)))
TRIAL = "e0c8872d5d23aa9f59764ebde5e7b444d03804c320407e2de690a54d3bcadd52"
PILOT = (3, 7, 11, 14, 17, 41, 51, 63)
RANKS = 4


def baseline():
    path = route.OUT / "speed-r12-17842227-32-nested/trial.json"
    raw = path.read_bytes()
    require(sha(raw) == TRIAL, "wrong comparison")
    trial = json.loads(raw)
    keys = [tuple(k) for row in trial["rows"] for k in row["updated"]]
    require(
        len(set(keys)) == len(keys) == 64
        and set(keys) <= set(plan.population())
        and sha(route.encode(keys)) == speed.WORK,
        "training comparison order",
    )
    require(trial["pilot"] and not trial["updates_kept"] and trial["x64"] and trial["weights"] == [0.2] * 5, "pilot")
    return trial, keys


def years(origin, stocks):
    origin = np.asarray(origin)
    stocks = np.asarray(stocks)
    require(origin.shape == (2,) and stocks.shape == (5, 2), "five annual stocks")
    return np.column_stack((stocks, np.diff(np.vstack((origin, stocks)), axis=0)))


def biomass(carbon):
    # Offline NumPy equivalent of carbon_pilot.biomass; excluded fruit and reserve.
    require(carbon.shape == (21,), "plant state")
    return 0.02 * np.array([carbon[[0, 1, 3, 8, 10, 9, 11]].sum(), carbon[[2, 4, 5]].sum()])


def fields(y):
    return (
        y.moisture,
        y.temperature,
        y.roots,
        y.us,
        y.store,
        y.swe,
        y.supply,
        y.qsurf,
        y.wetness,
        y.soil_k,
        y.surface_k,
        y.growth,
        *(y.flux[..., i] for i in range(3)),
        *(y.routes[..., i] for i in range(2)),
        *(y.obs[..., i] for i in (0, 1, 4, 5)),
    )


def expected(axes):
    steps, _, layers = axes.partition("*")
    return {"day": 1825, "half-hour": 87600, "year": 5}[steps] * int(layers or 1)


def describe(key, example):
    first = key[1]
    require(int(example.initial.column.clock) == (first - 1961) * 17520, "origin clock")
    np.testing.assert_array_equal(example.days.end_clock[364::365], (first - 1960 + np.arange(5)) * 17520)
    origin = biomass(example.initial.column.plant.carbon)
    if first == 1961:
        np.testing.assert_array_equal(origin, np.zeros(2))
    y = example.target
    annual = years(origin, y.obs[364::365, 2:4])
    raw = (*fields(y), *annual.T)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, *map(ord, key[0]), first]))
    moments = []
    sample = []
    indices = {}
    for j, (a, (name, _, axes, _)) in enumerate(zip(raw, ITEMS, strict=True)):
        v = np.asarray(a).reshape(-1)
        n = v.size
        require(n == expected(axes) and np.isfinite(v).all(), f"{key} {name} length/finite {n}")
        mean = v.mean(dtype=np.float64)
        ss = np.square(v - mean).sum(dtype=np.float64)
        moments.append([n, mean, ss, v.min(), v.max(), n - np.count_nonzero(v)])
        if j < 21:
            if n not in indices:
                indices[n] = rng.choice(n, SAMPLE, replace=False)
            sample.append(v[indices[n]])
    return np.asarray(moments), np.asarray(sample), origin, annual


def select_sd(sd):
    weak = sd < FIXED * TOL_RATIO
    return np.where(weak, FIXED, sd), weak


def age_summary(annual, keys):
    # Station and year since 1961 are confounded with climate and calendar. Descriptive only.
    sites = np.repeat([k[0] for k in keys], 5)
    ages = np.concatenate([np.arange(y - 1960, y - 1955) for _, y in keys])
    flat = annual.reshape(-1, 4)
    ans = {}
    for j, (name, *_) in enumerate(ITEMS[-4:]):
        x = flat[:, j]

        def decompose(labels):
            _, ix = np.unique(labels, return_inverse=True)
            ix = ix.ravel()
            means = np.bincount(ix, weights=x) / np.bincount(ix)
            return dict(between_sd=float(np.std(means[ix])), within_rms_sd=float(np.std(x - means[ix])))

        z = dict(total_sd=float(np.std(x)), station=decompose(sites), year=decompose(ages), bands={})
        for lo, hi in [(1, 5), (6, 15), (16, 35), (36, 50)]:
            sub = x[(ages >= lo) & (ages <= hi)]
            if len(sub):
                z["bands"][f"{lo}-{hi}"] = dict(n=len(sub), mean=float(sub.mean()), sd=float(sub.std()))
        if len(np.unique(sites)) * 50 == len(x) and list(keys) == sorted(keys):
            panel = x.reshape(-1, 50)
            z["after_site_and_year_sd"] = float(
                np.std(panel - panel.mean(0) - panel.mean(1, keepdims=True) + panel.mean())
            )
        ans[name] = z
    return ans


def summarize(keys, moments, sample, origin, annual):
    count = len(keys)
    require(count > 0 and keys == sorted(set(keys)), "nonempty sorted unique windows")
    require(moments.shape == (count, 25, 6) and sample.shape == (count, 21, SAMPLE), "statistics shape")
    require(annual.shape == (count, 5, 4) and origin.shape == (count, 2), "annual shape")
    n, mu, ss, low, high, zero = moments.transpose(2, 0, 1)
    require(np.all(n == np.array([expected(v[2]) for v in ITEMS])) and (ss >= 0).all(), "moment counts")
    mean = (n * mu).sum(axis=0) / n.sum(axis=0)
    sd = np.sqrt((ss + n * np.square(mu - mean)).sum(axis=0) / n.sum(axis=0))
    require(np.isfinite(sd).all(), "target scales")
    np.testing.assert_allclose(annual.mean((0, 1)), mean[-4:], rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(annual.std((0, 1)), sd[-4:], rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(annual[:, :, 2:].sum(1), annual[:, -1, :2] - origin, rtol=1e-11, atol=1e-10)
    joins = []
    for i, (s, y) in enumerate(keys):
        if i and keys[i - 1] == (s, y - 5):
            joins.append(float(abs(origin[i] - annual[i - 1, -1, :2]).max()))
    require(max(joins, default=0) < 1.0e-8, "nonconsecutive teacher biomass")
    chosen, weak = select_sd(sd)
    report = []
    for i, (name, unit, axes, fixed) in enumerate(ITEMS):
        v = annual[:, :, i - 21] if i >= 21 else sample[:, i, :]
        q = np.percentile(v, PERCENT, method="linear")
        report.append(
            dict(
                name=name,
                unit=unit,
                axes=axes,
                n=int(n[:, i].sum()),
                mean=float(mean[i]),
                sd=float(sd[i]),
                minimum=float(low[:, i].min()),
                maximum=float(high[:, i].max()),
                zero_fraction=float(zero[:, i].sum() / n[:, i].sum()),
                A=fixed,
                B=float(chosen[i]),
                sd_over_A=float(sd[i] / fixed),
                A_over_sd=float(fixed / sd[i]) if sd[i] > 0 else None,
                fallback=bool(weak[i]),
                quantile_count=v.size,
                quantile_exact=i >= 21,
                **{f"p{p:02d}": float(x) for p, x in zip(PERCENT, q, strict=True)},
            )
        )
    return dict(
        items=report,
        annual=age_summary(annual, keys),
        joins=len(joins),
        max_join=max(joins, default=None),
        support=count,
        distinct_stations=len({k[0] for k in keys}),
        years=5 * count,
    )


def atomic_file(path, payload):
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    require(not path.exists(), "occupied output")
    tmp.rename(path)
    require(sha(path.read_bytes()) == sha(payload), "readback")
    return sha(payload)


def write_result(root, stem, data):
    raw = route.encode(data)
    pin = atomic_file(root / (stem + ".json"), raw)
    atomic_file(root / (stem + ".sha256"), pin.encode())
    print("sealed", stem, pin, flush=True)


def read_result(root, stem):
    raw = (root / (stem + ".json")).read_bytes()
    require(sha(raw) == (root / (stem + ".sha256")).read_text(), "receipt")
    return json.loads(raw)


def scan(db, root, keys, rank, binding):
    from ..d16.windows import OutsideDomain

    t0 = perf_counter()
    require(db.use == db.group == "train" and keys == sorted(set(keys)) and set(keys) <= set(db.keys), "train only")
    good, unsupported, parts, records = [], [], [], []
    for index, key in enumerate(keys):
        try:
            ex, meta = db.sample(*key)
        except OutsideDomain as e:
            unsupported.append([*key, str(e)])
        else:
            good.append(key)
            records.append(meta["receipt"])
            parts.append(describe(key, ex))
            del ex
        if (index + 1) % 100 == 0:
            print("target windows", rank, index + 1, len(keys), len(good), perf_counter() - t0, flush=True)
    require(good, "empty rank")
    arrays = dict(zip(("moments", "sample", "origin", "annual"), map(np.stack, zip(*parts, strict=True)), strict=True))
    data = io.BytesIO()
    np.savez(data, **arrays)
    stem = f"part-{rank}"
    pin = atomic_file(root / (stem + ".npz"), data.getvalue())
    write_result(
        root,
        stem,
        dict(
            binding=binding,
            rank=rank,
            requested=len(keys),
            keys=good,
            receipts=records,
            unsupported=unsupported,
            arrays=pin,
            wall=perf_counter() - t0,
        ),
    )
    print("rank", rank, "seconds", perf_counter() - t0, flush=True)


def merge(root, binding, partitions):
    t = perf_counter()
    rows, excluded, receipts, times, values = [], [], [], [], []
    for rank, part in enumerate(partitions):
        stem = f"part-{rank}"
        desc = read_result(root, stem)
        require(desc["binding"] == binding and desc["rank"] == rank, "partition identity")
        keys = list(map(tuple, desc["keys"]))
        missing = desc["unsupported"]
        require(
            desc["requested"] == len(part) and sorted(keys + [tuple(m[:2]) for m in missing]) == part, "partition keys"
        )
        rows.extend(keys)
        excluded.extend(missing)
        receipts.extend(desc["receipts"])
        times.append(desc["wall"])
        path = root / (stem + ".npz")
        require(sha(path.read_bytes()) == desc["arrays"], "statistics archive")
        with np.load(path, allow_pickle=False) as z:
            values.append([z[k] for k in ("moments", "sample", "origin", "annual")])
    require(len(set(rows)) == len(rows) == len(receipts), "duplicates")
    results = summarize(rows, *(np.concatenate(chunks) for chunks in zip(*values, strict=True)))
    return dict(
        binding=binding,
        requested=sum(map(len, partitions)),
        unsupported=excluded,
        receipts=sha(route.encode(receipts)),
        workers_s=times,
        reduce_s=perf_counter() - t,
        **results,
    )
