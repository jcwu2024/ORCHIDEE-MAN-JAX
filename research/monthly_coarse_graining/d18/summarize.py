"""D18 post-hoc paired error tables. NumPy and the frozen annual table, no solver or raw shards."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..d17 import route, split
from ..d17.split import require, sha
from . import metrics as M

OVERLAY = "d5439559d6c1f23e2feba0bdcea880dfd2d5f0d7"
ANNUAL = "9b553b16acbc50c20f53397f0bb9a5ea1f0c36458012d55e67df6c44211337e4"
OLD = "1040c792eb8f851d305c8f95f0d8f77f087920c3"
TERMS = ("N", "teacher_mean", "bias", "mae", "rmse", "R2")
CARBON = {"GPP", "NPP", "maint", "resp_growth"}
SOIL = {p: [i for i, c in enumerate(M.COLUMNS) if c.startswith(p)] for p in M.LAYERS}
# Fixed descriptive crossing levels. Require two consecutive calendar years in
# the same direction. They are neither fitting gates nor causal change points.
CROSS = {
    "supply": 0.05,
    "growth": 0.05,
    "root_temp": 0.5,
    "qsurf": 0.0005,
    "transpiration": 50.0,
    "GPP": 50.0,
    "NPP": 25.0,
    "maint": 25.0,
    "LAI": 0.10,
    "AGB": 1.0,
    "BGB": 0.5,
    "dAGB": 1.0,
    "dBGB": 0.5,
}
RANGES = {
    "1961-2010": (1961, 2010),
    "1961-1965": (1961, 1965),
    "1966-2010": (1966, 2010),
    "1966-1995": (1966, 1995),
    "1996-2010": (1996, 2010),
}


def unit(key, level):
    if key in M.STOCK or key in ("dAGB", "dBGB"):
        return "Mg DM ha-1"
    if key in CARBON:
        return "g C m-2 " + level + "-1"
    if key in M.SUMS:
        return "mm " + level + "-1"
    if key in ("store", "swe"):
        return "mm"
    if key in ("root_temp", "surface") or key.startswith("temperature"):
        return "K"
    if key.startswith("moisture"):
        return "m3 m-3"
    return {
        "qsurf": "kg kg-1",
        "leaf": "g C m-2",
        "limited_hours": "h d-1",
        "active_hours": "h d-1",
        "LAI": "m2 m-2",
    }.get(key, "1")


def write(p, rows):
    keys = list(rows[0])
    with p.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: ("" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v) for k, v in row.items()}
            )


def old_table(file):
    require(sha(file.read_bytes()) == ANNUAL, "annual table changed")
    d = {}
    with file.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = int(r["epoch"])
            if n in (6, 8, 11):
                key = n, r["site"], int(r["year"])
                require(key not in d, "duplicate reference")
                d[key] = np.array([[float(r[x + "_" + p]) for p in M.STOCK] for x in ("prediction", "reference")])
    require(len(d) == 3 * 67 * 50 and {k[1] for k in d} == set(split.groups()["validation"]), "wrong archive")
    return d


def recover(home, history):
    meta = json.loads((home / "runtime.json").read_bytes())
    spec = json.loads((home / "paired.json").read_bytes())
    require(
        meta["overlay"] == OVERLAY
        and meta["base"] == OLD
        and "V100" in meta["device"]
        and spec["source"] == route.BIND
        and spec["release"] == OLD
        and tuple(spec["columns"]) == M.COLUMNS
        and tuple(spec["order"]) == M.ORDER,
        "different simulation or variable order",
    )
    sites = tuple(spec["sites"])
    require(len(sites) == 67 and set(sites) == set(split.groups()["validation"]), "fixed cohort")
    data, months = {}, {}
    coverage = []
    for i, group in enumerate(spec["groups"]):
        require(group == json.loads((home / f"pair-{i:02}.json").read_bytes()), "group receipt")
        if group["rows"] == 0:
            continue
        p = home / f"pair-{i:02}.npz"
        require(p.name == group["path"] and sha(p.read_bytes()) == group["sha256"], "corrupt process block")
        with np.load(p, allow_pickle=False) as z:
            fields = {k: z[k] for k in z.files}
        detail = dict(zip(fields["detail"], fields.get("months", []), strict=True))
        require(len(fields["epoch"]) == group["rows"], "cardinality")
        for j in range(group["rows"]):
            key = (int(fields["epoch"][j]), str(fields["site"][j]), int(fields["first"][j]), int(fields["arm"][j]))
            n, s, y, h = key
            require(
                n in spec["epochs"] and s in group["stations"] and y in route.YEARS and h in (0, 1) and key not in data,
                "duplicate or outside group",
            )
            row = {
                k: fields[k][j]
                for k in (
                    "dawn",
                    "daily",
                    "years",
                    "origin",
                    "delta",
                    "net",
                    "clock",
                    "alignment",
                    "closure",
                    "negative",
                )
            }
            require(
                all(np.isfinite(a).all() for a in row.values())
                and row["clock"] == (y + 4 - 1960) * 17520
                and row["closure"] < 1e-8
                and np.all(row["daily"][..., 0] == 365),
                "invalid forward time, ledger or coverage",
            )
            arr = row["years"][:, :, 2:4]
            prior = np.zeros((2, 2)) if y == 1961 else history[n, s, y - 1]
            arch = np.stack([history[n, s, t] for t in range(y, y + 5)], axis=1)
            np.testing.assert_array_equal(arr[1], arch[1])
            np.testing.assert_allclose(row["origin"][1], prior[1], rtol=1e-12, atol=1e-10)
            if h == 0:
                diff = np.max(abs(arch[0] - arr[0]))
                np.testing.assert_allclose(diff, row["alignment"], atol=1e-13, rtol=0)
                require(diff <= 1e-6, "A not matched against signed r15 outputs")
                np.testing.assert_allclose(row["origin"][0], prior[0], atol=1e-6, rtol=0)
            else:
                np.testing.assert_allclose(row["origin"][0], prior[1], atol=1e-10, rtol=1e-12)
            np.testing.assert_allclose(arr[:, -1] - row["origin"], row["net"], rtol=0, atol=1e-11)
            np.testing.assert_allclose(row["delta"].sum(1), row["net"], rtol=0, atol=1e-11)
            if j in detail:
                require(s in M.SITES and detail[j].shape == (2, 60, len(M.SCALAR)), "unexpected time series")
                np.testing.assert_allclose(detail[j][:, 11::12, 2:4], arr, rtol=0, atol=1e-12)
                months[key] = detail[j]
            data[key] = row
    for n in spec["epochs"]:
        for s in sites:
            for h in (0, 1):
                rows = [data[n, s, y, h] for y in route.YEARS if (n, s, y, h) in data]
                neg = sum(r["negative"] for r in rows)
                coverage.append(
                    dict(
                        epoch=n,
                        site=s,
                        arm="AB"[h],
                        windows=len(rows),
                        negative_days=neg,
                        strict=int(len(rows) == 10 and not neg),
                        max_alignment=max([r["alignment"] for r in rows], default=None),
                        max_closure=max([r["closure"] for r in rows], default=None),
                    )
                )
            for y in route.YEARS:
                q = [data.get((n, s, y, h)) for h in (0, 1)]
                if all(q):
                    np.testing.assert_array_equal(q[0]["years"][1], q[1]["years"][1])
                    np.testing.assert_array_equal(q[0]["daily"][..., :3], q[1]["daily"][..., :3])
                    if y == 1961:
                        np.testing.assert_allclose(q[0]["years"], q[1]["years"], rtol=1e-11, atol=1e-10)
                    if y > 1961:
                        prev = data[n, s, y - 5, 0]
                        np.testing.assert_allclose(prev["years"][0, -1, 2:4], q[0]["origin"][0], rtol=1e-12, atol=1e-11)
    return data, months, coverage, spec


def details(values):
    return dict(zip(TERMS, values, strict=True))


def stats(p, r):
    return M.summary([M.moments(np.ravel(p), np.ravel(r))])


def yearly_records(n, data, months):
    annual, net, monthly = [], [], []
    for (epoch, site, y, h), r in sorted(data.items()):
        if epoch != n:
            continue
        info = dict(epoch=n, site=site, arm="AB"[h], window=y)
        net.append(
            dict(
                **info,
                **{
                    f"{f}_{k}_{b}": r[k][f_i, j]
                    for k in ("origin", "net")
                    for f_i, f in enumerate(("model", "teacher"))
                    for j, b in enumerate(M.STOCK)
                },
            )
        )
        for i in range(5):
            row = dict(**info, year=y + i)
            for index, key in enumerate(("model", "teacher")):
                for j, col in enumerate(M.SCALAR):
                    row[key + "_" + col] = r["years"][index, i, j]
                for j, col in enumerate(M.STOCK):
                    row[key + "_d" + col] = r["delta"][index, i, j]
            annual.append(row)
        if site in M.SITES:
            m = months[epoch, site, y, h]
            for i in range(60):
                row = dict(**info, year=y + i // 12, month=1 + i % 12)
                for index, key in enumerate(("model", "teacher")):
                    for j, col in enumerate(M.SCALAR):
                        row[key + "_" + col] = m[index, i, j]
                monthly.append(row)
    return annual, net, monthly


def daily_records(n, data, pairs):
    rows = []
    for arm in (0, 1):
        daily = np.stack([data[n, s, y, arm]["daily"] for s, y in pairs])
        starts = np.array([y for s, y in pairs])
        dawn = np.stack([data[n, s, y, arm]["dawn"] for s, y in pairs])
        samples = {
            p: daily[(starts >= lo) & (starts <= hi)].reshape(-1, len(M.COLUMNS), 6) for p, (lo, hi) in RANGES.items()
        }
        samples.update({f"year-{k + 1}-after-start": daily[starts > 1961, k] for k in range(5)})
        samples.update({"day-1-after-start": dawn[starts > 1961, 0], "days-1-30-after-start": dawn[starts > 1961, 1]})
        for period, m in samples.items():
            if not len(m):
                continue
            values = dict(zip(M.COLUMNS, M.summary(m), strict=True))
            for name, indices in SOIL.items():
                values[name + "_pooled"] = M.summary(m[:, indices, :].reshape(-1, 6))
                if name in ("temperature", "moisture"):
                    for rng in (range(0, 5), range(5, 11), range(11, len(indices))):
                        if len(rng):
                            values[f"{name}_{rng.start + 1}_{rng.stop}"] = M.summary(
                                m[:, [indices[k] for k in rng], :].reshape(-1, 6)
                            )
            for k, v in values.items():
                rows.append(dict(epoch=n, arm="AB"[arm], period=period, variable=k, unit=unit(k, "d"), **details(v)))
    return rows


def compare_stations(n, data, pairs):
    records = []
    for period, (lo, hi) in RANGES.items():
        keys = [(s, y) for s, y in pairs if lo <= y <= hi]
        sites = sorted(set(s for s, y in keys))
        if not keys:
            continue
        for level in ("annual", "block"):
            cols = list(M.SCALAR) + ["dAGB", "dBGB"] if level == "annual" else ["AGB", "BGB", "dAGB", "dBGB"]

            def values(d):
                if level == "annual":
                    return np.concatenate((d["years"], d["delta"]), axis=-1)
                return np.concatenate((d["years"][:, -1:, 2:4], d["net"][:, None, :]), axis=-1)

            # arm, window, P/R, time, variable
            a = np.array([[values(data[n, s, y, h]) for s, y in keys] for h in (0, 1)])
            err = np.abs(a[:, :, 0] - a[:, :, 1]).mean(2)
            per = np.stack(
                [err[:, [j for j, (s, _) in enumerate(keys) if s == site]].mean(1) for site in sites], axis=1
            )
            for j, k in enumerate(cols):
                base = dict(
                    epoch=n,
                    period=period,
                    level=level,
                    variable=k,
                    unit=unit(k, "yr"),
                    sites=len(sites),
                    windows=len(keys),
                    B_better=int((per[1, :, j] < per[0, :, j] - 1e-10).sum()),
                    A_better=int((per[1, :, j] > per[0, :, j] + 1e-10).sum()),
                )
                for h in (0, 1):
                    metric = stats(a[h, :, 0, :, j], a[h, :, 1, :, j])
                    records.append(
                        dict(
                            **base,
                            arm="AB"[h],
                            **details(metric),
                            median_site_mae=np.median(per[h, :, j]),
                            p90_site_mae=np.quantile(per[h, :, j], 0.90),
                        )
                    )
    return records


def dynamic_skill(n, data, pairs):
    """Use a station- and layer-specific climatology as a more demanding comparator.

    The prediction error stays raw. Only SST is centred at individual reference
    means, so a static bias remains penalized and the scores are not correlations.
    """
    by_site = sorted({s for s, _ in pairs})
    ids = [(key, [i]) for i, key in enumerate(M.SCALAR)]
    ids.extend((key + "_pooled", ix) for key, ix in SOIL.items())
    out = []
    for arm in (0, 1):
        chunks = [np.concatenate([data[n, s, t, arm]["daily"] for j, t in pairs if j == s]) for s in by_site]
        stats_by = np.stack([M.summary(a) for a in chunks])
        pooled_days = np.concatenate(chunks)
        totals = []
        for part, summary in zip(chunks, stats_by, strict=True):
            local_sst = (part[..., 2] + part[..., 0] * np.square(part[..., 1] - summary[:, 1])).sum(0)
            # Split squared error algebraically. No offset is applied to any prediction.
            persistent = summary[:, 0] * np.square(summary[:, 2])
            totals.append(np.stack((local_sst, part[..., 5].sum(0), persistent)))
        raw = np.stack(totals)
        for key, ix in ids:
            ref, error, persistent = raw[:, :, ix].sum(2).T
            pooled = M.summary(pooled_days[:, ix, :].reshape(-1, 6))
            require((persistent <= error + 1e-8).all(), "invalid error partition")
            out.append(
                dict(
                    epoch=n,
                    arm="AB"[arm],
                    variable=key,
                    unit=unit(key, "d"),
                    sites=len(by_site),
                    points=pooled[0],
                    total_sse=error.sum(),
                    within_reference_sst=ref.sum(),
                    pooled_R2=pooled[-1],
                    within_skill=1 - error.sum() / ref.sum() if ref.sum() > 1e-16 else None,
                    constant_offset_fraction=persistent.sum() / error.sum() if error.sum() > 1e-16 else None,
                    beats_local_mean=int((error < ref).sum()),
                )
            )
    return out


def crossings(n, annual):
    rows = []
    for site in M.SITES:
        r = [x for x in annual if x["epoch"] == n and x["site"] == site and x["arm"] == "A"]
        if len(r) != 50:
            continue
        for k, cut in CROSS.items():
            ref = np.asarray([v["teacher_" + k] for v in r])
            val = np.asarray([v["model_" + k] for v in r])
            a = val - ref
            ix = np.flatnonzero((abs(a[:-1]) >= cut) & (abs(a[1:]) >= cut) & (np.sign(a[:-1]) == np.sign(a[1:])))
            i = ix[0] if ix.size else None
            rows.append(
                dict(
                    epoch=n,
                    site=site,
                    variable=k,
                    threshold=cut,
                    unit=unit(k, "yr"),
                    year=1961 + i if i is not None else None,
                    bias=a[i] if i is not None else None,
                    first_five_mean=a[:5].mean(),
                    late_mean=a[35:].mean(),
                )
            )
    return rows


def aggregate(run, history):
    data, months, coverage, spec = recover(run, history)
    tables = {"coverage": coverage}
    for n in spec["epochs"]:
        pairs = [(s, y) for s in spec["sites"] for y in route.YEARS if all((n, s, y, k) in data for k in (0, 1))]
        require(pairs, "no pair")
        yr, net, mo = yearly_records(n, data, months)
        for key, rows in (
            ("annual", yr),
            ("windows", net),
            ("monthly", mo),
            ("daily", daily_records(n, data, pairs)),
            ("groups", compare_stations(n, data, pairs)),
            ("dynamics", dynamic_skill(n, data, pairs)),
            ("onset", crossings(n, yr)),
        ):
            tables.setdefault(key, []).extend(rows)
    return tables


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--job", default="17875173")
    p.add_argument("--modes", nargs="+", choices=["best", "later"], default=["best", "later"])
    args = p.parse_args()
    old = args.previous or args.root.parent / "d17_20261231/fit-c-06-15/tables/annual.tsv"
    history = old_table(old)
    data = {}
    for mode in args.modes:
        q = args.root / "evidence" / f"r91-{args.job}-{mode}"
        tab = aggregate(q, history)
        for k, v in tab.items():
            data.setdefault(k, []).extend(v)
    dst = args.destination
    dst.mkdir(parents=True, exist_ok=False)
    for k, v in data.items():
        write(dst / (k + ".tsv"), v)
        print(k, len(v))


if __name__ == "__main__":
    main()
