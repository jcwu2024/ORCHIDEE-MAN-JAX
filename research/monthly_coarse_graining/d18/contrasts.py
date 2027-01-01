"""Matched station summaries; never infer a continuous growth rate across a restart."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..d17 import split
from ..d17.split import require
from . import metrics as M
from .summarize import write

LEVELS = ("stock", "annual_change", "five_year_change")
PERIODS = ((1961, 2010), (1966, 2010), (1996, 2010))
NAMES = (
    "temperature_pooled",
    "temperature_1_5",
    "temperature_6_11",
    "temperature_12_32",
    "root_temp",
    "surface",
    "moisture_pooled",
    "roots_pooled",
    "uptake_pooled",
    "supply",
    "growth",
    "limited_hours",
    "qsurf",
    "transpiration",
    "wet",
    "bare",
    "evap3",
    "runoff",
    "drainage",
    "LAI",
    "GPP",
    "NPP",
    "maint",
    "resp_growth",
    "AGB",
    "BGB",
)


def matched(d, expected):
    """d is [A/B,site,window]. Compare *station* MAEs, not mean signed errors."""
    require(d.shape[:2] == (2, len(expected)) and d.ndim == 3 and np.isfinite(d).all(), "paired denominator")
    a, b = np.abs(d).mean(2)
    gains = a - b
    loo = (gains.sum() - gains) / (len(expected) - 1)
    site = expected.index("261.0-097.0")
    return dict(
        n_sites=len(expected),
        n_pairs=d[0].size,
        A_mae=a.mean(),
        B_mae=b.mean(),
        A_bias=d[0].mean(),
        B_bias=d[1].mean(),
        A_median=np.median(a),
        B_median=np.median(b),
        reduction_pct=100 * (1 - b.sum() / a.sum()),
        median_gain=np.median(gains),
        B_better=int((gains > 1e-10).sum()),
        A_better=int((gains < -1e-10).sum()),
        gain=a.mean() - b.mean(),
        gain_loo_low=loo.min(),
        gain_loo_high=loo.max(),
        gain_without_261=loo[site],
        gain_top_site=expected[np.argmax(gains)],
        gain_top=gains.max(),
        gain_261=gains[site],
    )


def compare(path):
    def table(name):
        return pd.read_csv(path / (name + ".tsv"), sep="\t", float_precision="round_trip")

    daily = table("daily")
    annual = table("annual")
    windows = table("windows")
    groups = table("groups").set_index(["epoch", "period", "level", "variable", "arm"])
    sites = sorted(split.groups()["validation"])
    require(len(sites) == 67 and set(annual.site) == set(windows.site) == set(sites), "membership")
    contrasts = []
    early = []
    onset = []
    late = []
    for epoch in sorted(annual.epoch.unique()):

        def array(df, k, field, years):
            subset = df[df.epoch == epoch].sort_values(["arm", "site", field])
            require(
                subset.site.tolist() == np.repeat(sites, len(years)).tolist() * 2
                and subset[field].tolist() == list(years) * 134
                and subset.arm.tolist() == ["A"] * (len(years) * 67) + ["B"] * (len(years) * 67),
                "sample order",
            )

            def get(prefix):
                return subset[prefix + "_" + k].to_numpy().reshape(2, len(sites), len(years))

            r = get("teacher")
            np.testing.assert_array_equal(r[0], r[1])
            return get("model"), r[0]

        def seq(k):
            return array(annual, k, "year", range(1961, 2011))

        for pool in M.STOCK:
            p, r = seq(pool)
            growth, gref = seq("d" + pool)
            delta, fref = array(windows, "net_" + pool, "window", range(1961, 2011, 5))
            np.testing.assert_allclose(growth.reshape(2, 67, 10, 5).sum(-1), delta, atol=1e-10, rtol=0)
            np.testing.assert_allclose(gref.reshape(67, 10, 5).sum(-1), fref, atol=1e-10, rtol=0)
            for label, e, stride in zip(LEVELS, (p - r, growth - gref, delta - fref), (1, 1, 5), strict=True):
                for first, last in PERIODS:
                    info = matched(e[:, :, (first - 1961) // stride : (last - 1960) // stride], sites)
                    period = f"{first}-{last}"
                    for h in "AB":
                        raw = groups.loc[
                            epoch,
                            period,
                            "annual" if stride == 1 else "block",
                            pool if label == "stock" else "d" + pool,
                            h,
                        ]
                        np.testing.assert_allclose(info[h + "_mae"], raw.mae, atol=1e-10)
                        require(info["B_better"] == raw.B_better and info["n_pairs"] == raw.N, "unmatched pairs")
                    contrasts.append(dict(epoch=epoch, pool=pool, metric=label, period=period, **info))
            # Only A has a physically continuous 15-year increment.
            for i, s in enumerate(sites):
                d0 = p[0, i, 34] - r[i, 34]
                change = (p[0, i, -1] - p[0, i, 34]) - (r[i, -1] - r[i, 34])
                dend = p[0, i, -1] - r[i, -1]
                np.testing.assert_allclose(d0 + change, dend, atol=1e-11, rtol=0)
                late.append(
                    dict(
                        epoch=epoch,
                        site=s,
                        pool=pool,
                        stock_bias_1995=d0,
                        net_bias_15=change,
                        stock_bias_2010=dend,
                        stock_teacher_1995=r[i, 34],
                        teacher_net_15=r[i, -1] - r[i, 34],
                        A_net_15=p[0, i, -1] - p[0, i, 34],
                        same=int(abs(d0) > 1e-9 and abs(change) > 1e-9 and np.sign(d0) == np.sign(change)),
                        widened=int(abs(dend) > abs(d0) + 1e-9),
                    )
                )
        # Compare A and B at the *same* positions in the nine blocks with differing origins.
        d = daily[daily.epoch == epoch].set_index(["variable", "period", "arm"])
        for k in NAMES:
            x = d.loc[k, "1961-2010", "A"]
            y = d.loc[k, "1961-2010", "B"]
            require(x.N == y.N and x.unit == y.unit and x.teacher_mean == y.teacher_mean, "unpaired process")
            item = dict(
                epoch=epoch,
                variable=k,
                day_unit=x.unit,
                n=x.N,
                teacher_mean=x.teacher_mean,
                A_mae=x.mae,
                B_mae=y.mae,
                A_R2=x.R2,
                B_R2=y.R2,
                reduction_pct=100 * (1 - y.mae / x.mae),
            )
            for p in ("day-1", "days-1-30", "year-1", "year-5"):
                for h in "AB":
                    row = d.loc[k, p + "-after-start", h]
                    multiplier = {"day-1": 1, "days-1-30": 30}.get(p, 365)
                    require(row.N == 603 * multiplier * x.N / (67 * 18250), "unpaired calendar")
                    item[h + "_" + p] = row.mae
            early.append(item)
        # Same 67 stations in every checkpoint. Annual *means* can cancel seasonality;
        # include the mean daily hours below the actual supply threshold.
        for k in ("transpiration", "supply", "limited_hours", "qsurf", "LAI", "GPP", "maint", "NPP", "AGB", "BGB"):
            p, r = seq(k)
            for s in M.SITES:
                i = sites.index(s)
                for lo, hi in ((1961, 1965), (1966, 1975), (1976, 1995), (1996, 2010)):
                    sl = slice(lo - 1961, hi - 1960)
                    error = p[:, i, sl] - r[i, sl]
                    onset.append(
                        dict(
                            epoch=epoch,
                            site=s,
                            period=f"{lo}-{hi}",
                            variable=k,
                            mean_reference=r[i, sl].mean(),
                            mean_bias_A=error[0].mean(),
                            mean_bias_B=error[1].mean(),
                            mae_A=abs(error[0]).mean(),
                            mae_B=abs(error[1]).mean(),
                        )
                    )
    for name, rows in (("sensitivity", contrasts), ("matched_process", early), ("late_errors", late), ("early", onset)):
        write(path / (name + ".tsv"), rows)
    return len(contrasts), len(early), len(late)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("tables", type=Path)
    print(compare(cmd.parse_args().tables))
