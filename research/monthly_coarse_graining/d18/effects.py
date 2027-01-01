"""Common-site contrasts, signed error accounting, fixed examples and influence diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..d17 import split
from ..d17.split import require
from . import metrics as M
from .summarize import details, stats, write

Y = (1961, 1966, 1971, 1976, 1981, 1986, 1991, 1996, 2001, 2006)


def hit(values):
    at = np.flatnonzero(np.array(values) >= 10.0)
    return int(at[0] + 1961) if len(at) else None


def summarize(path):
    annual = pd.read_csv(path / "annual.tsv", sep="\t", float_precision="round_trip")
    windows = pd.read_csv(path / "windows.tsv", sep="\t", float_precision="round_trip")
    assigned = sorted(split.groups()["validation"])
    require(set(annual.site) == set(assigned) and set(windows.site) == set(assigned), "cohort")
    times = []
    dev = []
    partition = []
    cases = []
    distribution = []
    focus = []
    annual = annual.sort_values(["site", "year"])
    windows = windows.sort_values(["site", "window"])
    for n in sorted(annual.epoch.unique()):
        years = [annual.loc[(annual.epoch == n) & (annual.arm == h)] for h in ["A", "B"]]
        win = [windows.loc[(windows.epoch == n) & (windows.arm == h)] for h in ["A", "B"]]
        for frame, count, field, v in [(years, 50, "year", range(1961, 2011)), (win, 10, "window", Y)]:
            for table in frame:
                require(
                    table.site.tolist() == np.repeat(assigned, count).tolist()
                    and table[field].tolist() == list(v) * len(assigned),
                    "unpaired trajectory",
                )

        def series(key, block=False):
            rows = win if block else years

            def col(df, side):
                return df[side + "_" + key].to_numpy().reshape(len(assigned), -1)

            np.testing.assert_array_equal(col(rows[0], "teacher"), col(rows[1], "teacher"))
            return np.stack([col(rows[0], "teacher"), col(rows[0], "model"), col(rows[1], "model")])

        for k in M.STOCK:
            x = series(k)
            errors = x[1:] - x[0]
            origins = series("origin_" + k, True)
            net = series("net_" + k, True)
            delta = net[1:] - net[0]
            e0 = origins[1] - origins[0]
            np.testing.assert_allclose(origins[2], origins[0], rtol=0, atol=1e-10)
            np.testing.assert_allclose(errors[0, :, 4::5], e0 + delta[0], rtol=0, atol=1e-10)
            np.testing.assert_allclose(errors[1, :, 4::5], delta[1], rtol=0, atol=1e-10)
            for j, y in enumerate(Y):
                a, b = delta[:, :, j]
                start = e0[:, j]
                end = errors[0, :, 4 + 5 * j]
                same = (abs(start) > 1e-9) & (abs(a) > 1e-9) & (np.sign(start) == np.sign(a))
                partition.append(
                    dict(
                        epoch=n,
                        window=y,
                        pool=k,
                        n=len(start),
                        earlier_abs=abs(start).mean(),
                        abs_change_error_A=abs(a).mean(),
                        abs_change_error_B=abs(b).mean(),
                        end_abs_A=abs(end).mean(),
                        end_abs_B=abs(b).mean(),
                        mean_earlier=start.mean(),
                        mean_growth_error=a.mean(),
                        mean_end_error=end.mean(),
                        worse=int((abs(end) > abs(start) + 1e-9).sum()),
                        same_sign=int(same.sum()),
                        growth_better_B=int((abs(a) > abs(b) + 1e-9).sum()),
                        both_errors_cross_term=2 * np.mean(start * a),
                        earlier_mse=np.mean(start**2),
                        growth_mse=np.mean(a**2),
                        endpoint_mse=np.mean(end**2),
                    )
                )
            for j, y in enumerate(range(1961, 2011)):
                for i, h in enumerate("AB"):
                    times.append(dict(epoch=n, pool=k, arm=h, year=y, **details(stats(x[i + 1, :, j], x[0, :, j]))))
            trajectory = np.concatenate((origins[:2, :, :1], x[:2]), axis=2)
            for title, pair in (
                ("annual", x[:2]),
                ("2010", x[:2, :, -1]),
                ("rolling5", trajectory[:, :, 5:] - trajectory[:, :, :-5]),
                ("late15", x[:2, :, -1] - x[:2, :, 34]),
            ):
                r, a = pair
                d = a - r
                sumsq = np.square(d).reshape(len(assigned), -1).sum(axis=1)
                abs_site = abs(d).reshape(len(assigned), -1).mean(axis=1)
                dev.append(
                    dict(
                        epoch=n,
                        part=k,
                        period=title,
                        **details(stats(a, r)),
                        max_contributor=assigned[sumsq.argmax()],
                        max_sse_pct=100 * sumsq.max() / sumsq.sum(),
                        sse_261_pct=100 * sumsq[assigned.index("261.0-097.0")] / sumsq.sum(),
                        median_station_mae=np.median(abs_site),
                        n_sites=len(r),
                    )
                )
            for s in M.SITES:
                j = assigned.index(s)
                r, a, b = x[:, j]
                cases.append(
                    dict(
                        epoch=n,
                        site=s,
                        pool=k,
                        teacher_1995=r[34],
                        A_1995=a[34],
                        teacher_2010=r[-1],
                        A_2010=a[-1],
                        B_2010=b[-1],
                        teacher_late15=r[-1] - r[34],
                        A_late15=a[-1] - a[34],
                        first10_teacher=hit(r) if k == "AGB" else None,
                        first10_A=hit(a) if k == "AGB" else None,
                        stock_mae_A=abs(a - r).mean(),
                        stock_mae_B=abs(b - r).mean(),
                        window_mae_A=abs(delta[0, j]).mean(),
                        window_mae_B=abs(delta[1, j]).mean(),
                    )
                )
        for k in (*M.SCALAR, "dAGB", "dBGB"):
            vals = series(k)
            for s in M.SITES:
                j = assigned.index(s)
                for lo, hi in ((1961, 1965), (1966, 1980), (1981, 1995), (1996, 2010)):
                    r, a, b = vals[:, j, lo - 1961 : hi - 1960]
                    focus.append(
                        dict(
                            epoch=n,
                            site=s,
                            variable=k,
                            period=f"{lo}-{hi}",
                            teacher=r.mean(),
                            A=a.mean(),
                            B=b.mean(),
                            bias_A=(a - r).mean(),
                            bias_B=(b - r).mean(),
                            mae_A=abs(a - r).mean(),
                            mae_B=abs(b - r).mean(),
                        )
                    )
            for j, s in enumerate(assigned):
                r, a, b = vals[:, j, 5:]
                distribution.append(
                    dict(
                        epoch=n,
                        site=s,
                        variable=k,
                        period="1966-2010",
                        bias_A=(a - r).mean(),
                        bias_B=(b - r).mean(),
                        mae_A=abs(a - r).mean(),
                        mae_B=abs(b - r).mean(),
                    )
                )
    for key, rows in (
        ("by_year", times),
        ("continuous", dev),
        ("partition", partition),
        ("cases", cases),
        ("station_errors", distribution),
        ("focus", focus),
    ):
        write(path / (key + ".tsv"), rows)
    return dev


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path)
    print([(r["epoch"], r["part"], r["period"], round(r["mae"], 3)) for r in summarize(cli.parse_args().path)])
