"""Read the four sealed sand diagnostics and rebuild the local comparisons without simulation."""

import csv
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import experiment
from .evidence import D6, Frozen
from .sand import SITE, WINDOWS


def read(folder, case, record, year=None):
    rec, pin = store.sealed(folder)
    verify(
        rec["site"] == SITE
        and rec["identity"] == case.identity
        and rec["mode"] == "diagnostic_only"
        and rec["runtime"] == case.ref["runtime"]
        and rec["pins"]["native"] == case.pins["native"],
        "sand diagnostic identity",
    )
    record["traces"][folder.name] = pin
    if year is None:
        return package.read_npz(folder / "slope.npz", rec["file"])
    window = rec["windows"][str(year)]
    verify((window["first"], window["last"]) == WINDOWS[year], "trace interval")
    control = window["checks"]
    if "day1_sha" in control:
        verify(control["passed"] and control["different"] == 0, "altered native series")
    else:
        verify(control["daily_exact"] == 33 and len(control["half_hour_exact"]) == 6, "compact instrument")
    return package.read_npz(folder / f"{year}.npz", window["file"])


def when(i, lo):
    return [lo + int(i) // 48, int(i) % 48 + 1]


def interval(x, y, lo):
    """State limits applied here are diagnostic screens, not additional acceptance gates."""
    verify(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "trace data")
    gap = abs(x - y)
    peak = np.unravel_index(gap.argmax(), gap.shape)
    over = np.where(gap > 1e-8 + 1e-10 * abs(y))[0]
    return dict(
        max_abs=float(gap[peak]),
        peak=when(peak[0], lo),
        first_screen=when(over[0], lo) if over.size else None,
        zero_mismatch=int(((x == 0) != (y == 0)).sum()),
    )


def shallow(mc, dz, materials):
    """Analytic check only. hydrol_soil 6486–6509 and 6664–6670, single warm mineral root layer 2."""
    weights = np.array([dz[1] / (dz[1] + dz[2]), 3.0, dz[2] / (dz[1] + dz[2])]) / 4
    span = materials["pcent"] * (materials["mcf_mineral"] - materials["mcw_mineral"])
    effective = mc[:, :3] @ weights
    return weights, span, effective, np.clip((effective - materials["mcw_mineral"]) / span, 0.0, 1.0)


def water_gap(a, b, slopes, dz, materials):
    """Compare paired exits to the next Compact-only local derivative, with no state substitution."""
    for row in (a, b):
        np.testing.assert_array_equal(np.unique(np.where(row["roots"] > 0)[1]), [1])
    weights, span, _, h = shallow(a["mc"], dz, materials)
    _, _, _, g = shallow(b["mc"], dz, materials)
    residual = float(max(abs(h - a["humrel"]).max(), abs(g - b["humrel"]).max()))
    verify(residual < 1e-12, "single-layer approximation inapplicable")
    slope, inlet, value = (slopes[k][1:].ravel() for k in ("slope", "inlet", "gpp"))
    np.testing.assert_array_equal(inlet[1:], a["humrel"][:-1])
    np.testing.assert_allclose(value, a["gpp"], atol=1e-13, rtol=0)
    dh = a["humrel"] - b["humrel"]
    dg = a["gpp"] - b["gpp"]
    dm = (a["mc"][:, :3] - b["mc"][:, :3]) @ weights
    prediction = slope[1:] * dh[:-1]
    flips = np.flatnonzero((a["humrel"] > 1e-8) != (b["humrel"] > 1e-8))
    highlights = []
    for day, step in ((7, 16), (7, 18), (17, 7), (17, 8)):
        j = (day - 2) * 48 + step - 1
        highlights.append(
            dict(
                exit=[day, step],
                delta_moisture=float(dm[j]),
                delta_supply=float(dh[j]),
                next_slope=float(slope[j + 1]),
                next_estimate=float(prediction[j]),
                next_delta_gpp=float(dg[j + 1]),
            )
        )
    result = dict(
        layer=2,
        weights=weights.tolist(),
        span=float(span),
        max_supply_residual=residual,
        compact_under_mcr=int(a["under"].sum()),
        gate_changes=[when(i, 2) for i in flips],
        next_radiation=[float(a["swdown"][i + 1]) for i in flips if i + 1 < len(dh)],
        slope_primal_max_abs=float(abs(value - a["gpp"]).max()),
        transitions=len(prediction),
        residual_L1=float(abs(dg[1:] - prediction).sum()),
        measured_L1=float(abs(dg[1:]).sum()),
        highlights=highlights,
    )
    return result, np.r_[np.nan, prediction].reshape(-1, 48).sum(1)


def run(args, record):
    verify(not D6, "D5 only")
    case = Frozen(args.root, SITE)
    verify(all(Path(s).name == s and s.startswith("sand-") for s in args.traces), "local trace runs only")
    compact, early, later, slope = [args.output.parent / name for name in args.traces]
    record.update(site=SITE, identity=case.identity, traces={}, windows={}, mode="diagnostic_only")
    ref = case.full()
    _, _, daily, _ = case.paired(ref)
    jvp = case.read("gradient-native")
    verify(jvp["days"] == 364 and jvp["input_report"] == case.pins["input"], "published JVP")
    start = package.read_npz(case.paths["input"] / "initial.npz", case.weather["initial"])
    rows = []
    for year, (lo, hi) in WINDOWS.items():
        offset = (year - 1961) * 365
        a = read(compact, case, record, year)
        b = read(early if year == 1961 else later, case, record, year)
        controls = b.pop("daily_control")
        np.testing.assert_array_equal(controls, ref.days[offset + 1 : offset + 1 + len(controls)])
        raw = a.pop("daily_control")
        np.testing.assert_array_equal(raw, daily["obs"][offset + hi - len(raw) : offset + hi])
        result = record["windows"][str(year)] = dict(
            fields={k: interval(a[k], b[k], lo) for k in sorted(b)},
            root_support_different=int(np.any((a["roots"] > 0) != (b["roots"] > 0), axis=1).sum()),
        )
        for label, fields in (("compact", a), ("native", b)):
            support = fields["roots"] > 0
            changes = np.flatnonzero(np.any(support[1:] != support[:-1], axis=1)) + 1
            result[label] = [
                dict(at=when(i, lo), layers=(np.flatnonzero(support[i]) + 1).tolist()) for i in (0, *changes)
            ]
        if year == 1974:
            sensitivity = read(slope, case, record)
            result["supply"], pred = water_gap(a, b, sensitivity, start["site.water.dz"], case.weather["materials"])
        else:
            verify(jvp["first_sha"] == store.sealed(early)[0]["windows"]["1961"]["checks"]["day1_sha"], "JVP origin")
        for day in range(92 if year == 1961 else 1, hi + 1):
            t = offset + day - 1
            item = dict(
                year=year,
                day=day,
                **{
                    "delta_" + k: float(daily["obs"][t, i] - ref.days[t, i])
                    for i, k in enumerate(hybrid_run.FIELDS[:4])
                },
            )
            if day >= lo:
                s = slice((day - lo) * 48, (day - lo + 1) * 48)
                item.update(
                    active=int(a["active"][s].sum()),
                    compact_under=int(a["under"][s].sum()),
                    end_layers=int((a["roots"][s][-1] > 0).sum()),
                    max_abs_dh=float(abs(a["humrel"][s] - b["humrel"][s]).max()),
                )
            if year == 1961:
                u, v = (np.array(jvp[k])[0, day - 2] for k in ("compact_jvp", "native_jvp"))
                item.update(
                    vcmax25_gpp_jvp_delta=float(u[0] - v[0]),
                    vcmax25_jvp_misses=int((abs(u - v) > 1e-9 + 1e-8 * np.maximum(abs(u), abs(v))).sum()),
                )
            if year == 1974 and day > lo:
                item["estimated_delta_GPP"] = float(pred[day - lo])
            rows.append(item)
    table = args.output / "daily.tsv"
    with table.open("x", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    record.update(pins=case.pins, daily=sha(table.read_bytes()))


if __name__ == "__main__":
    experiment.execute(run, traces=True)
